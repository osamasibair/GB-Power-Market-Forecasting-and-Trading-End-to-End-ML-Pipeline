"""Chronos-2, Amazon's pretrained time series model, which can also read covariates. Two versions
are compared with the other models on the same days, each at the library's published defaults (chronos-forecasting
2.3.2), as every model in this project is used, and each with the inputs every model gets:
- zero shot, with tomorrow's weather and calendar as known future covariates
- fine tuned on this data, with the same covariates: Chronos2Pipeline.fit's defaults, full fine-tuning for 1000 steps at
  a learning rate of 1e-6 with batches of 256 series, and the model's own context length

Every version sees what the live job has at 08:00 the day before: demand up to then (as much as the model's own context
length, its default), plus the weather and calendar for the 16 hour gap and the forecast day. Each forecasts the 80 half
hours from 08:00 and keeps the last 48. The fine-tuned version is fitted twice for each seed in forecast_windows.seeds:
on the training days before the calibration year (its calibration-year forecasts), then on the training days before the
test year (its test forecasts). Like every model it trains only on the shared training days (from
forecast_windows.first_training_day), and its seeds' forecasts are averaged and calibrated the same way
(src/comparison.py).

A batch of 256 series doesn't fit in a T4's memory, so each update adds up the gradients of several smaller batches
(gradient accumulation), which trains as one batch of 256 does (the same average loss over the same tasks): the batches are filled with whole tasks of one
target and its covariates (17 series), so a batch of 256 holds 16 tasks, and the smaller batches together hold the same
16 (accumulation).

Results are added as columns to the transformer_forecasts and transformer_calibration tables, so run
src/train_patchtst.py first (it rewrites those tables), then this. Fine-tuning a 120M parameter model needs a real GPU,
so it runs on another machine (such as a Kaggle notebook) from the file src/gpu_files.py exports:
    python src/chronos2.py --from-file gpu_input.csv.gz --to-file chronos2_runs.csv.gz      # on the GPU: every version
    python src/chronos2.py --from-file gpu_input.csv.gz --to-file chronos2_runs.csv.gz --steps 5   # a quick check first
    python src/chronos2.py --import chronos2_runs.csv.gz                                     # here
or one machine per seed, at the same time (a seed gives the same model wherever it runs; the zero shot version runs
on seed 42's machine):
    python src/chronos2.py --from-file gpu_input.csv.gz --seeds 42 --to-file chronos2_runs_42.csv.gz   # and 1, 2
    python src/chronos2.py --import chronos2_runs_42.csv.gz chronos2_runs_1.csv.gz chronos2_runs_2.csv.gz
or, with a GPU here, straight from the database:
    python src/chronos2.py"""
import argparse
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_windows import (
    covariate_matrix,
    day_windows,
    first_training_day,
    gap_steps,
    horizon,
    names,
    seeds,
    sort_quantiles,
    steps_ahead,
)

model_name = "amazon/chronos-2"
quantile_levels = [0.1, 0.5, 0.9]
defaults = {"learning_rate": 1e-6, "num_steps": 1000, "batch_size": 256, "finetune_mode": "full"}  # Chronos2Pipeline.fit
variates = 1 + len(names)  # each training task: the demand and its covariates
versions = {
    "chronos2_covariates": ("Chronos-2, zero shot, with weather and calendar", True, False),
    "chronos2_finetuned": ("Chronos-2, fine-tuned, with weather and calendar", True, True),
}


def regular_grid(df):
    """Demand and covariates on an unbroken half hourly grid, so that a difference in position is a difference in time.
    Missing demand stays NaN, which Chronos-2 handles; missing covariates are filled from their neighbours."""
    full = pd.date_range(df.index.min(), df.index.max(), freq="30min")
    cov = pd.DataFrame(covariate_matrix(df), index=df.index, columns=names).reindex(full)
    cov = cov.interpolate(limit_direction="both")
    return df["demand"].reindex(full).to_numpy(np.float32), cov.to_numpy(np.float32), full


def context_length(pipeline):
    """The model's own context length, its default."""
    return pipeline.model_context_length


def day_inputs(demand, cov, positions, context, use_covariates, values=None):
    """One input per forecast day starting at `positions`: demand up to the 08:00 cutoff, and with covariates their past
    values plus their values for the next 80 half hours (the gap and the day), which are known in advance. `values`
    replaces the weather for those 80 with the weather known at each cutoff (src/day_ahead.py's window_values)."""
    inputs = []
    for day, p in enumerate(positions):
        cut = p - gap_steps
        first = max(0, cut - context)
        item = {"target": demand[first:cut]}
        if use_covariates:
            item["past_covariates"] = {name: cov[first:cut, i] for i, name in enumerate(names)}
            item["future_covariates"] = {name: cov[cut:p + horizon, i] for i, name in enumerate(names)}
            for name, value in (values or {}).items():
                if name in names:
                    item["future_covariates"][name] = value[day].astype(np.float32)
        inputs.append(item)
    return inputs


def forecast(pipeline, demand, cov, positions, use_covariates, values=None):
    """Forecasts in MW for each day, shape (days, 48, 3): the 10%, 50% and 90% quantiles of tomorrow's half hours."""
    inputs = day_inputs(demand, cov, positions, context_length(pipeline), use_covariates, values)
    predicted, _ = pipeline.predict_quantiles(inputs, prediction_length=steps_ahead, quantile_levels=quantile_levels)
    return sort_quantiles(np.stack([p[0, gap_steps:, :].numpy() for p in predicted]))


def training_series(demand, cov, grid, end):
    """The training days before position `end` as one long series, which fine-tuning samples random windows from. It
    starts 80 half hours (the default min_past) before first_training_day, so the earliest target fine-tuning can
    sample is on that day, as for every other model."""
    start = max(0, grid.get_indexer([pd.Timestamp(first_training_day)])[0] - steps_ahead)
    return [{"target": demand[start:end], "past_covariates": {name: cov[start:end, i] for i, name in enumerate(names)}}]


def accumulation(micro_tasks):
    """The batch size and number of accumulated batches that train exactly as the default batch of 256 series: the
    default batch fills with whole tasks until it holds at least 256 series, so it holds 16 tasks of 17, and
    `micro_tasks` tasks per smaller batch must divide those 16."""
    tasks = math.ceil(defaults["batch_size"] / variates)
    if tasks % micro_tasks:
        raise SystemExit(f"--micro-tasks must divide the {tasks} tasks of a default batch: "
                         f"{[d for d in range(1, tasks + 1) if tasks % d == 0]}")
    return micro_tasks * variates, tasks // micro_tasks


def fine_tune(pipeline, demand, cov, grid, end, seed, output_dir, micro_tasks=2, steps=None):
    """A fine tuned copy of `pipeline` at the library defaults, trained only on the training days before position
    `end`. Every covariate is marked as known in advance, as weather forecasts and the calendar are. `seed` sets which
    training windows are sampled and the dropout. `steps` other than the default is only for a quick check.

    The library hands back the fine-tuned model still in training mode, and its forecasting doesn't switch that off,
    so its dropout would stay on and every forecast would be randomly perturbed. It's set to evaluation mode, as the
    downloaded model is and as every other model forecasts (it only turns dropout off; the training is unchanged)."""
    from chronos.chronos2.preprocess import from_list_of_dicts

    batch_size, accumulate = accumulation(micro_tasks)
    inputs = from_list_of_dicts(training_series(demand, cov, grid, end), prediction_length=steps_ahead,
                                known_covariates_names=names)
    tuned = pipeline.fit(inputs, prediction_length=steps_ahead, num_steps=steps or defaults["num_steps"],
                         learning_rate=defaults["learning_rate"], finetune_mode=defaults["finetune_mode"],
                         batch_size=batch_size, gradient_accumulation_steps=accumulate, seed=seed,
                         output_dir=str(output_dir))
    tuned.model.eval()
    return tuned


def load_pipeline(device):
    import torch
    from chronos import BaseChronosPipeline

    print(f"loading {model_name} on {device}")
    return BaseChronosPipeline.from_pretrained(model_name, device_map=device, torch_dtype=torch.float32)


def fine_tuned_runs(pretrained, demand, cov, grid, calib_positions, test_positions, values, micro_tasks=2, steps=None,
                    run_seeds=seeds):
    """For each seed: fine tune twice, then forecast the calibration days with the model trained before them and the
    test days with the model trained on the training days before the test year, with each weather in `values`
    ({weather: (calibration values, test values)}): {weather: ((seeds, days, 48, 3), (seeds, days, 48, 3))}. `run_seeds`
    (all by default) lets each machine fine-tune some of the seeds: a seed gives the same model wherever it runs."""
    runs = {name: ([], []) for name in values}
    for seed in run_seeds:
        started = time.perf_counter()
        print(f"fine-tuning with seed {seed} on the training days before the calibration year")
        early = fine_tune(pretrained, demand, cov, grid, calib_positions[0] - gap_steps, seed,
                          Path("models") / f"chronos2-early-{seed}", micro_tasks, steps)
        for name, (calib_values, _) in values.items():
            runs[name][0].append(forecast(early, demand, cov, calib_positions, True, calib_values))
        del early
        shutil.rmtree(Path("models") / f"chronos2-early-{seed}", ignore_errors=True)  # its forecasts are made: free the disk
        print(f"fine-tuning with seed {seed} on the training days before the test year")
        final = fine_tune(pretrained, demand, cov, grid, test_positions[0] - gap_steps, seed,
                          Path("models") / f"chronos2-final-{seed}", micro_tasks, steps)
        for name, (_, test_values) in values.items():
            runs[name][1].append(forecast(final, demand, cov, test_positions, True, test_values))
        del final
        shutil.rmtree(Path("models") / f"chronos2-final-{seed}", ignore_errors=True)
        print(f"seed {seed} done ({time.perf_counter() - started:.0f}s)")
    return {name: (np.stack(calib), np.stack(test)) for name, (calib, test) in runs.items()}


def all_runs(pretrained, demand, cov, grid, calib_positions, test_positions, values, micro_tasks=2, steps=None,
             finetune=True, run_seeds=seeds, zero_shot=True):
    """Every version's calibration and test forecasts with each weather in `values`: {(version, weather): ((runs,
    days, 48, 3), (runs, days, 48, 3))}, one run for the zero shot version (it has no randomness) and one per seed
    in `run_seeds` for the fine-tuned one. With one machine per seed, only one of them runs the zero shot version
    (`zero_shot`)."""
    out = {}
    for key, (label, use_covariates, tuned) in versions.items():
        started = time.perf_counter()
        if tuned:
            if finetune:
                for name, pair in fine_tuned_runs(pretrained, demand, cov, grid, calib_positions, test_positions,
                                                  values, micro_tasks, steps, run_seeds).items():
                    out[key, name] = pair
        elif not zero_shot:
            continue
        else:
            for name, (calib_values, test_values) in values.items():
                if use_covariates or name == "archive":
                    out[key, name] = (forecast(pretrained, demand, cov, calib_positions, use_covariates, calib_values)[None],
                                      forecast(pretrained, demand, cov, test_positions, use_covariates, test_values)[None])
                else:
                    out[key, name] = out[key, "archive"]
        print(f"{label}: done ({time.perf_counter() - started:.0f}s)")
    return out


def weather_values(df, calib_days, test_days, weather):
    """{weather: (calibration values, test values)} for the archived weather (no change) and, with the day_ahead_weather
    table, the weather known at each cutoff."""
    from comparison import day_ahead_values

    values = {"archive": (None, None)}
    if weather is not None:
        values["day_ahead"] = (day_ahead_values(df, calib_days, weather, "calibration days"),
                               day_ahead_values(df, test_days, weather, "test days"))
    return values


def runs_table(runs, grid, calib_positions, test_positions, fine_tuned_seeds=seeds):
    """Every version's runs as one row per half hour, with its version, weather and seed."""
    from gpu_files import runs_frame

    parts = []
    for (key, name), (calib, test) in runs.items():
        run_seeds = list(fine_tuned_seeds) if versions[key][2] else [0]
        frame = runs_frame(grid, calib_positions, test_positions, calib, test, run_seeds, name)
        frame.insert(0, "version", key)
        parts.append(frame)
    return pd.concat(parts)


def read_runs(paths, calib_times, test_times):
    """Every version's runs made on other machines (one file, or one per seed), with each weather: {(version, weather):
    (calib, test)}, checked against the half hours this machine expects and for every seed of the fine-tuned version."""
    from gpu_files import check_seeds, read_all, read_files

    frame = read_files([paths] if isinstance(paths, (str, Path)) else paths)
    other = sorted(set(frame["version"]) - set(versions))
    if other:  # such as the demand-only zero shot version, which earlier runs also made and the comparison doesn't use
        print(f"not read: {', '.join(other)} (not one of the versions compared)")
        frame = frame[frame["version"].isin(list(versions))]
    tuned = [key for key, (_, _, is_tuned) in versions.items() if is_tuned]
    if frame["version"].isin(tuned).any():
        check_seeds(frame[frame["version"].isin(tuned)], seeds)
    return {(key, name): pair for key, part in frame.groupby("version", sort=False)
            for name, pair in read_all(part.drop(columns="version"), calib_times, test_times).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--micro-tasks", type=int, default=2,
                        help="tasks in each smaller batch whose gradients are added up into one default batch of 16 tasks "
                             "(1, 2, 4, 8 or 16; default 2). Only the memory used changes")
    parser.add_argument("--steps", type=int, default=None, help="fine-tuning steps for a quick check (default: the 1000 published)")
    parser.add_argument("--device", default=None, help="cpu, mps (Apple GPU) or cuda (default: cuda or mps if there is one, otherwise cpu)")
    parser.add_argument("--skip-finetune", action="store_true", help="only run the zero shot version")
    parser.add_argument("--from-file", metavar="FILE", help="on the GPU machine: run from src/gpu_files.py's export, no database needed")
    parser.add_argument("--to-file", metavar="FILE", default="chronos2_runs.csv.gz", help="where --from-file saves the forecasts")
    parser.add_argument("--import", dest="import_files", nargs="+", metavar="FILE",
                        help="add forecasts made on other machines (every seed's file together)")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help=f"with --from-file: fine-tune only these seeds (default all: {list(seeds)}); the zero shot "
                             f"version runs with seed {seeds[0]}")
    parser.add_argument("--time-steps", type=int, metavar="N",
                        help="with --from-file: time N fine-tuning steps at the defaults, print the estimate, then stop")
    args = parser.parse_args()
    accumulation(args.micro_tasks)  # refuse a size that wouldn't train as the default batch, before any work

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if args.from_file:
        from gpu_files import load, parse_seeds

        run_seeds = parse_seeds(args.seeds)
        df, calib_days, test_days, _, _, weather = load(args.from_file)
        demand, cov, grid = regular_grid(df)
        calib_positions, test_positions = grid.get_indexer(df.index[calib_days]), grid.get_indexer(df.index[test_days])
        if args.time_steps:
            pretrained = load_pipeline(device)
            fine_tune(pretrained, demand, cov, grid, test_positions[0] - gap_steps, seeds[0], Path("models") / "warm-up",
                      args.micro_tasks, 1)
            began = time.perf_counter()
            fine_tune(pretrained, demand, cov, grid, test_positions[0] - gap_steps, seeds[0], Path("models") / "timing",
                      args.micro_tasks, args.time_steps)
            per_step = (time.perf_counter() - began) / args.time_steps
            raise SystemExit(f"{per_step:.1f}s a step: about {per_step * defaults['num_steps'] / 3600:.1f} hours a "
                             f"fine-tune, {per_step * defaults['num_steps'] * 2 * len(run_seeds) / 3600:.1f} for the "
                             f"{2 * len(run_seeds)} of seeds {run_seeds} (plus forecasting)")
        values = weather_values(df, calib_days, test_days, weather)
        runs = all_runs(load_pipeline(device), demand, cov, grid, calib_positions, test_positions, values,
                        args.micro_tasks, args.steps, not args.skip_finetune, run_seeds, zero_shot=seeds[0] in run_seeds)
        runs_table(runs, grid, calib_positions, test_positions, run_seeds).to_csv(args.to_file)
        raise SystemExit(f"saved {args.to_file} (seeds {run_seeds}), import it with --import and every seed's file")

    from comparison import (
        add_columns,
        calibrated,
        column,
        print_scores,
        rows,
        scored,
        seed_average,
    )
    from db import load_table, save_table
    from forecast_windows import calibration_start, split_date
    from tracking import log_run

    df = load_table("features")
    calib_days, test_days = day_windows(df.index, calibration_start, split_date), day_windows(df.index, split_date)
    if args.import_files:
        runs = read_runs(args.import_files, df.index[rows(calib_days)], df.index[rows(test_days)])
    else:
        try:
            weather = load_table("day_ahead_weather")
        except ValueError:
            weather = None
            print("day_ahead_weather not found (run src/day_ahead.py): only the archived weather is scored")
        demand, cov, grid = regular_grid(df)
        calib_positions, test_positions = grid.get_indexer(df.index[calib_days]), grid.get_indexer(df.index[test_days])
        runs = all_runs(load_pipeline(device), demand, cov, grid, calib_positions, test_positions,
                        weather_values(df, calib_days, test_days, weather), args.micro_tasks, args.steps,
                        not args.skip_finetune)
        runs = {key: (calib.reshape(len(calib), -1, 3), test.reshape(len(test), -1, 3)) for key, (calib, test) in runs.items()}

    test_table, calib_table = load_table("transformer_forecasts"), load_table("transformer_calibration")
    actual_calib = calib_table["actual"].to_numpy()
    for (key, name), (calib, test) in runs.items():
        calib_columns, test_columns, _ = calibrated(column(key, name), seed_average(calib), seed_average(test), actual_calib)
        test_table, calib_table = add_columns(test_table, test_columns), add_columns(calib_table, calib_columns)
        print(f"{column(key, name)}: {len(calib)} run(s) averaged")
    save_table(test_table, "transformer_forecasts")
    save_table(calib_table, "transformer_calibration")
    print("added Chronos-2 to transformer_forecasts and transformer_calibration")

    results = scored(test_table, [column(key, name) for name in ("archive", "day_ahead")
                                  for key in ("baseline", *versions, "patchtst", "lightgbm")])
    print_scores(results)
    log_run(experiment="demand-chronos2", params={"model": model_name, "seeds": ",".join(map(str, seeds)), **defaults},
            metrics={f"{name}_{k}": v for name, m in results.items() for k, v in m.items() if name.startswith("chronos2")},
            files=[])
