"""Start the model comparison on the same test days: the same-time-last-week baseline, LightGBM and the official
PatchTST, each at its published defaults, so the comparison is about the models alone.
This rewrites the transformer_forecasts and transformer_calibration tables; the other models are added to them after
(src/ridge.py, src/chronos2.py, src/tide.py).

Every model that trains is trained with each of the seeds in forecast_windows.seeds on the same days (from
forecast_windows.first_training_day), its forecasts averaged and its 80% range calibrated on the calibration year the
same way (src/comparison.py). PatchTST is trained as published, with early stopping (patchtst.fit_published). Each
LightGBM seed's forecasts are saved to data/lightgbm_runs.csv.gz, as every model's are (src/seed_scores.py scores each
seed).

LightGBM is scored in a separate process that never loads pytorch, so each library brings its own openmp threading
library: on macOS having both in one process makes it crash or freeze.
    python src/train_patchtst.py                     # everything here (PatchTST is slow without a GPU)
    python src/train_patchtst.py --skip-patchtst     # the baseline and LightGBM only
    python src/train_patchtst.py --lightgbm-only     # retrain LightGBM, replacing only its and the baseline's columns
PatchTST on a GPU machine without the database (see src/gpu_files.py):
    python src/train_patchtst.py --from-file gpu_input.csv.gz --to-file patchtst_runs.csv.gz   # on the GPU
    python src/train_patchtst.py --import patchtst_runs.csv.gz                                  # here"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import (
    add_columns,
    calibrated,
    check_training_days,
    column,
    print_scores,
    rows,
    scored,
    seed_average,
)
from forecast_windows import day_windows, seeds

models = Path("models")
lightgbm_runs_file = "data/lightgbm_runs.csv.gz"


def lightgbm_part():
    """The baseline and LightGBM (its 10%, 50% and 90% quantile models), each seed's forecasts averaged, with each
    weather, with the dates and target the comparison uses, and each seed's forecasts as a runs table
    (gpu_files.runs_table). Runs in its own process."""
    from comparison import column, training_rows
    from day_ahead import day_rows
    from forecast_windows import calibration_start, split_date
    from gpu_files import runs_table
    from quantiles import train_quantile_models
    from train import features, target

    df = load_features()
    weather = load_day_ahead()
    calib_days, test_days = day_windows(df.index, calibration_start, split_date), day_windows(df.index, split_date)
    days = {"archive": (df.iloc[rows(calib_days)], df.iloc[rows(test_days)])}
    if weather is not None:
        days["day_ahead"] = (day_rows(df, calib_days, weather)[0], day_rows(df, test_days, weather)[0])
    early = [train_quantile_models(training_rows(df, calibration_start), seed) for seed in seeds]
    final = [train_quantile_models(training_rows(df, split_date), seed) for seed in seeds]

    def seed_runs(fitted, rows_):
        return [np.stack([f[q].predict(rows_[features]) for q in (0.1, 0.5, 0.9)], axis=-1) for f in fitted]

    out = {"split_date": split_date, "calibration_start": calibration_start, "target": target, "forecasts": {},
           "calibration": {}, "test_index": df.index[rows(test_days)], "calib_index": df.index[rows(calib_days)]}
    runs = {}
    for name, (calib, test) in days.items():
        calib_runs, test_runs = runs[name] = seed_runs(early, calib), seed_runs(final, test)
        calib_columns, test_columns, _ = calibrated(column("lightgbm", name), seed_average(calib_runs),
                                                    seed_average(test_runs), calib[target].to_numpy())
        out["forecasts"].update({column("baseline", name): test["demand_lag_336"].to_numpy(), **test_columns})
        out["calibration"].update(calib_columns)
    out["runs"] = runs_table(runs, df.index, calib_days, test_days, seeds)
    return out


def load_day_ahead():
    """The day_ahead_weather table (src/day_ahead.py), or None if it hasn't been fetched yet."""
    from db import load_table

    try:
        return load_table("day_ahead_weather")
    except ValueError:
        print("day_ahead_weather not found (run src/day_ahead.py): only the archived weather is scored")
        return None


def load_features():
    from db import load_table

    return load_table("features")


def patchtst_runs(df, calib_days, test_days, calibration_start, split_date, weather=None, verbose=True):
    """Each seed's PatchTST forecasts for the calibration days (trained before them) and the test days (trained before
    the test year), with each weather ({weather: (calib runs, test runs)}), and the held-out losses of seed 42's first
    early-stopping run (the learning curve)."""
    from comparison import day_ahead_values
    from patchtst import fit_published

    values = {"archive": (None, None)}
    if weather is not None:
        values["day_ahead"] = (day_ahead_values(df, calib_days, weather, "calibration days"),
                               day_ahead_values(df, test_days, weather, "test days"))
    runs = {name: ([], []) for name in values}
    curve = []
    for seed in seeds:
        started = time.perf_counter()
        print(f"patchtst seed {seed}: training on the days before {calibration_start}")
        early = fit_published(df, calibration_start, verbose=verbose, seed=seed)
        print(f"patchtst seed {seed}: training on the days before {split_date}")
        final = fit_published(df, split_date, verbose=verbose, seed=seed)
        for name, (calib_values, test_values) in values.items():
            runs[name][0].append(early.predict(df, calib_days, calib_values))
            runs[name][1].append(final.predict(df, test_days, test_values))
        models.mkdir(exist_ok=True)
        final.save(models / f"patchtst_seed{seed}.pt", split_date=split_date)
        if seed == seeds[0]:
            curve = early.valid_losses
        print(f"patchtst seed {seed}: {early.best_epochs} and {final.best_epochs} epochs ({time.perf_counter() - started:.0f}s)")
    return {name: (np.stack(calib), np.stack(test)) for name, (calib, test) in runs.items()}, curve


def table(index, actual, forecasts):
    """Every model's forecasts in one table, for the dashboard and the blends."""
    return pd.DataFrame({"actual": actual, **forecasts}, index=index)


def save_runs(model, runs):
    """Add a model's seed-averaged, calibrated forecasts with each weather ({weather: (calib runs, test runs)}) to the
    saved tables."""
    from comparison import column
    from db import load_table, save_table

    test_table, calib_table = load_table("transformer_forecasts"), load_table("transformer_calibration")
    for name, (calib_runs, test_runs) in runs.items():
        key = column(model, name)
        calib_columns, test_columns, adjustment = calibrated(
            key, seed_average(calib_runs).reshape(-1, 3), seed_average(test_runs).reshape(-1, 3),
            calib_table["actual"].to_numpy())
        test_table, calib_table = add_columns(test_table, test_columns), add_columns(calib_table, calib_columns)
        print(f"added {key} ({len(calib_runs)} run(s) averaged, range adjusted by {adjustment:.0f} MW)")
    save_table(test_table, "transformer_forecasts")
    save_table(calib_table, "transformer_calibration")


def replace_lightgbm(test_table, calib_table, part):
    """The saved tables with LightGBM's and the baseline's columns replaced by `part` (lightgbm_part's result) and
    every other model's kept, after checking they cover the same half hours."""
    from db import save_table

    if not (test_table.index.equals(pd.DatetimeIndex(part["test_index"]))
            and calib_table.index.equals(pd.DatetimeIndex(part["calib_index"]))):
        raise SystemExit("the saved tables cover different half hours, run src/train_patchtst.py in full instead")
    save_table(add_columns(test_table, part["forecasts"]), "transformer_forecasts")
    save_table(add_columns(calib_table, part["calibration"]), "transformer_calibration")
    print("replaced LightGBM's and the baseline's columns in transformer_forecasts and transformer_calibration")
    keys = [column(m, w) for w in ("archive", "day_ahead") for m in ("baseline", "lightgbm")]
    print_scores(scored(add_columns(test_table, part["forecasts"]), keys))


def save_patchtst(runs, curve):
    """Add PatchTST's forecasts to the saved tables, and its learning curve."""
    from db import save_table

    save_runs("patchtst", runs)
    if len(curve):
        save_table(pd.DataFrame({"loss": curve}, index=range(1, len(curve) + 1)), "transformer_training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-patchtst", action="store_true", help="don't train PatchTST here (train it on a GPU)")
    parser.add_argument("--from-file", metavar="FILE", help="on the GPU machine: train PatchTST from an exported file")
    parser.add_argument("--to-file", metavar="FILE", default="patchtst_runs.csv.gz", help="where --from-file saves the forecasts")
    parser.add_argument("--import", dest="import_file", metavar="FILE", help="add PatchTST forecasts made on another machine")
    parser.add_argument("--time-epoch", action="store_true", help="with --from-file: time one epoch, then stop")
    parser.add_argument("--lightgbm-only", action="store_true",
                        help="retrain LightGBM and replace only its and the baseline's columns, keeping every other model's")
    args = parser.parse_args()

    if args.from_file:
        from gpu_files import load, runs_frame

        df, calib_days, test_days, calibration_start, split_date, weather = load(args.from_file)
        check_training_days(df.index, calibration_start)
        if args.time_epoch:
            from forecast_windows import training_windows
            from patchtst import PatchTSTForecaster, defaults

            starts = training_windows(df.index, split_date)
            PatchTSTForecaster().fit(df, starts[:2000], stop_after=1)  # warm-up
            began = time.perf_counter()
            PatchTSTForecaster().fit(df, starts, stop_after=1)
            epoch = time.perf_counter() - began
            raise SystemExit(f"one epoch over {len(starts):,} windows: {epoch:.0f}s, so at most "
                             f"{epoch * defaults['epochs'] / 60:.0f} minutes for {defaults['epochs']} epochs")
        runs, curve = patchtst_runs(df, calib_days, test_days, calibration_start, split_date, weather)
        pd.concat([runs_frame(df.index, calib_days, test_days, *pair, seeds, name) for name, pair in runs.items()]
                  ).to_csv(args.to_file)
        pd.Series(curve, name="loss").to_csv(f"{args.to_file}.curve.csv")
        raise SystemExit(f"saved {args.to_file} and {args.to_file}.curve.csv, import them with --import {args.to_file}")

    if args.import_file:
        from db import load_table
        from gpu_files import read_all

        calib_index, test_index = load_table("transformer_calibration").index, load_table("transformer_forecasts").index
        curve_file = Path(f"{args.import_file}.curve.csv")
        curve = pd.read_csv(curve_file, index_col=0)["loss"].to_numpy() if curve_file.exists() else []
        save_patchtst(read_all(args.import_file, calib_index, test_index), curve)
        print_scores(scored(load_table("transformer_forecasts"), [column(m, w) for w in ("archive", "day_ahead")
                                                                  for m in ("baseline", "lightgbm", "patchtst")]))
        raise SystemExit

    from db import save_table

    print("lightgbm: scoring the baseline and LightGBM in a separate process")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        first = pool.submit(lightgbm_part).result()
    split_date, calibration_start, target = first["split_date"], first["calibration_start"], first["target"]
    first["runs"].to_csv(lightgbm_runs_file)
    print(f"saved each LightGBM seed's forecasts to {lightgbm_runs_file}")
    if args.lightgbm_only:
        from db import load_table

        test_table, calib_table = load_table("transformer_forecasts"), load_table("transformer_calibration")
        replace_lightgbm(test_table, calib_table, first)
        raise SystemExit

    df = load_features()
    check_training_days(df.index, calibration_start)
    calib_days = day_windows(df.index, calibration_start, split_date)
    test_days = day_windows(df.index, split_date)
    actual_calib = df[target].to_numpy()[rows(calib_days)]
    actual_test = df[target].to_numpy()[rows(test_days)]
    print(f"calibration: {len(calib_days)} days from {calibration_start}, test: {len(test_days)} days from {split_date}")

    forecasts, calibration = dict(first["forecasts"]), dict(first["calibration"])
    weather = load_day_ahead()
    weathers = ["archive"] + (["day_ahead"] if weather is not None else [])
    save_table(table(df.index[rows(test_days)], actual_test, forecasts), "transformer_forecasts")
    save_table(table(df.index[rows(calib_days)], actual_calib, calibration), "transformer_calibration")
    print("saved transformer_forecasts and transformer_calibration")

    if not args.skip_patchtst:
        save_patchtst(*patchtst_runs(df, calib_days, test_days, calibration_start, split_date, weather))

    from db import load_table
    from tracking import log_run

    results = scored(load_table("transformer_forecasts"), [column(m, w) for w in weathers
                                                           for m in ("baseline", "lightgbm", "patchtst")])
    print_scores(results)
    log_run(
        experiment="demand-patchtst",
        params={"seeds": ",".join(map(str, seeds)), "split_date": split_date, "calibration_start": calibration_start,
                "test_days": len(test_days)},
        metrics={f"{name}_{key}": value for name, m in results.items() for key, value in m.items()},
        files=[],
    )
