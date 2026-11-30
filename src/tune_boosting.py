"""Choose and tune the gradient boosting models, LightGBM and XGBoost, with the same budget and rules as every other
model, so the comparison between gradient boosting and deep learning is fair. Every choice is made on the two validation
years in validation.py (each forecast by a model trained on the data from the first training day every model shares up
to the year), and scored like every other model's: by the pinball loss in MW of the 10%, 50% and 90% forecasts
(validation.pinball_mw), averaged over the two years. Each model forecasts with three quantile models, and its forecast
is the 50% one, as for every other model. The test year stays unseen.

Both models get the same weather and calendar inputs as every other model (forecast_windows.known_inputs), with no
selection, and read past demand through lag columns. One command runs all of a model's steps, in this order:
1. Lookback: how far back its lags reach, from the same options as every other model (7 to 42 days,
   forecast_windows.lookbacks), with the default settings. Beyond the 7 days of lags the models had, each extra week
   adds the demand at the same time that many weeks earlier.
2. Settings: 60 optuna trials with that lookback, the same budget as every model, run 4 at a time like every model's
   (src/parallel.py). The first trial run is the default settings, so the gain from tuning is visible. Trials aren't
   pruned. The study is kept in the shared database, so it can be stopped with Ctrl+C and resumed by running this again.
3. Confirm: each trial uses one seed, so the best three are scored with all five seeds, as for every tuned model, and
   the one with the lowest average wins.
4. Recheck: the lookback is compared again with the tuned settings (five seeds, since tuned settings sample rows and
   columns), and the winner is kept; the settings aren't tuned again, so it's one pass, as for every model.
5-9. The final model, as for every model (src/final_model.py): the tuned settings trained with each of the five seeds
   up to the calibration year and up to the test year, the forecasts averaged, the 80% range calibrated on the
   calibration year, and the result added to transformer_forecasts and transformer_calibration as <model>_tuned.
Then the default version, as for every model with settings to choose: steps 5-9 with the library's defaults and the
step 1 lookback, saved as <model>_default.
Every step's runs are split across the workers. Worker 0 also saves the lookback (models/<model>_lookback.json) and the
settings (models/<model>_tuned.json).
    python src/tune_boosting.py --model lightgbm --workers 4 --worker 0     (and --worker 1, 2, 3 at the same time)

With default settings neither model has any randomness (no row or column sampling), so the lookback check trains once
instead of once per seed: five seeds would give five identical results.

Doesn't import PyTorch: on macOS, LightGBM or XGBoost and PyTorch in one process can crash, because each brings its own
OpenMP library."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from evaluate import metrics
from forecast_windows import first_training_day, known_inputs, lookbacks, sort_quantiles
from parallel import Board, keep_file, sampler, search, shared, start_with, storage
from validation import before, best_so_far, edge_settings, fold_rows, folds, pinball_mw

models = Path("models")
docs = Path("docs")
seeds = [42, 1, 2, 3, 4]
quantiles = (0.1, 0.5, 0.9)
target = "demand"
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

# the defaults: each library's own published defaults, every one of them (LightGBM 4.7.0's LGBMRegressor, XGBoost
# 3.4.1's XGBRegressor: 100 trees, a learning rate of 0.1 and 0.3), as every model starts from its published defaults
defaults = {
    "lightgbm": {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 20,
                 "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0},
    "xgboost": {"n_estimators": 100, "learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1.0,
                "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0},
}
# the lags every lookback has: same time yesterday (or two days ago), same time last week, and the 24 hour average
# ending two days earlier
lag_base = ["demand_lag_recent", "demand_lag_336", "demand_roll_96"]


# each model's search ranges: where the starting rule puts them (validation.starting_range, see suggest), then every
# widening by the rule (validation.edge_settings), one step past the end its best setting reached, each listed in
# docs/decisions.md. After the first search (published_4w): both models' trees (500 to 1000), LightGBM's leaves (10 to
# 5) and XGBoost's depth (4 to 3). After the second (published_wide1_4w): both models' trees (1000 to 2000), LightGBM's
# leaves (5 to 2, the fewest a tree can have) and L2 (5 to 10), and XGBoost's depth (3 to 2). After the third
# (published_wide2_4w): both models' trees (2000 to 5000)
ranges = {
    "lightgbm": {"n_estimators": (20, 5000), "learning_rate": (0.02, 0.5), "num_leaves": (2, 100),
                 "min_child_samples": (5, 100), "subsample": (0.2, 1.0), "colsample_bytree": (0.2, 1.0),
                 "reg_lambda": (0.0, 10.0)},
    "xgboost": {"n_estimators": (20, 5000), "learning_rate": (0.1, 1.0), "max_depth": (2, 8),
                "min_child_weight": (0.2, 5.0), "subsample": (0.2, 1.0), "colsample_bytree": (0.2, 1.0),
                "reg_lambda": (0.2, 5.0)},
}
# each widened setting's starting range
widened = {"lightgbm": {"n_estimators": (20, 500), "num_leaves": (10, 100), "reg_lambda": (0.0, 5.0)},
           "xgboost": {"n_estimators": (20, 500), "max_depth": (4, 8)}}


def suggest(name, trial):
    """The settings to try in this trial: each library's own settings. Each range started two steps either side of its
    published default, by the rule every model's ranges start from (validation.starting_range): two steps on the 1-2-5
    scale for numbers (searched on the log scale), the default +-2 for tree depth, stopping at a setting's natural limit.
    A default of 0 has no steps on that scale, so it runs from 0 to the top the same setting gets in the other model of
    its pair: LightGBM's L2 runs to XGBoost's top (5). Both L2 penalties are searched on a linear scale, so they're
    searched the same way. Then the rule every model's search follows (validation.edge_settings): a range whose best
    setting comes out in its outer 10% is widened by one step and that model's search rerun (ranges), so each model's
    best version lies inside what is searched."""
    r = ranges[name]
    common = {
        "n_estimators": trial.suggest_int("n_estimators", *r["n_estimators"], log=True),
        "learning_rate": trial.suggest_float("learning_rate", *r["learning_rate"], log=True),
    }
    if name == "lightgbm":
        size = {"num_leaves": trial.suggest_int("num_leaves", *r["num_leaves"], log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", *r["min_child_samples"], log=True)}
    else:
        size = {"max_depth": trial.suggest_int("max_depth", *r["max_depth"]),
                "min_child_weight": trial.suggest_float("min_child_weight", *r["min_child_weight"], log=True)}
    return {**common, **size,
            "subsample": trial.suggest_float("subsample", *r["subsample"], log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *r["colsample_bytree"], log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", *r["reg_lambda"])}


def make_model(name, settings, quantile, seed=42):
    """A quantile model. LightGBM bags every iteration, which does nothing when subsample is 1."""
    if name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(**settings, objective="quantile", alpha=quantile, subsample_freq=1, random_state=seed,
                                 verbose=-1)
    if name == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(**settings, objective="reg:quantileerror", quantile_alpha=quantile, tree_method="hist",
                                random_state=seed)
    raise ValueError(f"unknown model {name!r}")


def has_randomness(settings):
    return settings["subsample"] < 1 or settings["colsample_bytree"] < 1


def seeds_for(settings):
    """Five seeds when the settings sample rows or columns, one when they don't (the five would be identical)."""
    return seeds if has_randomness(settings) else seeds[:1]


def add_lags(df):
    """The demand at the same time 14, 21, ... 42 days earlier, for the longer lookbacks. Matched by time, so a gap in
    the data gives a missing value (which both models handle) rather than the wrong day."""
    df = df.copy()
    for days in range(14, max(lookbacks) + 1, 7):
        df[f"demand_lag_{days}d"] = df[target].shift(freq=pd.Timedelta(days=days)).reindex(df.index)
    return df


def lag_columns(days):
    """The lags for a lookback of `days`: the base ones, plus the same time each week back to `days`."""
    if days not in lookbacks:
        raise ValueError(f"lookback must be one of {lookbacks}, not {days!r}")
    return lag_base + [f"demand_lag_{d}d" for d in range(14, days + 1, 7)]


def columns_for(days):
    """Every model's weather and calendar inputs, plus the lags for a lookback of `days`."""
    return known_inputs + lag_columns(days)


def quantile_forecasts(name, settings, columns, fit_part, rows, seed=42):
    """The 10%, 50% and 90% forecasts for `rows`, shape (rows, 3), from three models trained on fit_part, sorted by the
    step every model's forecasts go through (forecast_windows.sort_quantiles), so they never cross."""
    out = [make_model(name, settings, q, seed).fit(fit_part[columns], fit_part[target]).predict(rows[columns])
           for q in quantiles]
    return sort_quantiles(np.stack(out, axis=1))


def year_scores(name, settings, columns, years, seed=42):
    """For each validation year (data before it, its forecast rows): the pinball loss in MW and the median's MAPE."""
    out = []
    for fit_part, year in years:
        predicted = quantile_forecasts(name, settings, columns, fit_part, year, seed)
        actual = year[target].to_numpy()
        out.append({"loss": pinball_mw(actual, predicted, quantiles),
                    "mape": float(metrics(actual, predicted[:, 1])["mape"])})
    return out


def compare(name, settings, options, years, board=None, tag="", worker=0, workers=1):
    """Score each option, a {label: columns} dict, on both validation years: per year and on average (which decides),
    averaged over the seeds when the settings have randomness, with the spread between seeds. Best first; on an exact
    tie the simpler option (fewer columns) comes first. The runs are split across the workers (parallel.shared)."""
    jobs = [[label, seed] for label in options for seed in seeds_for(settings)]
    scores = shared(board, tag, jobs, lambda job: year_scores(name, settings, options[job[0]], years, job[1]), worker,
                    workers)
    results = []
    for label, columns in options.items():
        runs = [run for job, run in zip(jobs, scores) if job[0] == label]
        losses = np.array([[year["loss"] for year in run] for run in runs])
        mapes = np.array([[year["mape"] for year in run] for run in runs])
        both = losses.mean(axis=1)
        results.append({"option": label, "columns": columns,
                        **{f"loss_year{i + 1}": float(losses[:, i].mean()) for i in range(len(years))},
                        "loss": float(both.mean()), "loss_std": float(both.std(ddof=1)) if len(runs) > 1 else 0.0,
                        "mape": float(mapes.mean())})
    return sorted(results, key=lambda r: (r["loss"], len(r["columns"])))  # on a tie, the option with fewer columns


# each model's study is named after the last time its search changed; "published": a new study for both when their
# defaults became the libraries' own (100 trees, learning rates of 0.1 and 0.3), after wide2_4w started from 500 trees
# and 0.05; "published_wide1", "published_wide2" and "published_wide3": the widenings of those ranges
search_round = {"lightgbm": "published_wide3_4w", "xgboost": "published_wide3_4w"}
# ends of a range that can't go further, so a best setting there isn't a reason to widen: a tree needs at least 2
# leaves and 1 level, no L2 penalty is the least, rows and columns can't be sampled above all of them, and XGBoost's learning rate can't go above 1 (its documented
# range is 0 to 1; LightGBM's has no top, so its 0.5 is still an edge)
natural_ends = {("num_leaves", "low"): 2, ("max_depth", "low"): 1, ("reg_lambda", "low"): 0.0, ("subsample", "high"): 1.0,
                ("colsample_bytree", "high"): 1.0, ("learning_rate", "high"): 1.0}


def study_name(name, days, sampler_seed=42):
    """Each model and lookback gets its own study, a new one each time that model's ranges are widened, and a separate
    one for a search started from another sampler seed (to see how much the result depends on the search's luck)."""
    seed = "" if sampler_seed == 42 else f"_seed{sampler_seed}"
    return f"{name}_{days}d_{search_round[name]}{seed}"


def tuned_forecasts(name, df, calib, test, settings, columns, calibration_start, split_date, seeds=seeds, board=None,
                    tag="", worker=0, workers=1, key=None):
    """The tuned model's forecasts and 80% range on the calibration and test years, made like every other model's
    (src/final_model.py): each seed trained from the first training day to the calibration year to forecast it and
    calibrate the range, then to the test year to forecast that, the runs split across the workers. Each seed's
    10/50/90% forecasts are averaged; each seed's test MAPE is kept, to show the spread between seeds."""
    from final_model import combine, seed_runs

    fit_parts = {"calibration": df[(df.index >= first_training_day) & (df.index < calibration_start)],
                 "test": df[(df.index >= first_training_day) & (df.index < split_date)]}
    forecast_rows = {"calibration": calib, "test": test}
    calibration_runs, test_runs = seed_runs(
        lambda seed, part: quantile_forecasts(name, settings, columns, fit_parts[part], forecast_rows[part], seed),
        seeds, board, tag, worker, workers)
    return combine(key or f"{name}_tuned", calibration_runs, test_runs, calib[target].to_numpy(), test[target].to_numpy())


def confirm(name, trials, columns, years, scores=None, board=None, tag="", worker=0, workers=1):
    """Score each of `trials` with every seed and return them with the loss averaged over the seeds, best first, the
    same check every tuned model gets. Each trial's own run is its seed 42 result, so only the other seeds are trained;
    settings with no randomness give the same result for every seed, so they aren't trained again. The runs are split
    across the workers (parallel.shared). `scores` (for tests) replaces year_scores."""
    scores = scores or year_scores
    by_number = {trial.number: {k: trial.params[k] for k in defaults[name]} for trial in trials}
    jobs = [[number, seed] for number, settings in by_number.items() for seed in seeds_for(settings)[1:]]
    runs = shared(board, tag, jobs, lambda job: float(np.mean(
        [year["loss"] for year in scores(name, by_number[job[0]], columns, years, job[1])])), worker, workers)
    results = []
    for trial in trials:
        settings = by_number[trial.number]
        losses = [trial.value] + [loss for job, loss in zip(jobs, runs) if job[0] == trial.number]
        losses += [trial.value] * (len(seeds) - len(losses))  # no randomness: every seed gives the seed 42 result
        results.append({"trial": trial, "settings": settings, "losses": losses, "mean": float(np.mean(losses)),
                        "std": float(np.std(losses, ddof=1))})
    return sorted(results, key=lambda r: r["mean"])


def print_comparison(title, results, label):
    print(f"\n{title}")
    print(f"{label:>48} {'year 1':>10} {'year 2':>10} {'average (decides)':>22} {'MAPE':>7}")
    for r in results:
        print(f"{r['option']:>48} {r['loss_year1']:>7.1f} MW {r['loss_year2']:>7.1f} MW "
              f"{r['loss']:>11.1f} ± {r['loss_std']:.1f} MW {r['mape']:>6.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(defaults), default="lightgbm")
    parser.add_argument("--trials", type=int, default=60,
                        help="how many finished trials, across all the workers (default 60, the same budget as every model)")
    parser.add_argument("--confirm", type=int, default=3,
                        help="how many of the best trials to score with every seed before choosing (default 3)")
    parser.add_argument("--workers", type=int, default=1, help="how many workers share the runs (4 for every model)")
    parser.add_argument("--worker", type=int, default=0, help="this worker's number, 0 to --workers - 1")
    parser.add_argument("--sampler-seed", type=int, default=42,
                        help="the seed the search starts from (default 42); another seed gets its own study")
    parser.add_argument("--search-only", action="store_true",
                        help="stop after the trials and the best loss after every 20, saving nothing else: to compare "
                             "searches started from different seeds")
    args = parser.parse_args()
    name, worker, workers = args.model, args.worker, args.workers
    if not 0 <= worker < workers:
        raise SystemExit(f"--worker must be 0 to {workers - 1}")

    from db import load_table
    from forecast_windows import day_windows
    from quantiles import calibration_start
    from train import split_date
    from train_patchtst import rows

    df = add_lags(load_table("features"))
    calib = df.iloc[rows(day_windows(df.index, calibration_start, split_date))]
    test = df.iloc[rows(day_windows(df.index, split_date))]
    years = [(before(df, start), fold_rows(df, start, end)) for start, end in folds]
    span = ", ".join(f"{start} to {end} ({len(year) // 48} days)" for (start, end), (_, year) in zip(folds, years))
    print(f"validation years {span}, each forecast by a model trained from {first_training_day} to the year")
    print(f"worker {worker} of {workers}")
    models.mkdir(exist_ok=True)
    shared_db = storage(models / "optuna_boosting.db")
    board = Board(models / "optuna_boosting.db", f"{name}_{search_round[name]}")
    options = {f"{d} days": columns_for(d) for d in lookbacks}

    # 1. lookback, with the default settings
    results = compare(name, defaults[name], options, years, board, "lookback", worker, workers)
    print_comparison(f"1. {name} lookback, default settings ({len(seeds_for(defaults[name]))} run each):", results,
                     "lookback")
    days = int(results[0]["option"].split()[0])
    print(f"\nchosen: {days} days, margin over the runner-up {results[1]['loss'] - results[0]['loss']:.1f} MW")
    columns = columns_for(days)

    # 2. the settings: the shared search
    study = optuna.create_study(study_name=study_name(name, days, args.sampler_seed), storage=shared_db,
                                load_if_exists=True, direction="minimize")
    study.sampler = sampler(study, worker, args.sampler_seed)
    start_with(study, board, defaults[name], worker, workers)
    print(f"\n2. {name}: lookback {days} days, {args.trials} trials shared by {workers} worker(s), tuning by the "
          "pinball loss in MW")

    def objective(trial):
        scores = year_scores(name, suggest(name, trial), columns, years)
        for i, year in enumerate(scores, start=1):
            trial.set_user_attr(f"loss_year{i}", year["loss"])
            trial.set_user_attr(f"mape_year{i}", year["mape"])
        return float(np.mean([year["loss"] for year in scores]))

    try:
        done = search(study, objective, args.trials)
    except KeyboardInterrupt:
        raise SystemExit("\nstopped, keeping the trials finished so far (run again to continue)")
    first = next((t for t in done if t.params == defaults[name]), None)
    print(f"\n{len(done)} finished trials: the defaults, then the best five")
    for trial in ([first] if first else []) + [t for t in sorted(done, key=lambda t: t.value) if t is not first][:5]:
        a = trial.user_attrs
        note = "   <- default settings" if trial is first else ""
        print(f"  trial {trial.number:>3}: {trial.value:7.1f} MW (years {a['loss_year1']:.1f}, {a['loss_year2']:.1f}), "
              f"MAPE {np.mean([a['mape_year1'], a['mape_year2']]):.2f}%  {trial.params}{note}")
    print("best loss after: " + ", ".join(f"{n} trials {v:.1f} MW" for n, v in best_so_far([t.value for t in done])))
    if args.search_only:
        raise SystemExit

    # 3. confirm the best few with every seed
    top = sorted(done, key=lambda t: t.value)[:args.confirm]
    print(f"\n3. scoring the best {len(top)} trials with seeds {', '.join(map(str, seeds))}")
    confirmed = confirm(name, top, columns, years, board=board, tag=f"confirm|{study.study_name}", worker=worker,
                        workers=workers)
    print(f"{'trial':>7} {'one seed':>9} {'five seeds (decides)':>24}")
    for r in confirmed:
        print(f"{r['trial'].number:>7} {r['trial'].value:>6.1f} MW {r['mean']:>14.1f} ± {r['std']:.1f} MW")
    best, settings = confirmed[0]["trial"], confirmed[0]["settings"]
    default_loss = first.value if first else float("nan")
    print(f"\nbest: trial {best.number}, {confirmed[0]['mean']:.1f} MW over five seeds vs {default_loss:.1f} MW with "
          "the defaults")
    edges = edge_settings(best.params, best.distributions, natural_ends)
    print("best settings in the outer 10% of their range (widen and rerun): "
          + (", ".join(f"{n} {v:.4g} ({side})" for n, v, side in edges) if edges else "none"))

    # 4. recheck the lookback with the tuned settings
    rechecked = compare(name, settings, options, years, board, f"recheck|{study.study_name}|{best.number}", worker,
                        workers)
    print_comparison(f"4. {name} lookback rechecked with the tuned settings ({len(seeds_for(settings))} seeds each):",
                     rechecked, "lookback")
    final_days = int(rechecked[0]["option"].split()[0])
    print(f"\nmargin over the runner-up: {rechecked[1]['loss'] - rechecked[0]['loss']:.1f} MW; the tuned model reads "
          f"{final_days} days" + (f" instead of {days}" if final_days != days else ""))

    # 5-9. the final model: the ten runs split across the workers, then worker 0 saves it with the choices
    print(f"\n5-9. training the tuned settings with seeds {', '.join(map(str, seeds))} and averaging their forecasts")
    result = tuned_forecasts(name, df, calib, test, settings, columns_for(final_days), calibration_start, split_date,
                             board=board, tag=f"final|{study.study_name}|{best.number}|{final_days}", worker=worker,
                             workers=workers)
    print(f"\ndefault version, steps 5-9: the library's defaults with the step 1 lookback ({days} days)")
    default_result = tuned_forecasts(name, df, calib, test, defaults[name], columns, calibration_start, split_date,
                                     seeds=seeds_for(defaults[name]), board=board, tag=f"default|{days}",
                                     worker=worker, workers=workers, key=f"{name}_default")
    if worker != 0:
        print(f"worker {worker} done: worker 0 saves the choices and the final models")
        raise SystemExit  # finished without an error, so a command chained after this one runs

    from final_model import save
    from tracking import log_run

    lookback_path, tuned_path = models / f"{name}_lookback.json", models / f"{name}_tuned.json"
    lookback_path.write_text(json.dumps({"lookback_days": final_days, "before_recheck": days}, indent=2) + "\n")
    tuned_path.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"saved {lookback_path}: {lookback_path.read_text().strip()}")
    print(f"saved {tuned_path}: {tuned_path.read_text().strip()}")
    keep_file(board, lookback_path)
    keep_file(board, tuned_path)
    m = save(f"{name}_tuned", result)
    spread = result["seed_mapes"]
    print("\ndefault version:")
    m_default = save(f"{name}_default", default_result)

    docs.mkdir(exist_ok=True)
    import matplotlib.pyplot as plt

    ax = optuna.visualization.matplotlib.plot_param_importances(study)
    ax.figure.set_size_inches(7, 4)
    ax.figure.tight_layout()
    ax.figure.savefig(docs / f"{name}_tuning.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)

    log_run(experiment=f"demand-{name}-tuning", params={**settings, "lookback_days": final_days, "workers": workers},
            metrics={"validation_loss": best.value, "validation_loss_5_seeds": confirmed[0]["mean"],
                     "validation_loss_5_seeds_std": confirmed[0]["std"], "default_validation_loss": default_loss,
                     "trials": len(done),
                     "test_mape": m["mape"], "test_coverage": m["coverage"], "test_width": m["width"],
                     "test_coverage_raw": result["test_coverage_before"], "default_test_mape": m_default["mape"],
                     "default_test_coverage": m_default["coverage"],
                     "default_test_coverage_raw": default_result["test_coverage_before"],
                     "test_mape_single_seed_mean": float(np.mean(spread)),
                     "test_mape_single_seed_std": float(np.std(spread, ddof=1))},
            files=[tuned_path, lookback_path])
