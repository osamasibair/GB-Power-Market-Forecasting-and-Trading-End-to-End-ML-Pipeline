"""Tuning experiment, outside the model comparison: LightGBM tuned with Optuna, 40 trials (the number of trees, learning
rate, leaves, minimum rows per leaf, row and column sampling and L2 penalty). Settings are scored on four periods, the
quarters of the year before the calibration year (forecast_windows.tuning_folds): for each, the trial's 10%, 50% and
90% quantile models are trained on the training days before it (from the same first day every model trains on),
exactly as the tuned settings are trained afterwards, and scored by their mean pinball loss on its forecast days (the
loss every model trains with, which scores the range as well as the middle forecast). A trial's score is the average
over the four, so a setting has to do well across seasons, not suit one stretch. The own PatchTST's tuning chooses the
same way (experiments/tuning/tune_patchtst.py). The calibration year only calibrates the ranges and the test year is
never used to choose anything. The first trial is LightGBM at its library defaults, the comparison's version, so the
gain from tuning is visible. LightGBM trains in seconds, so trials aren't pruned.

The tuned settings are then trained exactly as the comparison trains LightGBM (src/train_patchtst.py): its 10%, 50% and
90% quantile models, three seeds averaged, trained before the calibration year to calibrate the range and before the
test year to forecast it, scored with both weathers. The results go to the lightgbm_tuned_forecasts table, apart from
the comparison's tables, and each seed's forecasts to data/lightgbm_tuned_runs.csv.gz, as every model's are
(src/seed_scores.py scores each seed). Running this again once the 40 trials have finished runs no more trials: it only
trains the best settings again.

The study is saved in models/optuna_lightgbm_gb.db, so it can be stopped with Ctrl+C and resumed by running this again,
and the best settings are written to models/lightgbm_tuned.json. Run after src/train_patchtst.py:
    python experiments/tuning/tune_lightgbm.py"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import lightgbm as lgb
import numpy as np
import optuna

from comparison import (
    calibrated,
    column,
    print_scores,
    rows,
    scored,
    seed_average,
    training_rows,
)
from evaluate import metrics, quantile_loss
from forecast_windows import (
    calibration_start,
    day_windows,
    seeds,
    split_date,
    tuning_folds,
)
from gpu_files import runs_table
from train import features, target

models = Path("models")
docs = Path("docs")
tuned_path = models / "lightgbm_tuned.json"
storage = f"sqlite:///{models / 'optuna_lightgbm_gb.db'}"
table = "lightgbm_tuned_forecasts"
runs_file = "data/lightgbm_tuned_runs.csv.gz"
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
# LightGBM's library defaults, the comparison's version: the first trial
defaults = {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 20,
            "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0}
quantiles = (0.1, 0.5, 0.9)


def suggest(trial):
    """The settings to try in this trial."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 3000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
    }


def make_model(settings, quantile, seed=42):
    """LightGBM's `quantile` model with `settings`. Bagging happens every iteration, which does nothing when subsample
    is 1, so the defaults give the comparison's LightGBM."""
    return lgb.LGBMRegressor(objective="quantile", alpha=quantile, **settings, subsample_freq=1, random_state=seed,
                             verbose=-1)


def period_loss(settings, fit_part, scored):
    """The mean pinball loss (MW) on `scored` of the 10%, 50% and 90% models with `settings` trained on `fit_part`, and
    the MAPE of the 50% model."""
    actual = scored[target].to_numpy()
    predicted = {q: make_model(settings, q).fit(fit_part[features], fit_part[target]).predict(scored[features])
                 for q in quantiles}
    loss = float(np.mean([quantile_loss(actual, predicted[q], q) for q in quantiles]))
    return loss, float(metrics(actual, predicted[0.5])["mape"])


def folds(df):
    """For each tuning period: the rows trained on (the training days before it) and the rows of its forecast days."""
    return [(training_rows(df, start), df.iloc[rows(day_windows(df.index, start, end))]) for start, end in tuning_folds]


def objective(trial, parts):
    settings = suggest(trial)
    scores = [period_loss(settings, fit_part, scored) for fit_part, scored in parts]
    trial.set_user_attr("fold_losses", [loss for loss, _ in scores])
    trial.set_user_attr("mape", float(np.mean([mape for _, mape in scores])))
    return float(np.mean([loss for loss, _ in scores]))


def tuned_runs(df, days, settings):
    """The tuned settings trained as the comparison trains LightGBM: {weather: (calib runs, test runs)}, each seed's
    10%, 50% and 90% forecasts, trained before the calibration year for it and before the test year for the test
    year. `days` is {weather: (calibration rows, test rows)}."""
    def fit(part, seed):
        return {q: make_model(settings, q, seed).fit(part[features], part[target]) for q in quantiles}

    early = [fit(training_rows(df, calibration_start), seed) for seed in seeds]
    final = [fit(training_rows(df, split_date), seed) for seed in seeds]

    def forecasts(fitted, part):
        return np.stack([np.stack([f[q].predict(part[features]) for q in quantiles], axis=-1) for f in fitted])

    return {w: (forecasts(early, calib), forecasts(final, test)) for w, (calib, test) in days.items()}


def describe(trial):
    p = trial.params
    return (f"{trial.number:>5} {trial.value:>8.1f} {trial.user_attrs.get('mape', float('nan')):>6.2f}% "
            f"{p['n_estimators']:>6} {p['learning_rate']:>7.3f} {p['num_leaves']:>6} "
            f"{p['min_child_samples']:>9} {p['subsample']:>9.2f} {p['colsample_bytree']:>8.2f} {p['reg_lambda']:>7.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=40, help="how many finished trials to reach in total (default 40)")
    args = parser.parse_args()

    import pandas as pd

    from day_ahead import day_rows
    from db import load_table, save_table
    from tracking import log_run

    df = load_table("features")
    calib_days, test_days = day_windows(df.index, calibration_start, split_date), day_windows(df.index, split_date)
    calib, test = df.iloc[rows(calib_days)], df.iloc[rows(test_days)]
    parts = folds(df)

    models.mkdir(exist_ok=True)
    study = optuna.create_study(study_name="lightgbm-gb-weather-folds", storage=storage, load_if_exists=True,
                                direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    if not study.trials:
        study.enqueue_trial(defaults)
    done_before = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    print(f"tuning on {len(tuning_folds)} periods: " + ", ".join(f"{s} to {e}" for s, e in tuning_folds))
    try:
        study.optimize(lambda trial: objective(trial, parts), n_trials=max(args.trials - done_before, 0))
    except KeyboardInterrupt:
        print("\nstopped, keeping the trials finished so far (run again to continue)")

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise SystemExit("no finished trials yet")
    print(f"\n{len(done)} finished trials")
    print(f"{'trial':>5} {'loss MW':>8} {'MAPE':>7} {'trees':>6} {'lr':>7} {'leaves':>6} {'min child':>9} {'subsample':>9} {'columns':>8} {'lambda':>7}")
    print(describe(study.trials[0]) + "   <- library defaults (the comparison's LightGBM)")
    for trial in sorted(done, key=lambda t: t.value)[:5]:
        print(describe(trial))
    best = study.best_trial
    tuned_path.write_text(json.dumps(best.params, indent=2) + "\n")
    print(f"\nbest: trial {best.number}, pinball loss over the four periods {best.value:.1f} MW vs "
          f"{study.trials[0].value:.1f} MW at the defaults, saved its settings to {tuned_path}")

    try:
        weather = load_table("day_ahead_weather")
    except ValueError:
        weather = None
    days = {"archive": (calib, test)}
    if weather is not None:
        days["day_ahead"] = (day_rows(df, calib_days, weather)[0], day_rows(df, test_days, weather)[0])
    print(f"\ntraining the tuned settings with seeds {', '.join(map(str, seeds))} (10%, 50% and 90% models, twice each)")
    runs = tuned_runs(df, days, best.params)
    runs_table(runs, df.index, calib_days, test_days, seeds).to_csv(runs_file)
    print(f"saved each seed's forecasts to {runs_file}")
    actual_calib, actual_test = calib[target].to_numpy(), test[target].to_numpy()
    out = {"actual": actual_test}
    for w, (calib_runs, test_runs) in runs.items():
        _, test_columns, _ = calibrated(column("lightgbm_tuned", w), seed_average(calib_runs), seed_average(test_runs),
                                        actual_calib)
        out.update(test_columns)
        mapes = [metrics(actual_test, run[:, 1])["mape"] for run in test_runs]
        print(f"  {column('lightgbm_tuned', w)}: test MAPE by seed {', '.join(f'{m:.2f}%' for m in mapes)}")
    tuned = pd.DataFrame(out, index=test.index)
    save_table(tuned, table)
    print(f"saved {table}")

    keys = [column(m, w) for w in runs for m in ("lightgbm", "lightgbm_tuned")]
    try:
        comparison = load_table("transformer_forecasts")
        both = tuned.join(comparison.drop(columns="actual"), how="left")
    except ValueError:
        both = tuned
    results = scored(both, keys)
    print_scores(results)

    if len(done) >= 5:
        import matplotlib.pyplot as plt

        docs.mkdir(exist_ok=True)
        ax = optuna.visualization.matplotlib.plot_param_importances(study)
        ax.figure.set_size_inches(7, 4)
        ax.figure.tight_layout()
        ax.figure.savefig(docs / "lightgbm_tuning.png", dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
        print("saved docs/lightgbm_tuning.png")

    log_run(experiment="demand-lightgbm-tuning", params=best.params,
            metrics={"tuning_loss": best.value, "default_tuning_loss": study.trials[0].value,
                     "tuning_mape": best.user_attrs["mape"],
                     "trials": len(done), **{f"{k}_{m}": v for k, r in results.items() for m, v in r.items()}},
            files=[tuned_path])
