"""Tuning experiment, outside the model comparison: this project's own PatchTST (src/own_patchtst.py) tuned with Optuna,
40 trials (learning rate, weight decay, dropout, model size, layers, patch length, batch size and the same-time lags).
The cross attention head is fixed by design, not searched: the Inside the Transformer page exists to show it. Settings
are scored on four periods, the quarters of the year before the calibration year (forecast_windows.tuning_folds): for
each, the trial is trained exactly as the chosen settings are trained afterwards (src/own_patchtst.py's fit_own), on
the training days before it, stopping early on their last quarter, then again on all of them, and scored by the mean
pinball loss (MW) of its 10%, 50% and 90% forecasts on the period's forecast days. A trial's score is the average over
the four, the score LightGBM's tuning uses too. A trial whose average so far is worse than the median of earlier trials
after the same number of periods is stopped early (median pruning). The calibration year only calibrates the ranges
and the test year is never used to choose anything. The first trial is its own default settings, so the gain from
tuning is visible.

The winning settings are then trained exactly as the default one is (src/own_patchtst.py's own_runs): three seeds, both
weathers, the same calibration. They are the Inside the Transformer page's model (src/walkthrough.py). The results go
to the own_patchtst_tuned_forecasts table, apart from the comparison's tables.

It needs a GPU, so it runs from src/gpu_files.py's export, with the study in a file so it can be stopped and resumed by
running the same command again:
    python experiments/tuning/tune_patchtst.py --from-file gpu_input.csv.gz --study optuna_own_patchtst.db \
        --to-file own_patchtst_tuned_runs.csv.gz                                                   # on the GPU
    python experiments/tuning/tune_patchtst.py --import own_patchtst_tuned_runs.csv.gz --study optuna_own_patchtst.db
                                                                                                   # here"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import optuna

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
docs = Path("docs")
study_name = "own-patchtst-gb-weather-folds"
table = "own_patchtst_tuned_forecasts"
search = ["learning_rate", "weight_decay", "dropout", "d_model", "layers", "hidden", "patch_len", "batch_size", "lags"]


def suggest(trial):
    """The settings to try in this trial. Patches always overlap by half, as in the defaults."""
    patch_len = trial.suggest_categorical("patch_len", [12, 24, 48])
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
        "layers": trial.suggest_int("layers", 1, 3),
        "hidden": trial.suggest_categorical("hidden", [64, 128, 256]),
        "patch_len": patch_len,
        "stride": patch_len // 2,
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "lags": trial.suggest_categorical("lags", [0, 1]),
    }


def best_settings(trial):
    return {**trial.params, "stride": trial.params["patch_len"] // 2}


def period_loss(forecasts, actual):
    """The mean pinball loss (MW) of (half hours, 3) 10%, 50% and 90% forecasts."""
    import numpy as np

    from evaluate import quantile_loss
    from own_patchtst import quantiles

    return float(np.mean([quantile_loss(actual, forecasts[:, i], q) for i, q in enumerate(quantiles)]))


def folds(df):
    """For each tuning period: its start (training uses the days before it), its forecast days and their actual demand."""
    from comparison import rows
    from forecast_windows import day_windows, tuning_folds

    out = []
    for start, end in tuning_folds:
        days = day_windows(df.index, start, end)
        out.append((start, days, df["demand"].to_numpy()[rows(days)]))
    return out


def objective(trial, df, parts):
    import numpy as np

    from evaluate import metrics
    from own_patchtst import fit_own

    settings = suggest(trial)
    started, losses, mapes, epochs = time.perf_counter(), [], [], []
    for step, (start, days, actual) in enumerate(parts):
        model = fit_own(df, start, **settings)
        forecasts = model.predict(df, days).reshape(-1, 3)
        losses.append(period_loss(forecasts, actual))
        mapes.append(float(metrics(actual, forecasts[:, 1])["mape"]))
        epochs.append(model.best_epochs)
        trial.report(float(np.mean(losses)), step)
        if trial.should_prune():
            raise optuna.TrialPruned()
    trial.set_user_attr("fold_losses", losses)
    trial.set_user_attr("mape", float(np.mean(mapes)))
    trial.set_user_attr("best_epoch", float(np.mean(epochs)))
    loss = float(np.mean(losses))
    print(f"trial {trial.number}: loss over the periods {loss:.1f} MW ({time.perf_counter() - started:.0f}s)", flush=True)
    return loss


def describe(trial):
    p = trial.params
    return (f"{trial.number:>5} {trial.value:>11.1f} {trial.user_attrs.get('mape', float('nan')):>6.2f}% "
            f"{trial.user_attrs.get('best_epoch', 0):>6.1f} {p['learning_rate']:>8.1e} {p['dropout']:>7.2f} {p['d_model']:>7} "
            f"{p['layers']:>6} {p['hidden']:>6} {p['patch_len']:>5} {p['batch_size']:>5} {p['lags']:>4}")


def report_study(study):
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise SystemExit("no finished trials yet")
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    print(f"\n{len(done)} finished trials, {pruned} stopped early")
    print(f"{'trial':>5} {'loss MW':>11} {'MAPE':>7} {'epoch':>6} {'lr':>8} {'dropout':>7} {'d_model':>7} "
          f"{'layers':>6} {'hidden':>6} {'patch':>5} {'batch':>5} {'lags':>4}")
    if study.trials[0].state == optuna.trial.TrialState.COMPLETE:
        print(describe(study.trials[0]) + "   <- its own defaults")
    for trial in sorted(done, key=lambda t: t.value)[:5]:
        print(describe(trial))
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-file", metavar="FILE", help="on the GPU machine: tune from src/gpu_files.py's export")
    parser.add_argument("--to-file", metavar="FILE", default="own_patchtst_tuned_runs.csv.gz",
                        help="where the tuned settings' forecasts are saved (the settings and models are saved next to it)")
    parser.add_argument("--import", dest="import_file", metavar="FILE", help="add the tuned forecasts made on another machine")
    parser.add_argument("--study", metavar="FILE", default="optuna_own_patchtst.db", help="the Optuna study's file")
    parser.add_argument("--trials", type=int, default=40, help="how many trials to reach in total (default 40)")
    parser.add_argument("--timeout", type=float, help="stop starting new trials after this many minutes")
    args = parser.parse_args()
    storage = f"sqlite:///{Path(args.study).resolve()}"

    if args.from_file:
        import pandas as pd

        from comparison import check_training_days
        from forecast_windows import seeds, tuning_folds
        from gpu_files import load, runs_frame
        from own_patchtst import defaults, own_runs

        df, calib_days, test_days, calibration_start, split_date, weather = load(args.from_file)
        check_training_days(df.index, tuning_folds[0][0])
        parts = folds(df)
        study = optuna.create_study(
            study_name=study_name, storage=storage, load_if_exists=True, direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42), pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
        if not study.trials:
            study.enqueue_trial({name: defaults[name] for name in search})
        finished = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
        print(f"tuning on {len(parts)} periods (" + ", ".join(f"{s} to {e}" for s, e in tuning_folds) + f"), "
              f"{finished} of {args.trials} trials done before")
        study.optimize(lambda trial: objective(trial, df, parts),
                       n_trials=max(args.trials - finished, 0), timeout=args.timeout * 60 if args.timeout else None)
        report_study(study)
        settings = best_settings(study.best_trial)
        out = Path(args.to_file).parent
        (out / "own_patchtst_tuned.json").write_text(json.dumps(settings, indent=2) + "\n")
        print(f"\nbest: trial {study.best_trial.number}, training it with seeds {', '.join(map(str, seeds))}")
        runs = own_runs(df, calib_days, test_days, calibration_start, split_date, weather, settings=settings,
                        save_to=out, name="own_patchtst_tuned")
        pd.concat([runs_frame(df.index, calib_days, test_days, *pair, seeds, w) for w, pair in runs.items()]
                  ).to_csv(args.to_file)
        raise SystemExit(f"saved {args.to_file}, own_patchtst_tuned.json and the models next to it: import it with "
                         f"--import {args.to_file} --study {args.study}")

    if not args.import_file:
        raise SystemExit("run with --from-file on the GPU machine, then --import here")
    from comparison import column, print_scores, rows, scored
    from db import load_table
    from forecast_windows import calibration_start, day_windows, split_date
    from gpu_files import read_all
    from own_patchtst import save_forecasts

    df = load_table("features")
    calib_days, test_days = day_windows(df.index, calibration_start, split_date), day_windows(df.index, split_date)
    runs = read_all(args.import_file, df.index[rows(calib_days)], df.index[rows(test_days)])
    tuned = save_forecasts(runs, df, calib_days, test_days, name=table, key="own_patchtst_tuned")
    study = optuna.load_study(study_name=study_name, storage=storage)
    done = report_study(study)
    # the tuned own PatchTST next to its own defaults and the official PatchTST at its published defaults (the
    # comparison's); it's never compared with the tuned LightGBM, which starts from a different kind of model
    both = tuned
    try:
        default = load_table("own_patchtst_forecasts").drop(columns="actual")
        both = both.join(default.rename(columns=lambda c: c.replace("patchtst", "own_patchtst", 1)), how="left")
    except ValueError:
        print("own_patchtst_forecasts not found: run src/own_patchtst.py --import first to compare with the defaults")
    try:
        official = load_table("transformer_forecasts")
        both = both.join(official[[c for c in official.columns if c.startswith("patchtst")]], how="left")
    except ValueError:
        print("transformer_forecasts not found: run src/train_patchtst.py --import first to compare with the official one")
    print_scores(scored(both, [column(m, w) for w in runs for m in ("patchtst", "own_patchtst", "own_patchtst_tuned")]))

    if len(done) >= 5:
        import matplotlib.pyplot as plt

        docs.mkdir(exist_ok=True)
        ax = optuna.visualization.matplotlib.plot_param_importances(study)
        ax.figure.set_size_inches(7, 4)
        ax.figure.tight_layout()
        ax.figure.savefig(docs / "patchtst_tuning.png", dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
        print("saved docs/patchtst_tuning.png")
