"""Every model's scores for each seed and for its seeds' average, with both weathers, read from each model's saved
forecasts files (every seed's 10%, 50% and 90% forecasts for the calibration and test years). Each seed's forecasts
and the average go through the same steps as every model's (src/comparison.py): sorted, the 80% range calibrated on
the calibration year, then scored on the same test days. Zero-shot Chronos-2 and the same-time-last-week baseline have
no seeds (one isn't trained and the other is last week's demand), so each shows one run. A seeded model must have
exactly the seeds in forecast_windows.seeds, and each average is checked against the forecasts saved in the model's
table. The scores are printed and saved to the seed_scores table.
Run after every model's forecasts are saved (src/train_patchtst.py, src/ridge.py, src/tide.py, src/chronos2.py,
src/own_patchtst.py and the two tunings in experiments/tuning/):
    python src/seed_scores.py"""
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import calibrated, column, seed_average, summary
from forecast_windows import seeds
from gpu_files import check_seeds, read_files, read_runs, weathers

data = Path("data")
weather_names = {"day_ahead": "08:00 weather", "archive": "archived weather"}
# (name, part, forecasts files, version in the file or None, seeded, (saved table, column) its average is checked against)
models = [
    ("Chronos-2 fine-tuned", "comparison", [f"chronos2_runs_{s}.csv.gz" for s in seeds], "chronos2_finetuned", True,
     ("transformer_forecasts", "chronos2_finetuned")),
    ("TiDE", "comparison", [f"tide_runs_{s}.csv.gz" for s in seeds], None, True, ("transformer_forecasts", "tide")),
    ("PatchTST (official)", "comparison", ["patchtst_runs.csv.gz"], None, True, ("transformer_forecasts", "patchtst")),
    ("Chronos-2 zero-shot", "comparison", [f"chronos2_runs_{seeds[0]}.csv.gz"], "chronos2_covariates", False,
     ("transformer_forecasts", "chronos2_covariates")),
    ("LightGBM", "comparison", ["lightgbm_runs.csv.gz"], None, True, ("transformer_forecasts", "lightgbm")),
    ("Ridge", "comparison", ["ridge_runs.csv.gz"], None, True, ("transformer_forecasts", "ridge")),
    ("Tuned LightGBM", "outside the comparison", ["lightgbm_tuned_runs.csv.gz"], None, True,
     ("lightgbm_tuned_forecasts", "lightgbm_tuned")),
    ("Own PatchTST", "outside the comparison", ["own_patchtst_runs.csv.gz"], None, True,
     ("own_patchtst_forecasts", "patchtst")),
    ("Tuned own PatchTST", "outside the comparison", ["own_patchtst_tuned_runs.csv.gz"], None, True,
     ("own_patchtst_tuned_forecasts", "own_patchtst_tuned")),
]
baseline = ("Naive baseline", "comparison")


def scores_row(name, part, run, weather, result):
    return {"model": name, "part": part, "run": run, "weather": weather, **result}


def calibrated_scores(calib, test, actual_calib, actual_test):
    """One set of forecasts ((half hours, 3) for each year) calibrated and scored as every model's are, and its middle
    forecast for the test year."""
    _, columns, _ = calibrated("m", calib, test, actual_calib)
    return summary(actual_test, columns["m"], columns["m_low"], columns["m_high"]), columns["m"]


def model_scores(name, part, frame, seeded, calib_times, test_times, actual_calib, actual_test):
    """A model's scores for each seed and its seeds' average with each weather in `frame` (a forecasts file), as rows,
    and the average's middle test-year forecast for each weather. A seeded model must have exactly forecast_windows.seeds;
    one that isn't has a single run."""
    rows, middles = [], {}
    for weather in [w for w in weathers if w in set(frame["weather"])]:
        part_frame = frame[frame["weather"] == weather]
        found = list(dict.fromkeys(int(s) for s in part_frame["seed"]))
        if seeded:
            check_seeds(part_frame, seeds)
            found = list(seeds)
        elif len(found) != 1:
            raise SystemExit(f"{name} has no seeds, so it should have one run with the {weather} weather, not {found}")
        runs = [read_runs(part_frame[part_frame["seed"] == seed], calib_times, test_times, weather) for seed in found]
        calib_runs, test_runs = [r[0][0] for r in runs], [r[1][0] for r in runs]
        if seeded:
            for seed, calib, test in zip(found, calib_runs, test_runs):
                result, _ = calibrated_scores(calib, test, actual_calib, actual_test)
                rows.append(scores_row(name, part, f"seed {seed}", weather, result))
            result, middles[weather] = calibrated_scores(seed_average(calib_runs), seed_average(test_runs), actual_calib,
                                                         actual_test)
            rows.append(scores_row(name, part, f"{len(found)}-seed average", weather, result))
        else:
            result, middles[weather] = calibrated_scores(seed_average(calib_runs), seed_average(test_runs), actual_calib,
                                                         actual_test)
            rows.append(scores_row(name, part, "1 run", weather, result))
    return rows, middles


def baseline_scores(test_table):
    """The same-time-last-week baseline with each weather (the same forecasts: it reads no weather), one run."""
    actual = test_table["actual"].to_numpy()
    return [scores_row(*baseline, "1 run", w, summary(actual, test_table[column("baseline", w)].to_numpy()))
            for w in weathers if column("baseline", w) in test_table]


def check_average(name, middles, saved):
    """Stop if a model's seed average from its forecasts file differs from the forecasts saved in its table, so the
    scores here are those of the saved forecasts."""
    for weather, middle in middles.items():
        key = column(saved[1], weather)
        if key not in saved[0]:
            raise SystemExit(f"{name}: {key} isn't in its saved table, run its script again")
        difference = float(np.max(np.abs(saved[0][key].to_numpy() - middle)))
        if difference > 0.01:
            raise SystemExit(f"{name}: the average of its forecasts file differs from its saved forecasts by up to "
                             f"{difference:.2f} MW ({key}), run its script again")


def all_scores(load_table, folder=data):
    """Every model's rows, in the order of `models`, with the baseline after the comparison's models."""
    test_table, calib_table = load_table("transformer_forecasts"), load_table("transformer_calibration")
    calib_times, test_times = calib_table.index, test_table.index
    actual_calib, actual_test = calib_table["actual"].to_numpy(), test_table["actual"].to_numpy()
    missing = [str(folder / f) for _, _, files, *_ in models for f in files if not (folder / f).exists()]
    if missing:
        raise SystemExit("missing forecasts files (run their models' scripts first): " + ", ".join(sorted(set(missing))))
    rows, tables = [], {}
    for name, part, files, version, seeded, (table_name, key) in models:
        frame = read_files([folder / f for f in files])
        if version is not None:
            frame = frame[frame["version"] == version]
        found, middles = model_scores(name, part, frame, seeded, calib_times, test_times, actual_calib, actual_test)
        if table_name not in tables:
            tables[table_name] = load_table(table_name).reindex(test_times)
        check_average(name, middles, (tables[table_name], key))
        rows += found
        if name == "Ridge":
            rows += baseline_scores(test_table)
    return pd.DataFrame(rows)


def print_table(scores):
    print(f"\n{'model':22} {'run':16} " + " ".join(f"{weather_names[w] + ' MAPE':>22} {'MAE':>7} {'in range':>9}"
                                                    for w in ("day_ahead", "archive")))
    for (name, run), group in scores.groupby(["model", "run"], sort=False):
        cells = []
        for w in ("day_ahead", "archive"):
            r = group[group["weather"] == w]
            if r.empty:
                cells.append(f"{'-':>22} {'-':>7} {'-':>9}")
                continue
            r = r.iloc[0]
            coverage = f"{r['coverage']:8.1f}%" if pd.notna(r.get("coverage")) else f"{'-':>9}"
            cells.append(f"{r['mape']:21.2f}% {r['mae']:7.0f} {coverage}")
        print(f"{name:22} {run:16} " + " ".join(cells))


if __name__ == "__main__":
    from db import load_table, save_table

    scores = all_scores(load_table)
    print_table(scores)
    save_table(scores, "seed_scores")
    print("\nsaved the seed_scores table")
