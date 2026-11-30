"""Blend the models: every weighted average of every model in the comparison, with weights in steps of 5% that add up
to 1, scored on the calibration year, and the one with the lowest calibration-year MAPE kept as the final blend. Its
80% range is the same weighted average of the models' ranges, calibrated on the calibration year like every model's
(src/comparison.py). It's then scored once on the test year. With the day-ahead weather (src/day_ahead.py) the blend
is chosen again from the models' day-ahead forecasts, on the calibration year, the same way. Run once every model is
in the tables:
    python src/ensemble.py"""
import itertools

import numpy as np
import pandas as pd

weights = np.round(np.arange(0, 1.0001, 0.05), 2)  # the shares the dashboard's sliders move in
candidates = ["lightgbm", "ridge", "patchtst", "tide", "chronos", "chronos2", "chronos2_covariates", "chronos2_finetuned"]
steps = 20  # weights in steps of 1/20 = 5%


def available(calib, test, weather="archive"):
    """The models with forecasts and ranges in both tables, with `weather` (their columns: comparison.column)."""
    from comparison import column

    keys = [column(m, weather) for m in candidates]
    return [k for k in keys if all(f"{k}{part}" in frame for frame in (calib, test) for part in ("", "_low", "_high"))]


def all_weights(n_models, steps=steps):
    """Every way of sharing `steps` parts between `n_models` models, as weights adding up to 1: (blends, models)."""
    out = []
    for cuts in itertools.combinations(range(steps + n_models - 1), n_models - 1):
        edges = (-1, *cuts, steps + n_models - 1)
        out.append([edges[i + 1] - edges[i] - 1 for i in range(n_models)])
    return np.asarray(out, dtype=np.float32) / steps


def stack(frame, models, part=""):
    return np.stack([frame[f"{m}{part}"].to_numpy(np.float32) for m in models])


def mapes(weights, frame, models, chunk=2000):
    """The MAPE of every blend in `weights` on `frame`, in chunks so the blends' forecasts never all sit in memory."""
    middle, actual = stack(frame, models), frame["actual"].to_numpy(np.float32)
    out = np.empty(len(weights), dtype=np.float64)
    for first in range(0, len(weights), chunk):
        blended = weights[first:first + chunk] @ middle
        out[first:first + chunk] = (np.abs(blended - actual) / actual).mean(axis=1) * 100
    return out


def blend(frame, models, shares):
    """The (rows, 3) 10%, middle and 90% forecasts of the blend with these shares."""
    shares = np.asarray(shares, dtype=np.float32)
    return np.stack([shares @ stack(frame, models, part) for part in ("_low", "", "_high")], axis=-1)


def score(calib, test, shares):
    """A blend's calibration-year MAPE and its test-year MAPE, MAE, coverage and width, with its range calibrated like
    every model's, for shares {model: weight} (the dashboard's sliders)."""
    from comparison import calibrated

    models, values = list(shares), list(shares.values())
    calib_columns, test_columns, adjustment = calibrated("blend", blend(calib, models, values), blend(test, models, values),
                                                         calib["actual"].to_numpy())
    actual_calib, actual_test = calib["actual"].to_numpy(), test["actual"].to_numpy()
    low, high = test_columns["blend_low"], test_columns["blend_high"]
    return {
        "calibration_mape": float(np.mean(np.abs(calib_columns["blend"] - actual_calib) / actual_calib) * 100),
        "test_mape": float(np.mean(np.abs(test_columns["blend"] - actual_test) / actual_test) * 100),
        "test_mae": float(np.mean(np.abs(test_columns["blend"] - actual_test))),
        "adjustment": adjustment,
        "test_coverage": float(((actual_test >= low) & (actual_test <= high)).mean() * 100),
        "test_width": float(np.mean(high - low)),
    }


def search(calib, test, models):
    """Every blend's calibration-year and test-year MAPE, best on the calibration year first."""
    weights = all_weights(len(models))
    table = pd.DataFrame(weights, columns=models)
    table["calibration_mape"] = mapes(weights, calib, models)
    table["test_mape"] = mapes(weights, test, models)
    return table.sort_values("calibration_mape", ignore_index=True)


if __name__ == "__main__":
    from comparison import add_columns, calibrated, column, print_scores, scored
    from db import load_table, save_table
    from tracking import log_run

    calib, test = load_table("transformer_calibration"), load_table("transformer_forecasts")
    for weather in ("archive", "day_ahead"):
        models = available(calib, test, weather)
        if not models:
            continue
        key = column("blend", weather)
        print(f"\n{key}: every blend of {', '.join(models)} in steps of 5%")
        table = search(calib, test, models)
        shares = table.iloc[0][models].to_numpy(np.float64)
        calib_columns, test_columns, adjustment = calibrated(key, blend(calib, models, shares), blend(test, models, shares),
                                                             calib["actual"].to_numpy())
        test, calib = add_columns(test, test_columns), add_columns(calib, calib_columns)
        suffix = "" if weather == "archive" else "_dayahead"
        save_table(table.head(1000), f"ensemble_search{suffix}")
        save_table(pd.DataFrame({"model": models, "weight": shares}), f"ensemble_best{suffix}")
        print(f"{len(table):,} blends, best five on the calibration year:")
        print(table.head(5).round(3).to_string(index=False))
        print("the final blend: " + ", ".join(f"{w:.0%} {m}" for m, w in zip(models, shares) if w > 0))
        print(f"best possible on the test year: {table['test_mape'].min():.2f}% (for reference only, not a fair choice)")
        results = scored(test, [key, *models])
        print_scores(results)
        log_run(experiment="demand-ensemble", params={"weather": weather, **{f"{m}_weight": w for m, w in zip(models, shares)}},
                metrics={f"blend_{k}": v for k, v in results[key].items()} | {"blend_adjustment_mw": adjustment}, files=[])
    save_table(test, "transformer_forecasts")
    save_table(calib, "transformer_calibration")
