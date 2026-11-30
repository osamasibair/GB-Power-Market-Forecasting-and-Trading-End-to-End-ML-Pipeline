"""The steps every model's forecasts go through, so the comparison is about the models alone: the 10%, 50% and 90%
forecasts of every seed averaged, sorted so they never cross, and the 80% range calibrated on the calibration year by
the same conformal adjustment (widened or narrowed until 80% of the calibration year's actual demand falls inside it,
never past the median). Doesn't import pytorch or LightGBM, so any script can use it."""
import numpy as np
import pandas as pd

from evaluate import metrics
from forecast_windows import (
    first_training_day,
    gap_steps,
    horizon,
    sort_quantiles,
    training_windows,
)


def rows(starts):
    """The rows of the half hours forecast by the day windows at `starts`."""
    return (np.asarray(starts)[:, None] + np.arange(horizon)).ravel()


def conformal_adjustment(actual, low, high, coverage=0.8):
    """How far to move the 10% and 90% forecasts out (or in, if negative) so `coverage` of `actual` falls inside."""
    return float(np.quantile(np.maximum(low - actual, actual - high), coverage))


def seed_average(runs):
    """Each seed's forecasts (seeds, half hours, 3) averaged, then sorted: the model's forecasts."""
    return sort_quantiles(np.mean(np.asarray(runs, dtype=np.float64), axis=0))


def calibrated(key, calib, test, actual_calib):
    """A model's (half hours, 3) calibration-year and test-year 10%, 50% and 90% forecasts as table columns, sorted,
    with the range calibrated on the calibration year: {key, key_low, key_high} for each year, and the adjustment in
    MW."""
    calib = sort_quantiles(np.asarray(calib, dtype=np.float64))
    test = sort_quantiles(np.asarray(test, dtype=np.float64))
    adjustment = conformal_adjustment(actual_calib, calib[:, 0], calib[:, 2])

    def columns(forecast):
        return {key: forecast[:, 1], f"{key}_low": np.minimum(forecast[:, 0] - adjustment, forecast[:, 1]),
                f"{key}_high": np.maximum(forecast[:, 2] + adjustment, forecast[:, 1])}

    return columns(calib), columns(test), adjustment


def summary(actual, middle, low=None, high=None):
    result = metrics(actual, middle)
    if low is not None:
        result["coverage"] = ((actual >= low) & (actual <= high)).mean() * 100
        result["width"] = (high - low).mean()
    return {name: float(value) for name, value in result.items()}


def training_rows(df, last):
    """The rows a model that reads one row per half hour (LightGBM, ridge) trains on: from first_training_day to `last`,
    the same days the sequence models' training targets cover."""
    return df[(df.index >= pd.Timestamp(first_training_day)) & (df.index < pd.Timestamp(last))]


def check_training_days(index, last):
    """Stop if the data can't give every model its history for the first training day, which would make the sequence
    models' training days start later than the others'."""
    starts = training_windows(index, last)
    if not len(starts):
        raise SystemExit(f"no training windows before {last}")
    first_cutoff = index[starts[0] - gap_steps]
    if first_cutoff.normalize() != pd.Timestamp(first_training_day).normalize():
        raise SystemExit(f"the first training window's cutoff is {first_cutoff}, not on {first_training_day}: the data"
                         " doesn't give every model its history from that day, so forecast_windows.first_training_day"
                         " must be moved to the first day it does")


def add_columns(table, forecasts):
    """The saved forecast table with a model's columns added, replacing any from an earlier run."""
    table = table.copy()
    for name, values in forecasts.items():
        if len(values) != len(table):
            raise SystemExit(f"{name} has {len(values)} rows but the table has {len(table)}, run src/train_patchtst.py again")
        table[name] = values
    return table


def scored(table, keys):
    """Every model in `keys` that's in the table, scored on its actual demand."""
    actual = table["actual"].to_numpy()
    out = {}
    for key in keys:
        if key in table:
            interval = (table[f"{key}_low"].to_numpy(), table[f"{key}_high"].to_numpy()) if f"{key}_low" in table else ()
            out[key] = summary(actual, table[key].to_numpy(), *interval)
    return out


def print_scores(scores):
    print(f"\n{'model':24} {'MAE':>7} {'RMSE':>7} {'MAPE':>7} {'in range':>9} {'width':>8}")
    for name, m in scores.items():
        interval = f"{m['coverage']:8.1f}% {m['width']:6.0f} MW" if "coverage" in m else f"{'-':>9} {'-':>8}"
        print(f"{name:24} {m['mae']:7.0f} {m['rmse']:7.0f} {m['mape']:6.2f}% {interval}")


def column(model, weather):
    """A model's columns in the tables: its name for the archived weather it trained on, with _dayahead for the weather
    known at each cutoff (src/day_ahead.py), the headline results."""
    return model if weather == "archive" else f"{model}_dayahead"


def day_ahead_values(df, days, weather, label=""):
    """src/day_ahead.py's window_values for these days, printing how many half hours kept their archived weather."""
    from day_ahead import window_values

    values, missing = window_values(df.index, days, weather, df)
    if missing:
        print(f"{label}: {missing:,} half hours had no usable previous run and kept the archived weather")
    return values
