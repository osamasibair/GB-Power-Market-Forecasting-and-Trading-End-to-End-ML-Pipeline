"""Forecast windows: which past demand each forecast sees, and the weather and calendar inputs for the day it forecasts.
Doesn't import pytorch, so scripts that also train LightGBM can use it without loading both libraries in one process:
on macOS their threading libraries clash and the process freezes or crashes.

Every model that learns from the data trains on the same days: its training targets lie from first_training_day, the
first day every model can forecast with its own published history (TiDE's 720 half hours is the longest), to the day
before the year it forecasts. PatchTST and TiDE stop training early as their published recipes do, on the last quarter
of those days (held_out), then train again on all of them for that many epochs, so they learn from the same days too."""
import numpy as np
import pandas as pd

calibration_start = "2024-09-01"  # the calibration year: every model's range is calibrated and every blend chosen on it
split_date = "2025-09-01"  # the test year: never seen in training or in any choice
history_steps = 336  # PatchTST's published history (its ETTm1 script's seq_len 336)
longest_history = 720  # TiDE's published history (its ETTm1 script's hist_len 720), the longest of the trained models
first_training_day = "2023-01-24"  # the first midnight with 720 half hours of history and the gap behind it
held_out_share = 0.25  # the official ETTm1 split: 12 months to train, 4 to stop early on, so a quarter of the 16
gap_steps = 32
horizon = 48
steps_ahead = gap_steps + horizon  # from the 08:00 cutoff to the end of the forecast day: what sequence models forecast
seeds = (42, 1, 2)  # every model that trains is trained with each and its forecasts averaged
# where the tuning experiments (experiments/tuning/) score their settings: the four quarters of the year before the
# calibration year, each forecast by a model trained on the training days before it (rolling origin), so the
# calibration year only calibrates the ranges and the test year only tests
tuning_folds = (("2023-09-01", "2023-12-01"), ("2023-12-01", "2024-03-01"), ("2024-03-01", "2024-06-01"),
                ("2024-06-01", "2024-09-01"))
weather = ["temperature_2m", "shortwave_radiation", "hdd", "wind_speed_10m", "relative_humidity_2m", "cloud_cover",
           "temperature_24h", "temperature_72h"]  # GB-wide (src/gb_weather.py), every model's weather inputs
covariates = weather + ["is_holiday", "is_christmas"]
cycles = {"period": 48, "dayofweek": 7, "dayofyear": 365.25}
names = covariates + [f"{kind}_{name}" for name in cycles for kind in ("sin", "cos")]


def covariate_matrix(df):
    columns = [df[name].to_numpy(dtype=np.float32) for name in covariates]
    for name, length in cycles.items():
        angle = 2 * np.pi * df[name].to_numpy(dtype=np.float32) / length
        columns += [np.sin(angle), np.cos(angle)]
    return np.stack(columns, axis=1).astype(np.float32)


def covariate_columns(use_weather=True):
    """Which columns of covariate_matrix to use. all of them, or without tomorrows weather (calendar only)."""
    return np.array([i for i, name in enumerate(names) if use_weather or name not in weather])


def windows(index, first=None, last=None, stride=1, history=history_steps):
    """Positions where a forecast window starts: `history` half hours of history, then the gap, then 48 half hours in
    [first, last)."""
    starts = np.arange(gap_steps + history, len(index) - horizon + 1, stride)
    span = index[starts + horizon - 1] - index[starts - gap_steps - history]
    starts = starts[span == pd.Timedelta(minutes=30) * (history + gap_steps + horizon - 1)]
    if first is not None:
        starts = starts[index[starts] >= pd.Timestamp(first)]
    if last is not None:
        starts = starts[index[starts + horizon - 1] < pd.Timestamp(last)]
    return starts


def day_windows(index, first=None, last=None):
    """Windows that start at UK midnight on days with 48 half hours, the forecasts the live job makes (clock change days are skipped)."""
    local = index.tz_localize("UTC").tz_convert("Europe/London")
    dates = pd.Series(local.date)
    full_day = (dates.map(dates.value_counts()) == horizon).to_numpy()
    midnight = (local.hour == 0) & (local.minute == 0) & full_day
    starts = windows(index, first, last)
    return starts[midnight[starts]]


def training_windows(index, last):
    """Every half-hourly window a sequence model trains on: all its targets, from the 08:00 cutoff to the end of the
    forecast day, lie from first_training_day to `last`, and the longest history is there, so every model's windows are
    the same whatever its own history."""
    starts = windows(index, last=last, history=longest_history)
    return starts[index[starts - gap_steps] >= pd.Timestamp(first_training_day)]


def held_out(index, starts, last):
    """Split training windows for early stopping: those whose targets all lie in the first three quarters of the days
    from first_training_day to `last`, and those whose targets all lie in the last quarter. Windows that straddle the
    two are left out of both, so no target is in both."""
    first = pd.Timestamp(first_training_day)
    boundary = (first + (pd.Timestamp(last) - first) * (1 - held_out_share)).normalize()
    cutoff, end = index[starts - gap_steps], index[starts + horizon - 1]
    return starts[end < boundary], starts[cutoff >= boundary]


def sort_quantiles(forecasts):
    """The one sorting step every model's forecasts go through: the 10%, 50% and 90% forecasts (the last axis) put in
    order, so they never cross."""
    return np.sort(forecasts, axis=-1)


def arrays(df, starts, history=history_steps, steps=horizon):
    """For each window: the `history` half hours of demand up to the 08:00 cutoff, then the weather and calendar inputs
    and the actual demand for the last `steps` half hours up to the end of the forecast day (the 48 of the forecast day,
    or steps_ahead for everything from the cutoff)."""
    if len(starts) and starts.min() < gap_steps + history:
        raise ValueError(f"a window starts before {history} half hours of history are available")
    demand = df["demand"].to_numpy(dtype=np.float32)
    ahead = starts[:, None] + np.arange(horizon - steps, horizon)
    past = demand[starts[:, None] + np.arange(-gap_steps - history, -gap_steps)]
    return past, covariate_matrix(df)[ahead], demand[ahead]