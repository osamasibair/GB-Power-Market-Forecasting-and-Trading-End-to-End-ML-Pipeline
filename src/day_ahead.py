"""The weather forecast each model would really have had at the 08:00 cutoff, for rescoring the calibration and test
years without retraining any model. The models are trained on Open-Meteo's archived forecasts (the Historical Forecast
API), which stitch the newest run in for every hour, so an hour late on the forecast day can come from a run made after
08:00 the day before. Here each forecast window's weather comes instead from Open-Meteo's Previous Runs API (the same
default model): for each half hour, the value with the shortest lead time whose run could have been read by the cutoff.

Open-Meteo's "previous day N" value for an hour comes from a run made at least N x 24 hours before it (the first N x 24
hours of each run are left out), and a run is generally readable 4 to 6 hours after it starts, so a "previous day N"
value is usable at the cutoff if the hour is at most N x 24 hours minus 6 hours after it. For the forecast day that
means previous day 1 up to 02:00 and previous day 2 after; an hour with no usable value falls back to the next day, and
any hour left without one keeps its archived value and is counted.

The weather is GB-wide, like the training data's: the previous runs are fetched at every region's point and averaged
with the same weights (src/gb_weather.py). Heating degree-days and the 24 and 72 hour average temperatures are worked
out from it as src/features.py does, with the half hours before the cutoff (already past) keeping their archived
temperatures.
    python src/day_ahead.py      # fetch the previous runs for the calibration and test years into day_ahead_weather
Every model's run then makes a second set of forecasts with this weather (window_values), with no retraining."""
import time

import numpy as np
import pandas as pd

from forecast_windows import gap_steps, horizon, steps_ahead
from gb_weather import (
    gb_average,
    variables,  # the weather the models read, besides what's worked out from temperature
    weather_model,
)
from gb_weather import regions as weather_points

url = "https://previous-runs-api.open-meteo.com/v1/forecast"
recent = {"temperature_24h": 48, "temperature_72h": 144}  # src/features.py's recent temperatures: half hours averaged
leads = (1, 2, 3)  # previous day 1, 2 and 3
run_delay = pd.Timedelta(hours=6)  # how long after a run starts it's generally readable (Open-Meteo: 4 to 6 hours)


def columns():
    return [f"{name}_previous_day{lead}" for name in variables for lead in leads]


def fetch_point(start, end, lat, lon):
    """Every previous-day value of the weather the models read at one point, hourly."""
    from ingest import session

    query = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "hourly": ",".join(columns()),
             "models": weather_model, "timezone": "UTC"}
    response = session.get(url, params=query, timeout=120)
    response.raise_for_status()
    return pd.DataFrame(response.json()["hourly"])


def gb_wide(points):
    """GB-wide previous-day values, half hourly (interpolated from hourly, as the archived weather is in
    src/preprocess.py), in UTC like the features table. An hour missing at any region stays missing."""
    points = points.assign(time=pd.to_datetime(points["time"]))
    frame = gb_average(points, strict=False)
    return frame.resample("30min").interpolate(method="time", limit_area="inside").rename_axis("timestamp")


def fetch(start, end):
    """The GB-wide previous-day values of every weather the models read, from every region's point."""
    frames = []
    for point in weather_points.itertuples():
        frame = fetch_point(start, end, point.latitude, point.longitude)
        frame.insert(1, "region", point.region)
        frames.append(frame)
        print(f"previous runs: {point.region} ({point.city})")
        time.sleep(0.5)
    return gb_wide(pd.concat(frames, ignore_index=True))


def usable_lead(times, cutoff):
    """For each half hour, the shortest lead (1, 2 or 3 days) whose run could have been read by `cutoff`."""
    times = pd.DatetimeIndex(times)
    out = np.zeros(len(times), dtype=int)
    for lead in reversed(leads):
        out[(times + run_delay - pd.Timedelta(days=lead)) <= cutoff] = lead
    return out


def window_values(index, starts, weather, archive):
    """The weather as known at each window's 08:00 cutoff, for the 80 half hours from the cutoff to the end of the
    forecast day: {name: (windows, 80)} for every weather input (forecast_windows.weather), and how many values had no
    usable previous-run value and kept the archived one. `weather` is the day_ahead_weather table, `archive` the
    features table the models were trained on."""
    starts = np.asarray(starts)
    positions = starts[:, None] + np.arange(horizon - steps_ahead, horizon)
    times = index[positions.ravel()]
    cutoffs = index[np.repeat(starts - gap_steps, steps_ahead)]
    out, missing = {}, 0
    for name in variables:
        chosen = archive[name].to_numpy(np.float64)[positions.ravel()].copy()
        found = np.zeros(len(times), dtype=bool)
        first = usable_lead(times, cutoffs)
        for lead in leads:
            values = weather[f"{name}_previous_day{lead}"].reindex(times).to_numpy(np.float64)
            take = ~found & (first <= lead) & (first > 0) & ~np.isnan(values)
            chosen[take] = values[take]
            found |= take
        missing += int((~found).sum())
        out[name] = chosen.reshape(positions.shape)
    out["hdd"] = np.clip(15.5 - out["temperature_2m"], 0, None)  # as src/features.py works it out
    longest = max(recent.values())
    before = starts[:, None] - gap_steps + np.arange(1 - longest, 0)  # the half hours before each cutoff: already past
    past = archive["temperature_2m"].to_numpy(np.float64)[before]
    temperature = np.concatenate([past, out["temperature_2m"]], axis=1)
    for name, length in recent.items():  # a rolling mean ending at each of the 80 half hours, as in src/features.py
        totals = np.cumsum(np.pad(temperature, ((0, 0), (1, 0))), axis=1)
        ends = np.arange(longest, longest + steps_ahead)
        out[name] = (totals[:, ends] - totals[:, ends - length]) / length
    return out, missing


def day_rows(df, days, weather):
    """The features rows of each forecast day (48 per day, in order) with the weather as known at its cutoff, for the
    models that read one row per half hour (LightGBM, ridge). Each half hour belongs to one forecast day, so one table
    holds them all."""
    values, missing = window_values(df.index, days, weather, df)
    rows = (np.asarray(days)[:, None] + np.arange(horizon)).ravel()
    out = df.iloc[rows].copy()
    for name, value in values.items():
        out[name] = value[:, gap_steps:].ravel().astype(out[name].dtype)
    return out, missing


def replace_covariates(matrix, windows, values, names):
    """The covariate rows (windows, 80, inputs) of sequence models with their weather columns replaced by `values`."""
    matrix = np.array(matrix, copy=True)
    for name, value in values.items():
        if name in names:
            matrix[:, :, names.index(name)] = value[:, -matrix.shape[1]:]
    return matrix


if __name__ == "__main__":
    from db import save_table
    from forecast_windows import calibration_start, split_date

    first = (pd.Timestamp(calibration_start) - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    last = (pd.Timestamp(split_date) + pd.Timedelta(days=366)).strftime("%Y-%m-%d")
    weather = fetch(first, last)
    print(f"{len(weather):,} half hours from {weather.index.min()} to {weather.index.max()}, "
          f"{int(weather.isna().sum().sum()):,} missing values")
    save_table(weather, "day_ahead_weather")
    print("saved day_ahead_weather")
