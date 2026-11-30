import numpy as np
import pandas as pd
import pytest
from synthetic import make_features

from day_ahead import columns, day_rows, replace_covariates, usable_lead, window_values
from forecast_windows import day_windows, gap_steps, horizon, names, steps_ahead


def previous_runs(index, offset=100.0):
    """A day_ahead_weather table whose previous day N values are the archive's plus N times `offset`, so the lead used
    can be read back from the value."""
    df = make_features(days=40)
    frame = pd.DataFrame(index=index)
    for column in columns():
        name, lead = column.rsplit("_previous_day", 1)
        frame[column] = df[name].reindex(index).to_numpy() + int(lead) * offset
    return frame


def test_the_shortest_lead_whose_run_was_readable_at_the_cutoff_is_used():
    cutoff = pd.Timestamp("2024-02-01 08:00")
    times = pd.DatetimeIndex(["2024-02-01 09:00", "2024-02-02 02:00", "2024-02-02 02:30", "2024-02-02 23:30"])
    # previous day 1 is a run from 24 hours before, readable 6 hours after it starts: usable up to 18 hours after the cutoff
    assert list(usable_lead(times, cutoff)) == [1, 1, 2, 2]


def test_each_window_gets_the_weather_known_at_its_own_cutoff():
    df = make_features(days=40)
    days = day_windows(df.index)[-3:]
    values, missing = window_values(df.index, days, previous_runs(df.index), df)
    assert missing == 0 and values["temperature_2m"].shape == (3, steps_ahead)
    offset = values["temperature_2m"] - df["temperature_2m"].to_numpy()[days[:, None] + np.arange(horizon - steps_ahead, horizon)]
    leads = np.round(offset / 100).astype(int)
    assert (leads[:, :37] == 1).all() and (leads[:, 37:] == 2).all()  # up to 02:00 on the forecast day, then day 2
    assert np.allclose(values["hdd"], np.clip(15.5 - values["temperature_2m"], 0, None))


def test_a_missing_value_falls_back_to_the_next_lead_then_to_the_archive():
    df = make_features(days=40)
    days = day_windows(df.index)[-1:]
    weather = previous_runs(df.index)
    first = df.index[days[0] - gap_steps]
    weather.loc[first, "temperature_2m_previous_day1"] = np.nan
    weather.loc[first + pd.Timedelta(minutes=30), ["temperature_2m_previous_day1", "temperature_2m_previous_day2",
                                                   "temperature_2m_previous_day3"]] = np.nan
    values, missing = window_values(df.index, days, weather, df)
    archive = df["temperature_2m"].to_numpy()[days[0] - gap_steps:days[0] + 2 - gap_steps]
    assert values["temperature_2m"][0, 0] == pytest.approx(archive[0] + 200)  # previous day 2 instead
    assert values["temperature_2m"][0, 1] == pytest.approx(archive[1]) and missing == 1  # none usable: archived


def test_day_rows_give_each_forecast_days_rows_their_own_cutoffs_weather():
    df = make_features(days=40)
    days = day_windows(df.index)[-2:]
    out, missing = day_rows(df, days, previous_runs(df.index))
    assert len(out) == 2 * horizon and missing == 0
    assert out.index.equals(df.index[(days[:, None] + np.arange(horizon)).ravel()])
    assert np.allclose(out["demand"], df.loc[out.index, "demand"])  # only the weather changes
    assert not np.allclose(out["temperature_2m"], df.loc[out.index, "temperature_2m"])


def test_replacing_covariates_changes_only_the_weather_columns():
    matrix = np.ones((2, steps_ahead, len(names)))
    values = {"temperature_2m": np.full((2, steps_ahead), 7.0), "hdd": np.zeros((2, steps_ahead))}
    out = replace_covariates(matrix, None, values, names)
    assert (out[..., names.index("temperature_2m")] == 7).all() and (out[..., names.index("hdd")] == 0).all()
    assert (out[..., names.index("is_holiday")] == 1).all() and (matrix == 1).all()
