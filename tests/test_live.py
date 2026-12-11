import datetime

import pandas as pd

from live import already_forecast, before_cutoff


def london(text):
    return pd.Timestamp(text, tz="Europe/London")


def test_a_run_delayed_past_midnight_is_before_the_cutoff():
    assert before_cutoff(london("2026-12-11 03:08"))
    assert before_cutoff(london("2026-12-11 07:59"))


def test_runs_after_the_cutoff_go_ahead_in_winter_and_summer():
    assert not before_cutoff(london("2026-12-11 08:47"))
    assert not before_cutoff(london("2026-12-11 13:17"))
    assert not before_cutoff(london("2026-07-11 09:47"))
    assert not before_cutoff(london("2026-12-11 23:59"))


def forecasts(start, periods):
    index = pd.date_range(start, periods=periods, freq="30min")
    return pd.DataFrame({"forecast": 30000.0}, index=index)


def test_a_complete_day_counts_as_already_forecast():
    earlier = forecasts("2026-12-12 00:00", 48)
    assert already_forecast(earlier, datetime.date(2026, 12, 12))
    assert not already_forecast(earlier, datetime.date(2026, 12, 13))


def test_uk_days_are_used_not_utc_days():
    # in summer the UK day starts at 23:00 UTC the day before
    earlier = forecasts("2026-07-11 23:00", 48)
    assert already_forecast(earlier, datetime.date(2026, 7, 12))


def test_a_partly_saved_day_or_no_table_is_not_already_forecast():
    assert not already_forecast(forecasts("2026-12-12 00:00", 30), datetime.date(2026, 12, 12))
    assert not already_forecast(None, datetime.date(2026, 12, 12))
    assert not already_forecast(forecasts("2026-12-12 00:00", 0), datetime.date(2026, 12, 12))
