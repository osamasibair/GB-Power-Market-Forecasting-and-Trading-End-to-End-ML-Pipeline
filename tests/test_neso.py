import numpy as np
import pandas as pd
import pytest

from forecast_windows import horizon
from neso import align, compare


def raw_rows(date, periods, forecast=30000):
    return pd.DataFrame({"Date": date, "Settlement_Period": np.arange(1, periods + 1), "Demand_Forecast": forecast,
                         "Publish_Datetime": f"{pd.Timestamp(date) - pd.Timedelta(days=1):%Y-%m-%d}T08:45:00Z"})


def test_settlement_periods_become_utc_half_hours_across_the_clock_changes():
    out = align(pd.concat([raw_rows("2026-01-10", 48), raw_rows("2026-03-29", 46), raw_rows("2026-07-01", 48)]))
    assert out.index[0] == pd.Timestamp("2026-01-10 00:00")  # winter: UK time is UTC
    spring = out.loc["2026-03-28 23:00":"2026-03-29 23:00"]
    assert len(spring) == 46 and spring.index[0] == pd.Timestamp("2026-03-29 00:00")
    summer = out.loc["2026-06-30 23:00":"2026-07-01 22:30"]
    assert summer.index[0] == pd.Timestamp("2026-06-30 23:00") and len(summer) == 48  # BST midnight is 23:00 UTC


def test_models_are_compared_with_neso_on_the_days_it_forecast_in_full():
    index = pd.date_range("2026-01-01", periods=4 * horizon, freq="30min")
    rng = np.random.default_rng(0)
    actual = 30000 + rng.normal(0, 500, len(index))
    table = pd.DataFrame({"actual": actual, "good": actual + rng.normal(0, 100, len(index))}, index=index)
    neso = pd.DataFrame({"neso": actual + rng.normal(0, 800, len(index))}, index=index)
    neso.iloc[horizon + 3, 0] = np.nan  # day 2 incomplete
    result, days, skipped = compare(table, neso, ["good"])
    assert (days, skipped) == (3, 1)
    by_model = result.set_index("model")
    assert by_model.loc["good", "mape"] < by_model.loc["neso", "mape"] and by_model.loc["good", "dm"] < 0
    kept = np.r_[0:horizon, 2 * horizon:4 * horizon]
    assert by_model.loc["neso", "mae"] == pytest.approx(np.abs(actual[kept] - neso["neso"].to_numpy()[kept]).mean())
