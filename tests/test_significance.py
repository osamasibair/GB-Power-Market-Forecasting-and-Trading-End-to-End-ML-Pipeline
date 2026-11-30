import numpy as np
import pandas as pd
import pytest

from forecast_windows import horizon
from significance import (
    confidence_set,
    daily_losses,
    diebold_mariano,
    holm,
    mape_difference_intervals,
    newey_west,
    pair_tests,
)


def make_table(days=120, seed=0, noises=None):
    noises = noises or {"lightgbm": 600, "good": 300, "close": 300}
    rng = np.random.default_rng(seed)
    actual = 30000 + 4000 * np.sin(np.arange(days * horizon) / 7.6)
    table = {"actual": actual}
    for model, noise in noises.items():
        middle = actual + rng.normal(0, noise, len(actual))
        table.update({model: middle, f"{model}_low": middle - 800, f"{model}_high": middle + 800})
    return pd.DataFrame(table, index=pd.date_range("2025-09-01", periods=days * horizon, freq="30min"))


def test_daily_losses_have_one_row_per_day():
    table = make_table(days=10)
    absolute, pinball = daily_losses(table, ["lightgbm", "good"])
    assert absolute.shape == pinball.shape == (10, 2)
    first = np.abs(table["actual"].iloc[:horizon] - table["lightgbm"].iloc[:horizon]).mean()
    assert absolute["lightgbm"].iloc[0] == pytest.approx(first)


def test_newey_west_matches_the_plain_variance_of_the_mean_without_lags():
    d = np.random.default_rng(0).normal(size=500)
    assert newey_west(d, lags=0) == pytest.approx(np.var(d) / len(d))


def test_diebold_mariano_finds_a_real_difference_and_not_a_tiny_one():
    table = make_table()
    absolute, _ = daily_losses(table, ["lightgbm", "good", "close"])
    statistic, p = diebold_mariano(absolute["good"], absolute["lightgbm"])
    assert statistic < 0 and p < 0.001
    _, p_close = diebold_mariano(absolute["good"], absolute["close"])
    assert p_close > 0.01


def test_holm_adjusts_upwards_and_keeps_the_order():
    adjusted = holm([0.01, 0.04, 0.03])
    assert adjusted.tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert (adjusted >= [0.01, 0.04, 0.03]).all()


def test_the_pairs_are_every_model_against_lightgbm_and_the_best_two():
    table = make_table()
    absolute, pinball = daily_losses(table, ["lightgbm", "good", "close"])
    tests = pair_tests(["lightgbm", "good", "close"], absolute, pinball)
    pairs = set(zip(tests["model"], tests["against"]))
    assert {("good", "lightgbm"), ("close", "lightgbm")} <= pairs and len(pairs) == 3
    assert ("good", "close") in pairs or ("close", "good") in pairs
    assert set(tests["loss"]) == {"absolute error", "pinball"} and (tests["p_holm"] >= tests["p"]).all()


def test_the_bootstrap_interval_covers_the_mape_difference(monkeypatch):
    pytest.importorskip("arch")
    import significance

    monkeypatch.setattr(significance, "reps", 500)
    table = make_table()
    out = mape_difference_intervals(table, ["lightgbm", "good"])
    row = out.iloc[0]
    direct = (np.mean(np.abs(table["good"] - table["actual"]) / table["actual"])
              - np.mean(np.abs(table["lightgbm"] - table["actual"]) / table["actual"])) * 100
    assert row["mape_difference"] == pytest.approx(direct)
    assert row["low_95"] < row["mape_difference"] < row["high_95"] < 0


def test_the_confidence_set_keeps_the_close_models_and_drops_the_worse_one(monkeypatch):
    pytest.importorskip("arch")
    import significance

    monkeypatch.setattr(significance, "reps", 500)
    absolute, _ = daily_losses(make_table(), ["lightgbm", "good", "close"])
    out = confidence_set(absolute).set_index("model")
    assert out.loc["good", "in_set"] and out.loc["close", "in_set"] and not out.loc["lightgbm", "in_set"]
