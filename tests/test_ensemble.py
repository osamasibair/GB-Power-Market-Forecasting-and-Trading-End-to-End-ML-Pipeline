import numpy as np
import pandas as pd
import pytest

from ensemble import all_weights, available, blend, mapes, search


def make_frame(rows=480, seed=0, noises=None):
    noises = noises or {"lightgbm": 400, "patchtst": 400}
    rng = np.random.default_rng(seed)
    actual = 30000 + 4000 * np.sin(np.arange(rows) / 7.6)
    frame = {"actual": actual}
    for model, noise in noises.items():
        middle = actual + rng.normal(0, noise, rows)
        frame.update({model: middle, f"{model}_low": middle - 600, f"{model}_high": middle + 600})
    return pd.DataFrame(frame, index=pd.date_range("2025-09-01", periods=rows, freq="30min"))


def test_every_blend_has_weights_in_steps_of_5_percent_that_add_up_to_one():
    weights = all_weights(3)
    assert len(weights) == 231  # 20 parts shared between 3 models
    assert np.allclose(weights.sum(axis=1), 1)
    assert np.allclose(weights * 20, np.round(weights * 20))
    assert len({tuple(w) for w in weights}) == len(weights)
    assert any((w == [1, 0, 0]).all() for w in weights) and any((w == [0, 0, 1]).all() for w in weights)


def test_only_models_with_forecasts_and_ranges_in_both_tables_are_blended():
    calib, test = make_frame(), make_frame(seed=1)
    test = test.drop(columns="patchtst_high")
    assert available(calib, test) == ["lightgbm"]


def test_the_blend_mapes_match_a_direct_calculation():
    frame = make_frame()
    weights = all_weights(2)
    direct = [np.mean(np.abs(w[0] * frame["lightgbm"] + w[1] * frame["patchtst"] - frame["actual"]) / frame["actual"]) * 100
              for w in weights]
    assert mapes(weights, frame, ["lightgbm", "patchtst"], chunk=7) == pytest.approx(direct, rel=1e-4)


def test_independent_errors_make_a_blend_beat_each_model_alone():
    calib = make_frame(seed=1)
    table = search(calib, make_frame(seed=2), ["lightgbm", "patchtst"])
    best = table.iloc[0]
    alone = table[(table["lightgbm"] == 1) | (table["patchtst"] == 1)]["calibration_mape"]
    assert best["calibration_mape"] < alone.min() and 0 < best["lightgbm"] < 1


def test_the_blend_is_chosen_on_the_calibration_year_only():
    calib = make_frame(seed=1, noises={"lightgbm": 100, "patchtst": 900})
    test = make_frame(seed=2, noises={"lightgbm": 900, "patchtst": 100})
    table = search(calib, test, ["lightgbm", "patchtst"])
    assert table.iloc[0]["lightgbm"] > 0.7
    assert table.loc[table["test_mape"].idxmin(), "patchtst"] > 0.7


def test_the_blends_range_is_the_same_weighted_average_of_the_models_ranges():
    frame = make_frame()
    out = blend(frame, ["lightgbm", "patchtst"], [0.25, 0.75])
    assert out.shape == (len(frame), 3)
    assert np.allclose(out[:, 1], 0.25 * frame["lightgbm"] + 0.75 * frame["patchtst"], rtol=1e-6)
    assert np.allclose(out[:, 0], 0.25 * frame["lightgbm_low"] + 0.75 * frame["patchtst_low"], rtol=1e-6)
