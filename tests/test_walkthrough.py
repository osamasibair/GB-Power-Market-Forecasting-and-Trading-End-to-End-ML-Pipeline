import numpy as np
import pytest
import torch
from synthetic import make_features

import patchtst
from forecast_windows import day_windows, gap_steps, history_steps, horizon, windows
from own_patchtst import PatchTSTForecaster
from walkthrough import walkthrough

torch.set_num_threads(1)
small = {"epochs": 1, "d_model": 16, "heads": 4, "d_ff": 32, "batch_size": 64}


def test_the_walkthrough_gives_each_days_inputs_and_attention_that_adds_up_to_one():
    df = make_features(days=40)
    starts = day_windows(df.index)
    model = PatchTSTForecaster(**small).fit(df, windows(df.index, stride=8))
    inputs, attention = walkthrough(model, df, starts[-3:])
    patches = (history_steps - model.settings["patch_len"]) // model.settings["stride"] + 2  # with the official padding

    assert len(inputs) == 3 and len(attention) == 3 * horizon
    assert attention.shape[1] == patches
    assert np.allclose(attention.sum(axis=1), 1, atol=1e-5)
    assert (inputs["history_start"] == df.index[starts[-3:] - gap_steps - history_steps]).all()
    week = inputs.filter(regex=r"^d\d{3}$").to_numpy()
    assert np.allclose(week[0], df["demand"].to_numpy()[starts[-3] - gap_steps - history_steps:starts[-3] - gap_steps])
    assert model.net.keep_attention is False


def test_the_saved_mean_and_spread_rescale_the_week_exactly_as_the_model_does():
    df = make_features(days=40)
    model = PatchTSTForecaster(**small).fit(df, windows(df.index, stride=8))
    inputs, _ = walkthrough(model, df, day_windows(df.index)[-2:])
    week = inputs.filter(regex=r"^d\d{3}$").to_numpy()
    assert np.allclose(inputs["mean"], week.mean(axis=1), rtol=1e-5)
    assert np.allclose(inputs["std"], week.std(axis=1), rtol=1e-3)
    assert (inputs["revin_weight"] == 1).all() and (inputs["revin_bias"] == 0).all()


def test_the_walkthrough_needs_the_cross_attention_head():
    df = make_features(days=30)
    model = patchtst.PatchTSTForecaster(**small).fit(df, windows(df.index, stride=8))
    with pytest.raises(SystemExit):
        walkthrough(model, df, day_windows(df.index)[-2:])
