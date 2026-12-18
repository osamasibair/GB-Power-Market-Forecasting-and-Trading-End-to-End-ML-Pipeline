import numpy as np
import pandas as pd
import pytest
import torch
from synthetic import make_features

import patchtst
from forecast_windows import (
    day_windows,
    history_steps,
    horizon,
    names,
    steps_ahead,
    windows,
)
from own_patchtst import (
    CrossAttentionHead,
    PatchTST,
    PatchTSTForecaster,
    defaults,
    fit_own,
    own_runs,
)

torch.set_num_threads(1)
small = {"d_model": 16, "heads": 4, "d_ff": 32, "batch_size": 64}


def test_its_defaults_are_the_official_patchtsts_published_settings():
    assert defaults == patchtst.defaults


def test_it_is_the_official_model_with_only_the_head_replaced():
    torch.manual_seed(0)
    own, official = PatchTST(len(names)), patchtst.PatchTST(len(names))
    own_keys, official_keys = set(own.state_dict()), set(official.state_dict())
    head = "official.model.head."
    assert {k for k in official_keys - own_keys} == {head + "linear.weight", head + "linear.bias"}
    assert all(k.startswith(head) for k in own_keys - official_keys)
    assert isinstance(own.official.model.head, CrossAttentionHead)
    assert type(own.official) is type(official.official)  # the official PatchTST model class, its encoder unchanged
    for name, module in official.official.model.named_children():
        if name != "head":
            assert type(getattr(own.official.model, name)) is type(module)
    assert type(own.inputs) is type(official.inputs)  # the same fixed input path for the weather and calendar


def test_it_forecasts_the_80_half_hours_from_the_cutoff_in_mw_and_each_attends_over_the_official_patches():
    torch.manual_seed(0)
    net = PatchTST(len(names)).eval()
    net.keep_attention = True
    out = net(torch.randn(2, history_steps) * 3000 + 30000, torch.randn(2, steps_ahead, len(names)))
    patches = (history_steps - 16) // 8 + 1 + 1  # the official count, one more for its padding at the end
    assert out.shape == (2, steps_ahead, 3)
    assert net.attention.shape == (2, steps_ahead, patches)
    assert torch.allclose(net.attention.sum(dim=-1), torch.ones(2, steps_ahead))
    assert net.head.future is None  # the inputs are only held for the length of a call


def test_the_head_refuses_to_run_without_the_forecast_half_hours_inputs():
    net = PatchTST(len(names)).eval()
    with pytest.raises(RuntimeError):
        net.head(torch.randn(1, 1, 128, 42))


def test_each_half_hours_forecast_depends_on_its_own_inputs():
    torch.manual_seed(0)
    net = PatchTST(len(names)).eval()
    history = torch.randn(1, history_steps) * 3000 + 30000
    future = torch.randn(1, steps_ahead, len(names))
    changed = future.clone()
    changed[0, 50] += 3.0
    with torch.no_grad():
        moved = (net(history, changed) - net(history, future)).abs().sum(dim=-1)[0]
    assert moved[50] > 0 and torch.all(moved[:50] == 0) and torch.all(moved[51:] == 0)


def test_it_trains_with_the_official_loop_and_early_stopping(monkeypatch):
    seen = []

    def record(df, last, verbose=False, forecaster=None, **settings):
        seen.append((last, forecaster, settings))
        return "model"

    monkeypatch.setattr("own_patchtst.fit_published", record)
    assert fit_own("df", "2024-09-01", d_model=64) == "model"
    assert seen == [("2024-09-01", PatchTSTForecaster, {"d_model": 64})]
    assert issubclass(PatchTSTForecaster, patchtst.PatchTSTForecaster) and PatchTSTForecaster.network is PatchTST


def test_same_seed_gives_the_same_forecast_and_saving_keeps_it(tmp_path):
    df = make_features(days=30)
    starts, test = windows(df.index, stride=8), day_windows(df.index)[-2:]
    first = PatchTSTForecaster(epochs=1, **small).fit(df, starts)
    second = PatchTSTForecaster(epochs=1, **small).fit(df, starts)
    assert np.allclose(first.predict(df, test), second.predict(df, test))
    first.save(tmp_path / "own.pt", split_date="2024-01-30")
    loaded, saved = PatchTSTForecaster.load(tmp_path / "own.pt")
    assert saved["split_date"] == "2024-01-30" and np.allclose(first.predict(df, test), loaded.predict(df, test))
    assert isinstance(loaded.net.head, CrossAttentionHead)


def test_a_saved_official_patchtst_is_not_loaded_as_this_one_or_the_other_way_round(tmp_path):
    df = make_features(days=30)
    starts = windows(df.index, stride=8)
    patchtst.PatchTSTForecaster(epochs=1, **small).fit(df, starts).save(tmp_path / "official.pt")
    PatchTSTForecaster(epochs=1, **small).fit(df, starts).save(tmp_path / "own.pt")
    with pytest.raises(SystemExit):
        PatchTSTForecaster.load(tmp_path / "official.pt")
    with pytest.raises(SystemExit):
        patchtst.PatchTSTForecaster.load(tmp_path / "own.pt")


def test_a_seed_gives_the_same_model_after_another_seed_has_run():
    df = make_features(days=30)
    starts, test = windows(df.index, stride=8), day_windows(df.index)[-2:]
    alone = PatchTSTForecaster(epochs=1, seed=1, **small).fit(df, starts).predict(df, test)
    PatchTSTForecaster(epochs=1, seed=42, **small).fit(df, starts)
    assert np.array_equal(alone, PatchTSTForecaster(epochs=1, seed=1, **small).fit(df, starts).predict(df, test))


def test_runs_give_every_seed_with_each_weather_and_the_day_ahead_weather_changes_the_forecasts(tmp_path):
    from day_ahead import columns

    df = make_features(start="2023-01-08", days=50)
    calib_days = day_windows(df.index, "2023-02-14", "2023-02-20")
    test_days = day_windows(df.index, "2023-02-20")
    weather = pd.DataFrame(index=df.index)
    for column in columns():
        name, lead = column.rsplit("_previous_day", 1)
        weather[column] = df[name].to_numpy() + 5.0 * int(lead)
    runs = own_runs(df, calib_days, test_days, "2023-02-14", "2023-02-20", weather,
                    settings={"epochs": 1, "patience": 1, **small}, save_to=tmp_path, verbose=False)
    assert set(runs) == {"archive", "day_ahead"}
    calib, test = runs["archive"]
    assert calib.shape == (3, len(calib_days), horizon, 3) and test.shape == (3, len(test_days), horizon, 3)
    assert not np.allclose(runs["day_ahead"][1], test)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"own_patchtst_seed{s}.pt" for s in sorted((42, 1, 2))]
