import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from synthetic import make_features

from evaluate import metrics
from forecast_windows import (
    arrays,
    covariate_columns,
    covariate_matrix,
    day_windows,
    gap_steps,
    held_out,
    history_steps,
    horizon,
    longest_history,
    names,
    steps_ahead,
    training_windows,
    windows,
)
from patchtst import (
    PatchTST,
    PatchTSTForecaster,
    chronos_forecast,
    defaults,
    fit_published,
    official,
    pct_start,
)

torch.set_num_threads(1)
small = {"d_model": 16, "heads": 4, "d_ff": 32, "batch_size": 64}


@pytest.fixture
def first_day(monkeypatch):
    """Move the shared first training day into the synthetic data."""
    import forecast_windows

    def move(day):
        monkeypatch.setattr(forecast_windows, "first_training_day", day)
        return day

    return move


def test_windows_need_the_history_and_the_gap_before_them():
    df = make_features(days=20)
    starts = windows(df.index)
    assert starts.min() == history_steps + gap_steps
    assert starts.max() == len(df) - horizon
    longer = make_features(days=40)
    assert windows(longer.index, history=longest_history).min() == longest_history + gap_steps


def test_windows_skip_gaps_in_the_data():
    df = make_features(days=20)
    gappy = df.drop(df.index[400])
    assert len(windows(gappy.index)) < len(windows(df.index))


def test_day_windows_start_at_uk_midnight_and_skip_clock_change_days():
    df = make_features("2024-03-01", days=60)
    starts = day_windows(df.index)
    local = df.index[starts].tz_localize("UTC").tz_convert("Europe/London")
    assert ((local.hour == 0) & (local.minute == 0)).all()
    assert pd.Timestamp("2024-03-31").date() not in set(local.date)
    assert pd.Timestamp("2024-04-10").date() in set(local.date)


def test_history_ends_16_hours_before_the_forecast_day():
    df = make_features(days=20)
    start = day_windows(df.index)[:1]
    history, future, actual = arrays(df, start)
    assert history.shape == (1, history_steps) and future.shape[:2] == (1, horizon)
    assert history[0, -1] == np.float32(df["demand"].iloc[start[0] - gap_steps - 1])
    assert np.allclose(actual[0], df["demand"].iloc[start[0]:start[0] + horizon])


def test_a_window_without_enough_history_is_refused():
    df = make_features(days=40)
    with pytest.raises(ValueError, match="history"):
        arrays(df, windows(df.index)[:1], history=longest_history)


def test_training_windows_are_every_half_hour_inside_the_shared_training_days(first_day):
    df = make_features(days=60)
    first_day("2024-01-25")
    starts = training_windows(df.index, last="2024-02-20")
    assert (df.index[starts - gap_steps] >= pd.Timestamp("2024-01-25")).all()
    assert df.index[starts[0] - gap_steps] == pd.Timestamp("2024-01-25")
    assert (df.index[starts + horizon - 1] < pd.Timestamp("2024-02-20")).all()
    assert np.all(np.diff(starts) == 1)  # a window every half hour, the official stride
    assert starts.min() >= longest_history + gap_steps  # room for the longest history whatever the model's own


def test_the_last_quarter_of_the_training_days_is_held_out_and_no_target_is_in_both(first_day):
    df = make_features(days=80)
    first_day("2024-01-20")
    starts = training_windows(df.index, last="2024-03-10")
    fit_part, valid = held_out(df.index, starts, "2024-03-10")
    boundary = pd.Timestamp("2024-01-20") + (pd.Timestamp("2024-03-10") - pd.Timestamp("2024-01-20")) * 0.75
    boundary = boundary.normalize()
    assert (df.index[fit_part + horizon - 1] < boundary).all()
    assert (df.index[valid - gap_steps] >= boundary).all()
    assert len(valid) / (len(fit_part) + len(valid)) == pytest.approx(0.25, abs=0.03)


def test_the_official_files_are_unchanged_from_the_published_repository():
    folder = Path(__file__).resolve().parents[1] / "src" / "patchtst_official"
    published = {  # sha256 of each file at github.com/yuqinie98/PatchTST commit 204c21e
        "models/PatchTST.py": "49d8bb865e1226d6338842f4b33c4bc6992cefb048dc2a4a5a8c410ca708586b",
        "layers/PatchTST_backbone.py": "df67173153787c2356bdfb6491159cd754332ef7382986efe879e1fbea8ebf26",
        "layers/PatchTST_layers.py": "21c06c70a90c60ee2a269b5c600c702834dea22cdfd72915e6b0f8b4a28db3f6",
        "layers/RevIN.py": "e64c0ccded9228b347134e7368420d3fb10f70c75145b5ff2d8bdd8c3af59df6",
    }
    for name, digest in published.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name


def test_the_model_inside_is_the_official_one_with_its_published_design():
    from patchtst import OfficialPatchTST

    net = PatchTST(len(names))
    assert isinstance(net.official, OfficialPatchTST)
    backbone = net.official.model
    layer = backbone.backbone.encoder.layers[0]
    assert isinstance(layer.norm_attn[1], torch.nn.BatchNorm1d) and layer.pre_norm is False  # BatchNorm after each block
    assert backbone.backbone.encoder.res_attention  # residual attention
    assert backbone.padding_patch == "end" and backbone.revin and not backbone.revin_layer.affine  # RevIN, no affine
    assert backbone.backbone.dropout.p == 0.2
    assert backbone.head.linear.in_features == 42 * 128  # flatten head: 41 patches of 16, stride 8, plus the padded one
    assert backbone.head.linear.out_features == steps_ahead * 3  # three values for each of the 80 half hours
    assert len(backbone.backbone.encoder.layers) == 3


def test_the_defaults_are_the_published_ettm1_settings():
    assert {k: defaults[k] for k in ["patch_len", "stride", "d_model", "heads", "d_ff", "layers", "dropout",
                                     "learning_rate", "batch_size", "epochs", "patience"]} == {
        "patch_len": 16, "stride": 8, "d_model": 128, "heads": 16, "d_ff": 256, "layers": 3, "dropout": 0.2,
        "learning_rate": 1e-4, "batch_size": 128, "epochs": 100, "patience": 20}
    assert pct_start == 0.4 and official["head_dropout"] == 0 and official["affine"] == 0
    assert history_steps == 336  # the official seq_len


def test_it_forecasts_the_80_half_hours_from_the_cutoff_in_mw_and_the_input_path_is_fixed():
    torch.manual_seed(0)
    net = PatchTST(len(names))
    net.scale.copy_(torch.tensor([30000.0, 3000.0]))
    history = torch.randn(4, history_steps) * 3000 + 30000
    future = torch.randn(4, steps_ahead, len(names))
    out = net(history, future)
    assert out.shape == (4, steps_ahead, 3)
    assert 10000 < out.mean().item() < 50000  # back in MW
    assert [m.out_features for m in net.inputs if isinstance(m, torch.nn.Linear)] == [128, 3]
    assert isinstance(net.inputs[1], torch.nn.GELU)
    assert not torch.allclose(out, net(history, future + 1.0))  # the inputs reach the forecast


def test_training_follows_the_official_loop(monkeypatch):
    import patchtst

    df = make_features(days=40)
    starts = windows(df.index, stride=4)
    seen = {}
    real_cycle = torch.optim.lr_scheduler.OneCycleLR

    class Cycle(real_cycle):
        def __init__(self, **kwargs):
            seen.update(kwargs, steps=0)
            super().__init__(**kwargs)
            seen["steps"] = 0  # counted from here: the scheduler steps once itself when it's made

        def step(self, *args):
            seen["steps"] += 1
            super().step(*args)

    monkeypatch.setattr(patchtst.torch.optim.lr_scheduler, "OneCycleLR", Cycle)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: pytest.fail("the official loop doesn't clip"))
    model = PatchTSTForecaster(epochs=2, learning_rate=3e-4, **small).fit(df, starts)
    assert seen["max_lr"] == 3e-4 and seen["pct_start"] == 0.4 and seen["epochs"] == 2
    assert seen["steps_per_epoch"] == len(starts) // 64  # the last incomplete batch is dropped
    assert seen["steps"] == 2 * (len(starts) // 64)  # stepped every batch
    assert isinstance(seen["optimizer"], torch.optim.Adam) and seen["optimizer"].defaults["weight_decay"] == 0
    assert model.best_epochs == 2


def test_early_stopping_stops_after_patience_epochs_without_improvement_and_keeps_the_best(monkeypatch):
    df = make_features(days=40)
    starts = windows(df.index, stride=4)
    losses = iter([5.0, 4.0, 4.5, 4.2, 4.1, 3.9, 9.0])
    monkeypatch.setattr(PatchTSTForecaster, "held_out_loss", lambda self, valid, series: next(losses))
    model = PatchTSTForecaster(epochs=10, patience=3, **small).fit(df, starts, valid=starts[:50])
    assert model.valid_losses == [5.0, 4.0, 4.5, 4.2, 4.1]  # three epochs after the best, then stopped
    assert model.best_epochs == 2


def test_stop_after_keeps_the_schedule_of_the_full_run_and_stops_early(monkeypatch):
    import patchtst

    df = make_features(days=40)
    starts = windows(df.index, stride=4)
    seen = {}
    real_cycle = torch.optim.lr_scheduler.OneCycleLR

    class Cycle(real_cycle):
        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(patchtst.torch.optim.lr_scheduler, "OneCycleLR", Cycle)
    model = PatchTSTForecaster(epochs=5, **small).fit(df, starts, stop_after=2)
    assert seen["epochs"] == 5 and model.best_epochs == 2


def test_fit_published_stops_on_the_held_out_quarter_then_trains_on_every_day_for_that_many_epochs(monkeypatch, first_day):
    import patchtst

    df = make_features(days=70)
    first_day("2024-01-20")
    calls = []
    real_fit = PatchTSTForecaster.fit

    def fit(self, df, starts, valid=None, stop_after=None, verbose=False):
        calls.append({"starts": starts, "valid": valid, "stop_after": stop_after})
        out = real_fit(self, df, starts, valid=valid, stop_after=stop_after)
        if valid is not None:
            self.best_epochs = 1
        return out

    monkeypatch.setattr(patchtst.PatchTSTForecaster, "fit", fit)
    model = fit_published(df, "2024-03-01", epochs=2, patience=1, **small)
    every = training_windows(df.index, "2024-03-01")
    first, second = calls
    assert set(first["starts"]) | set(first["valid"]) <= set(every) and first["stop_after"] is None
    assert np.array_equal(second["starts"], every) and second["valid"] is None and second["stop_after"] == 1
    assert model.best_epochs == 1


def test_the_demand_is_scaled_once_by_the_training_data():
    df = make_features(days=40)
    starts = windows(df.index, stride=4)
    model = PatchTSTForecaster(epochs=1, **small).fit(df, starts)
    demand = df["demand"].to_numpy()[np.unique(starts[:, None] + np.arange(-gap_steps, horizon))]
    assert np.isclose(model.net.scale[0].item(), demand.mean(), rtol=1e-5)
    assert np.isclose(model.net.scale[1].item(), demand.std(), rtol=1e-4)


def test_training_reads_the_same_windows_from_the_series_as_tensors_gives():
    df = make_features(days=40)
    starts = windows(df.index, stride=7)
    model = PatchTSTForecaster(epochs=1, **small).fit(df, starts)
    picked = starts[[0, 5, len(starts) - 1]]
    expected = model.tensors(df, picked)
    got = model.window(torch.from_numpy(picked), model.series(df))
    for a, b in zip(expected, got):
        assert torch.allclose(a, b)


def test_an_input_that_never_changes_in_training_is_left_unscaled():
    df = make_features(days=40)
    model = PatchTSTForecaster(epochs=1, **small).fit(df, windows(df.index, stride=4))
    christmas = list(names).index("is_christmas")
    assert model.input_std[christmas] == 1.0 and np.isfinite(model.input_std).all()


def test_forecasts_are_the_forecast_day_and_never_cross():
    df = make_features(days=40)
    model = PatchTSTForecaster(epochs=1, **small).fit(df, windows(df.index, stride=4))
    predicted = model.predict(df, day_windows(df.index)[-3:])
    assert predicted.shape == (3, horizon, 3)
    assert (predicted[..., 0] <= predicted[..., 1]).all() and (predicted[..., 1] <= predicted[..., 2]).all()


def test_learns_the_daily_shape_after_a_short_training_run():
    df = make_features(days=150)
    train, test = windows(df.index, last="2024-05-01", stride=2), day_windows(df.index, first="2024-05-01")
    model = PatchTSTForecaster(epochs=8, learning_rate=1e-3, **{**small, "d_model": 32, "d_ff": 64}).fit(df, train)
    predicted = model.predict(df, test)
    actual = df["demand"].to_numpy()[test[:, None] + np.arange(horizon)]
    flat = np.full_like(actual, df["demand"].iloc[:train.max()].mean())
    assert metrics(actual.ravel(), predicted[..., 1].ravel())["mape"] < metrics(actual.ravel(), flat.ravel())["mape"] / 2


def test_same_seed_gives_the_same_forecast_and_another_seed_a_different_one():
    df = make_features(days=30)
    train, test = windows(df.index, stride=4), day_windows(df.index)[-2:]
    first = PatchTSTForecaster(epochs=2, **small).fit(df, train).predict(df, test)
    second = PatchTSTForecaster(epochs=2, **small).fit(df, train).predict(df, test)
    other = PatchTSTForecaster(epochs=2, seed=1, **small).fit(df, train).predict(df, test)
    assert np.allclose(first, second) and not np.allclose(first, other)


def test_saved_model_gives_the_same_forecast_after_loading(tmp_path):
    df = make_features(days=30)
    test = day_windows(df.index)[-2:]
    model = PatchTSTForecaster(epochs=1, **small).fit(df, windows(df.index, stride=4))
    model.save(tmp_path / "patchtst.pt", split_date="2025-09-01")
    loaded, saved = PatchTSTForecaster.load(tmp_path / "patchtst.pt")
    assert saved["split_date"] == "2025-09-01"
    assert np.allclose(model.predict(df, test), loaded.predict(df, test))


def test_a_model_saved_by_the_earlier_patchtst_is_refused(tmp_path):
    torch.save({"settings": {"pooling": "attention"}, "state": {}}, tmp_path / "old.pt")
    with pytest.raises(SystemExit, match="earlier PatchTST"):
        PatchTSTForecaster.load(tmp_path / "old.pt")


def test_unknown_settings_are_rejected():
    with pytest.raises(ValueError):
        PatchTSTForecaster(pooling="attention")


def test_fewer_windows_than_one_batch_are_refused():
    df = make_features(days=20)
    with pytest.raises(ValueError, match="batch"):
        PatchTSTForecaster(batch_size=128).fit(df, windows(df.index)[:10])


def test_training_runs_where_patchtst_device_says_and_the_model_comes_back_to_the_cpu(monkeypatch):
    monkeypatch.setenv("PATCHTST_DEVICE", "cpu")
    df = make_features(days=40)
    model = PatchTSTForecaster(epochs=1, **small).fit(df, windows(df.index, stride=4))
    assert all(p.device.type == "cpu" for p in model.net.parameters()) and model.net.scale.device.type == "cpu"


def test_covariate_columns_without_weather_keep_only_the_calendar():
    def kept(columns):
        return [names[i] for i in columns]

    assert kept(covariate_columns(True)) == names and len(names) == 5 + 6
    assert kept(covariate_columns(False)) == ["is_holiday", "is_christmas"] + names[-6:]


def test_covariates_include_sin_and_cos_of_the_calendar():
    df = make_features(days=10)
    assert covariate_matrix(df).shape == (len(df), 5 + 2 * 3)


def test_chronos_bolt_reads_its_own_default_context_before_the_cutoff_and_keeps_the_forecast_day():
    class FakePipeline:
        model = type("M", (), {"config": type("C", (), {"chronos_config": {"context_length": 500}})()})()

        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            self.lengths = [len(x) for x in inputs]
            self.last_values = [float(x[-1]) for x in inputs]
            values = torch.arange(prediction_length, dtype=torch.float32)
            return values[None, :, None].repeat(len(inputs), 1, len(quantile_levels)), None

    df = make_features(days=40)
    starts = day_windows(df.index)[-3:]
    pipeline = FakePipeline()
    out = chronos_forecast(df, starts, pipeline)
    assert out.shape == (3, horizon, 3) and out[0, 0, 0] == gap_steps
    assert pipeline.lengths == [500] * 3
    assert pipeline.last_values[-1] == pytest.approx(df["demand"].iloc[starts[-1] - gap_steps - 1])


def test_the_day_ahead_weather_changes_only_the_weather_inputs_of_the_forecast():
    df = make_features(days=40)
    model = PatchTSTForecaster(epochs=1, **small).fit(df, windows(df.index, stride=4))
    days = day_windows(df.index)[-2:]
    _, plain, _ = model.tensors(df, days)
    hot = {"temperature_2m": np.full((2, steps_ahead), 30.0), "hdd": np.zeros((2, steps_ahead))}
    _, warmer, _ = model.tensors(df, days, hot)
    changed = ~np.isclose(plain.numpy(), warmer.numpy()).all(axis=(0, 1))
    assert [names[i] for i in np.flatnonzero(changed)] == ["temperature_2m", "hdd"]
    assert not np.allclose(model.predict(df, days), model.predict(df, days, hot))
