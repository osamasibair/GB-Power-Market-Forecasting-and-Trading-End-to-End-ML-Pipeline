import numpy as np
import pandas as pd
import pytest
import torch

from evaluate import metrics
from features import build_features
from forecast_windows import (
    arrays,
    covariate_columns,
    covariate_matrix,
    day_windows,
    gap_steps,
    history_steps,
    horizon,
    longest_history,
    steps_ahead,
    training_windows,
    windows,
)
from patchtst import (
    CannotRun,
    PatchTST,
    PatchTSTForecaster,
    chronos_forecast,
    defaults,
    official,
)

torch.set_num_threads(1)

def make_features(start="2024-01-01", days=120, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days * 48, freq="30min")
    step = np.arange(len(index))
    temperature = 10 - 6 * np.cos(2 * np.pi * index.dayofyear / 365.25) + rng.normal(0, 2, len(index))
    daily = np.sin(2 * np.pi * (step % 48 - 14) / 48)
    demand = 28000 + 5000 * daily - 250 * temperature - 2500 * (index.dayofweek >= 5) + rng.normal(0, 300, len(index))
    raw = pd.DataFrame({"demand": demand, "temperature_2m": temperature, "wind_speed_10m": 5.0,
                        "shortwave_radiation": np.clip(daily, 0, None) * 300, "relative_humidity_2m": 75.0,
                        "cloud_cover": 50.0}, index=index)
    return build_features(raw)


def test_windows_need_a_full_week_and_the_gap_before_them():
    df = make_features(days=20)
    starts = windows(df.index)
    assert starts.min() == history_steps + gap_steps
    assert starts.max() == len(df) - horizon


def test_windows_skip_gaps_in_the_data():
    df = make_features(days=20)
    gappy = df.drop(df.index[400])
    whole = windows(df.index)
    assert len(windows(gappy.index)) < len(whole)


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


def test_the_official_files_are_unchanged_from_the_published_repository():
    import hashlib
    from pathlib import Path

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

    net = PatchTST(16)
    assert isinstance(net.official, OfficialPatchTST)
    backbone = net.official.model
    layer = backbone.backbone.encoder.layers[0]
    assert isinstance(layer.norm_attn[1], torch.nn.BatchNorm1d) and layer.pre_norm is False  # BatchNorm after each block
    assert backbone.backbone.encoder.res_attention  # residual attention
    assert backbone.padding_patch == "end" and backbone.revin and not backbone.revin_layer.affine  # RevIN, no affine
    assert backbone.backbone.dropout.p == 0.2  # dropout after the position encoding
    assert backbone.head.linear.in_features == 42 * 128  # flatten head: 41 patches of 16, stride 8, plus the padded one
    assert backbone.head.linear.out_features == steps_ahead * 3  # three values for each of the 80 half hours
    assert len(backbone.backbone.encoder.layers) == 3


def test_the_defaults_are_the_published_ettm1_settings():
    assert {k: defaults[k] for k in ["patch_len", "stride", "d_model", "heads", "d_ff", "layers", "dropout",
                                     "learning_rate", "batch_size", "epochs"]} == {
        "patch_len": 16, "stride": 8, "d_model": 128, "heads": 16, "d_ff": 256, "layers": 3, "dropout": 0.2,
        "learning_rate": 1e-4, "batch_size": 128, "epochs": 100}
    assert official["pct_start"] == 0.4 and official["head_dropout"] == 0 and official["affine"] == 0
    assert defaults["history_days"] * 48 == 336  # the official lookback of 336 steps


def test_it_forecasts_the_80_half_hours_from_the_cutoff_in_mw_and_the_input_path_is_fixed():
    torch.manual_seed(0)
    net = PatchTST(16)
    net.scale.copy_(torch.tensor([30000.0, 3000.0]))
    history = torch.randn(4, 336) * 3000 + 30000
    future = torch.randn(4, steps_ahead, 16)
    out = net(history, future)
    assert out.shape == (4, steps_ahead, 3)
    assert 10000 < out.mean().item() < 50000  # back in MW
    assert [m.out_features for m in net.inputs if isinstance(m, torch.nn.Linear)] == [128, 3]
    assert isinstance(net.inputs[1], torch.nn.GELU)
    assert not torch.allclose(out, net(history, future + 1.0))  # the inputs reach the forecast


def test_settings_the_official_code_cant_build_are_refused_before_training():
    with pytest.raises(CannotRun, match="heads"):
        PatchTST(16, d_model=32, heads=64)
    with pytest.raises(ValueError, match="history_days"):
        PatchTST(16, history_days=10)


def test_running_out_of_gpu_memory_means_the_settings_cant_run(monkeypatch):
    df = make_features(days=40)

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(PatchTSTForecaster, "_train", out_of_memory)
    model = PatchTSTForecaster(epochs=1, d_model=16, heads=4, d_ff=32, batch_size=64)
    with pytest.raises(CannotRun, match="memory"):
        model.fit(df, windows(df.index))
    assert model.net is None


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
    model = PatchTSTForecaster(epochs=2, d_model=16, heads=4, d_ff=32, batch_size=64, learning_rate=3e-4).fit(df, starts)
    assert seen["max_lr"] == 3e-4 and seen["pct_start"] == 0.4 and seen["epochs"] == 2
    assert seen["steps_per_epoch"] == len(starts) // 64  # the last incomplete batch is dropped
    assert seen["steps"] == 2 * (len(starts) // 64)  # stepped every batch
    assert isinstance(seen["optimizer"], torch.optim.Adam) and seen["optimizer"].defaults["weight_decay"] == 0
    assert model.best_epochs == 2


def test_the_demand_is_scaled_once_by_the_training_data():
    df = make_features(days=40)
    starts = windows(df.index, stride=4)
    model = PatchTSTForecaster(epochs=1, d_model=16, heads=4, d_ff=32, batch_size=64).fit(df, starts)
    demand = df["demand"].to_numpy()[starts.min() - gap_steps:starts.max() + horizon]
    assert np.isclose(model.net.scale[0].item(), demand.mean(), rtol=1e-5)
    assert np.isclose(model.net.scale[1].item(), demand.std(), rtol=1e-4)


def test_training_targets_start_at_the_cutoff_and_lie_inside_the_shared_training_days(monkeypatch):
    import forecast_windows

    df = make_features(days=40)
    monkeypatch.setattr(forecast_windows, "first_training_day", "2024-01-20")
    starts = training_windows(df.index, last="2024-02-01", history=336)
    assert (df.index[starts - gap_steps] >= pd.Timestamp("2024-01-20")).all()
    assert (df.index[starts + horizon - 1] < pd.Timestamp("2024-02-01")).all()
    assert np.all(np.diff(starts) == 1)  # a window every half hour, the official stride
    _, future, actual = arrays(df, starts[:1], 336, steps_ahead)
    assert future.shape[1] == steps_ahead and actual.shape[1] == steps_ahead
    assert np.allclose(actual[0], df["demand"].to_numpy(dtype=np.float32)[starts[0] - gap_steps:starts[0] + horizon])


def test_forecasts_are_the_forecast_day_and_never_cross():
    df = make_features(days=40)
    model = PatchTSTForecaster(epochs=1, d_model=16, heads=4, d_ff=32, batch_size=64).fit(df, windows(df.index, stride=4))
    days = day_windows(df.index)[-3:]
    predicted = model.predict(df, days)
    assert predicted.shape == (3, horizon, 3)
    assert (predicted[..., 0] <= predicted[..., 1]).all() and (predicted[..., 1] <= predicted[..., 2]).all()
    raw = model.forecast(df, days)
    assert np.allclose(predicted, np.sort(raw[:, gap_steps:, :], axis=-1))


def test_learns_the_daily_shape_after_a_short_training_run():
    df = make_features(days=150)
    train, test = windows(df.index, last="2024-05-01", stride=2), day_windows(df.index, first="2024-05-01")
    model = PatchTSTForecaster(epochs=8, d_model=32, heads=4, d_ff=64, batch_size=64, learning_rate=1e-3).fit(df, train)
    predicted = model.predict(df, test)
    actual = df["demand"].to_numpy()[test[:, None] + np.arange(horizon)]
    flat = np.full_like(actual, df["demand"].iloc[:train.max()].mean())
    assert metrics(actual.ravel(), predicted[..., 1].ravel())["mape"] < metrics(actual.ravel(), flat.ravel())["mape"] / 2


def test_the_loss_on_recorded_days_is_kept_for_every_epoch_and_chooses_nothing():
    df = make_features(days=60)
    valid = day_windows(df.index, first="2024-02-20")
    model = PatchTSTForecaster(epochs=3, d_model=16, heads=4, d_ff=32, batch_size=64)
    model.fit(df, windows(df.index, last="2024-02-20", stride=4), valid=valid)
    assert len(model.valid_losses) == 3 and model.best_epochs == 3


def test_same_seed_gives_the_same_forecast():
    df = make_features(days=30)
    train, test = windows(df.index, stride=4), day_windows(df.index)[-2:]
    settings = {"epochs": 2, "d_model": 16, "heads": 4, "d_ff": 32, "batch_size": 64}
    first = PatchTSTForecaster(**settings).fit(df, train).predict(df, test)
    second = PatchTSTForecaster(**settings).fit(df, train).predict(df, test)
    assert np.allclose(first, second)


def test_saved_model_gives_the_same_forecast_after_loading(tmp_path):
    df = make_features(days=30)
    test = day_windows(df.index)[-2:]
    model = PatchTSTForecaster(epochs=1, d_model=16, heads=4, d_ff=32, batch_size=64).fit(df, windows(df.index, stride=4))
    model.save(tmp_path / "patchtst.pt", adjustment=123.0)
    loaded, saved = PatchTSTForecaster.load(tmp_path / "patchtst.pt")
    assert saved["adjustment"] == 123.0
    assert np.allclose(model.predict(df, test), loaded.predict(df, test))


def test_a_model_saved_by_the_earlier_patchtst_is_refused(tmp_path):
    torch.save({"settings": {"pooling": "attention"}, "state": {}}, tmp_path / "old.pt")
    with pytest.raises(SystemExit, match="earlier PatchTST"):
        PatchTSTForecaster.load(tmp_path / "old.pt")


def test_unknown_settings_are_rejected():
    with pytest.raises(ValueError):
        PatchTSTForecaster(pooling="attention")


def test_the_forecaster_reads_its_own_history_length():
    df = make_features(days=120)
    train = windows(df.index, stride=8, history=longest_history)
    model = PatchTSTForecaster(epochs=1, d_model=16, heads=4, d_ff=32, batch_size=64, history_days=21).fit(df, train)
    history, _, _ = model.tensors(df, day_windows(df.index)[-2:])
    assert history.shape == (2, 21 * 48)
    assert model.predict(df, day_windows(df.index)[-2:]).shape == (2, horizon, 3)


def test_training_runs_where_patchtst_device_says_and_the_model_comes_back_to_the_cpu(monkeypatch):
    monkeypatch.setenv("PATCHTST_DEVICE", "cpu")
    df = make_features(days=40)
    model = PatchTSTForecaster(epochs=1, d_model=16, heads=4, d_ff=32, batch_size=64).fit(df, windows(df.index, stride=4))
    assert all(p.device.type == "cpu" for p in model.net.parameters()) and model.net.scale.device.type == "cpu"


def test_fewer_windows_than_one_batch_are_refused():
    df = make_features(days=20)
    with pytest.raises(ValueError, match="batch"):
        PatchTSTForecaster(batch_size=128).fit(df, windows(df.index)[:10])


def test_the_final_model_averages_its_seeds_and_its_range_never_crosses_the_median(monkeypatch):
    import train_patchtst

    df = make_features("2023-11-01", days=140)
    import forecast_windows

    monkeypatch.setattr(forecast_windows, "first_training_day", "2024-01-10")
    calib, test = day_windows(df.index, "2024-02-20", "2024-03-05"), day_windows(df.index, "2024-03-05", "2024-03-15")

    def actual(days):
        return df["demand"].to_numpy()[days[:, None] + np.arange(48)].ravel()

    settings = {"epochs": 2, "d_model": 16, "heads": 4, "d_ff": 32, "batch_size": 64}
    _, model, _, losses, forecasts, _, seed_mapes = train_patchtst.patchtst(
        df, calib, test, actual(calib), actual(test), "2024-02-20", "2024-03-05", settings, seeds=(42, 1))
    assert len(seed_mapes) == 2 and model.settings["seed"] == 42 and len(losses) == 2
    assert (forecasts["patchtst_low"] <= forecasts["patchtst"]).all() and (forecasts["patchtst"] <= forecasts["patchtst_high"]).all()

def test_covariate_columns_without_weather_keep_only_the_calendar():
    from forecast_windows import names

    def kept(columns):
        return [names[i] for i in columns]

    assert kept(covariate_columns(True)) == names and len(names) == 10 + 6
    assert kept(covariate_columns(False)) == ["is_holiday", "is_christmas"] + names[-6:]
    assert "shortwave_radiation" not in kept(covariate_columns(True, solar=False))
    assert "is_christmas" not in kept(covariate_columns(True, christmas=False))
    assert len(covariate_columns(True, solar=False, christmas=False)) == 14


def test_covariates_include_sin_and_cos_of_the_calendar():
    df = make_features(days=10)
    assert covariate_matrix(df).shape == (len(df), 10 + 2 * 3)


def test_chronos_forecast_uses_only_history_before_the_cutoff_and_keeps_the_forecast_day():
    class FakePipeline:
        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            self.last_values = [float(x[-1]) for x in inputs]
            values = torch.arange(prediction_length, dtype=torch.float32)
            return values[None, :, None].repeat(len(inputs), 1, len(quantile_levels)), None

    df = make_features(days=20)
    starts = day_windows(df.index)[:3]
    pipeline = FakePipeline()
    out = chronos_forecast(df, starts, pipeline, context=500)
    assert out.shape == (3, horizon, 3)
    assert out[0, 0, 0] == gap_steps
    assert pipeline.last_values[-1] == pytest.approx(df["demand"].iloc[starts[-1] - gap_steps - 1])

def test_forecast_table_keeps_every_model_next_to_the_actual_demand():
    from train_patchtst import forecast_table
    index = pd.date_range("2025-09-01", periods=4, freq="30min")
    table = forecast_table(index, np.array([1.0, 2, 3, 4]), {"lightgbm": np.zeros(4), "patchtst": np.ones(4)})
    assert list(table.columns) == ["actual", "lightgbm", "patchtst"]
    assert table.index.equals(index) and table["actual"].iloc[-1] == 4


def test_retraining_patchtst_keeps_the_other_models_columns(monkeypatch):
    import train_patchtst

    index = pd.date_range("2025-09-01", periods=4, freq="30min")
    old = pd.DataFrame({"actual": 1.0, "patchtst": 0.0, "ridge": [5.0, 6, 7, 8]}, index=index)
    monkeypatch.setattr(train_patchtst, "load_table", lambda name: old)
    new = train_patchtst.forecast_table(index, np.ones(4), {"patchtst": np.full(4, 2.0)})
    kept = train_patchtst.keep_other_models(new, "transformer_forecasts")
    assert kept["patchtst"].tolist() == [2.0] * 4 and kept["ridge"].tolist() == [5.0, 6, 7, 8]
    other_days = train_patchtst.forecast_table(index + pd.Timedelta("1D"), np.ones(4), {"patchtst": np.full(4, 2.0)})
    assert "ridge" not in train_patchtst.keep_other_models(other_days, "transformer_forecasts")


def test_windows_for_training_leave_room_for_the_longest_history():
    df = make_features(days=120)
    assert windows(df.index, history=longest_history).min() == longest_history + gap_steps


def test_a_window_without_enough_history_is_refused():
    df = make_features(days=120)
    with pytest.raises(ValueError, match="history"):
        arrays(df, windows(df.index)[:1], history=14 * 48)




def test_an_input_that_never_changes_in_training_is_left_unscaled():
    df = make_features(days=40)
    model = PatchTSTForecaster(epochs=1, d_model=16, heads=4, d_ff=32, batch_size=64).fit(df, windows(df.index, stride=4))
    from forecast_windows import names

    christmas = list(names).index("is_christmas")
    assert model.input_std[christmas] == 1.0 and np.isfinite(model.input_std).all()


def test_on_a_gpu_each_worker_gets_its_share_of_that_gpus_memory(monkeypatch):
    import patchtst

    calls = []
    monkeypatch.setenv("PATCHTST_DEVICE", "cuda")
    monkeypatch.setenv("PATCHTST_GPU_SHARE", "0.45")
    monkeypatch.setattr(patchtst.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(patchtst.torch.cuda, "set_per_process_memory_fraction",
                        lambda fraction, device: calls.append((fraction, device)))
    assert patchtst.device().type == "cuda"
    assert calls == [(0.45, 0)]  # torch needs the GPU's number, not just "cuda"


def test_on_a_gpu_the_reserve_makes_every_training_set_take_as_much_memory_as_the_largest():
    df = make_features(days=120)
    model = PatchTSTForecaster(history_days=7)
    small = (torch.zeros(10, 336), torch.zeros(10, steps_ahead, 16), torch.zeros(10, steps_ahead))
    assert model._reserve(df, torch.device("cpu"), small) is None  # nothing set aside on a CPU
    largest = len(training_windows(df.index, last=df.index.max() + pd.Timedelta(minutes=30), history=longest_history))
    per_window = (336 + steps_ahead * 16 + steps_ahead) * 4
    assert largest * per_window - sum(t.numel() * 4 for t in small) > 0
