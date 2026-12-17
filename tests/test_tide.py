import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synthetic import make_features

from forecast_windows import (
    day_windows,
    gap_steps,
    horizon,
    steps_ahead,
    training_windows,
    windows,
)

if "torch" in sys.modules:  # loading TensorFlow next to PyTorch crashes the process, so TiDE's tests run on their own
    pytest.skip("run alone: python -m pytest tests/test_tide.py", allow_module_level=True)
tf = pytest.importorskip("tensorflow")
tide = pytest.importorskip("tide")
small = {"hidden_size": 32, "decoder_output_dim": 4, "final_decoder_hidden": 16}


def test_the_official_files_are_unchanged_from_the_published_repository():
    folder = Path(__file__).resolve().parents[1] / "src" / "tide_official"
    published = {  # sha256 of each file at github.com/google-research/google-research commit 215d34f, folder tide
        "models.py": "ad8fd8d498809deeed9c847a169cada42134cbd0351b03e750706132a5d151c7",
        "time_features.py": "4fd7e6437244b4406c6b954b9de9bb9596f406a4d76b14e0d0c49023de5ba2c9",
    }
    for name, digest in published.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name


def test_the_defaults_are_the_published_ettm1_settings():
    assert tide.defaults == {
        "hidden_size": 1024, "num_layers": 1, "decoder_output_dim": 8, "final_decoder_hidden": 128,
        "dropout_rate": 0.5, "layer_norm": True, "transform": False, "learning_rate": 0.00008393444360049835,
        "batch_size": 512, "train_epochs": 100, "patience": 40, "min_num_epochs": 0, "holiday": False, "seed": 42}
    assert tide.history == 720 and tide.time_encoder_dims == [64, 4] and tide.clip_value == 1e3


def test_the_holiday_features_stay_off():
    with pytest.raises(ValueError, match="holiday"):
        tide.TiDEForecaster(holiday=True)


def test_the_model_is_the_official_one_with_three_values_per_step():
    models, _ = tide.official()
    net = tide.quantile_model({**tide.defaults, **small})
    assert isinstance(net, models.TideModel)
    df = make_features(days=40)
    model = tide.TiDEForecaster(**small)
    model.mean, model.std = 30000.0, 3000.0
    series = model.prepare(df)
    past, future, target, tsidx = model.window(windows(df.index, history=720)[0], series)
    out = net((past, future, tsidx))
    assert out.shape == (1, steps_ahead, 3) and target.shape == (1, steps_ahead)
    assert net.final_decoder.lin_b.units == 3 and net.linear.units == steps_ahead * 3


def test_the_inputs_are_its_date_features_then_the_shared_covariates_and_the_history_ends_at_the_cutoff():
    from forecast_windows import covariate_matrix

    df = make_features(days=40)
    model = tide.TiDEForecaster(**small)
    model.mean, model.std = 0.0, 1.0
    demand, features, categories = model.prepare(df)
    assert features.shape == (7 + covariate_matrix(df).shape[1], len(df)) and (categories == 0).all()
    assert np.allclose(features[7:], covariate_matrix(df).T)
    start = windows(df.index, history=720)[0]
    past, future, target, _ = model.window(start, (demand, features, categories))
    assert past[0].shape == (1, 720) and past[0].numpy()[0, -1] == pytest.approx(demand[start - gap_steps - 1])
    assert future[0].shape == (features.shape[0], steps_ahead)
    assert np.allclose(target.numpy()[0], demand[start - gap_steps:start + horizon])


def test_training_follows_the_official_loop(monkeypatch):
    df = make_features(days=40)
    starts = windows(df.index, history=720, stride=48)
    calls = []
    real_window = tide.TiDEForecaster.window
    monkeypatch.setattr(tide.TiDEForecaster, "window", lambda self, start, series: calls.append(start) or real_window(self, start, series))
    model = tide.TiDEForecaster(**small).fit(df, starts, stop_after=2)
    assert sorted(calls) == sorted(list(starts) * 2)  # every window once an epoch, in a random order
    assert calls[:len(starts)] != list(starts)
    assert model.best_epochs == 2
    trained = df["demand"].to_numpy()[np.unique(starts[:, None] + np.arange(-gap_steps, horizon))]
    assert model.mean == pytest.approx(trained.mean()) and model.std == pytest.approx(trained.std())


def test_each_window_gives_two_steps_as_the_official_loader_does():
    df = make_features(days=40)
    starts = windows(df.index, history=720, stride=96)
    model = tide.TiDEForecaster(**small).fit(df, starts, stop_after=2)
    assert model.steps == 2 * 2 * len(starts)  # num_ts // batch_size + 1 = 2 batches per window, every epoch


def test_early_stopping_never_keeps_the_first_epoch_and_stops_after_more_than_patience(monkeypatch):
    df = make_features(days=40)
    starts = windows(df.index, history=720, stride=96)
    losses = iter([1.0, 5.0, 4.0, 4.5, 4.2, 4.1, 9.0, 9.0])
    monkeypatch.setattr(tide.TiDEForecaster, "held_out_loss", lambda self, valid, series: next(losses))
    model = tide.TiDEForecaster(patience=2, train_epochs=20, **small).fit(df, starts, valid=starts[:3])
    assert model.valid_losses == [1.0, 5.0, 4.0, 4.5, 4.2, 4.1]  # epoch 1 isn't kept; 3 (> 2) epochs after the best
    assert model.best_epochs == 3


def test_training_stops_once_the_learning_rate_is_zero(monkeypatch):
    df = make_features(days=40)
    starts = windows(df.index, history=720, stride=96)
    monkeypatch.setattr(tide, "decay_epochs", 0.01)  # the rate decays to zero within the first epoch
    losses = iter([3.0, 2.0, 1.0, 0.5])
    monkeypatch.setattr(tide.TiDEForecaster, "held_out_loss", lambda self, valid, series: next(losses))
    model = tide.TiDEForecaster(train_epochs=50, **small).fit(df, starts, valid=starts[:3])
    assert model.valid_losses == [3.0, 2.0] and model.best_epochs == 2


def test_fit_published_stops_on_the_held_out_quarter_then_trains_on_every_day(monkeypatch):
    import forecast_windows

    monkeypatch.setattr(forecast_windows, "first_training_day", "2024-01-25")
    df = make_features(days=50)
    calls = []
    real_fit = tide.TiDEForecaster.fit

    def fit(self, df, starts, valid=None, stop_after=None, verbose=False):
        calls.append({"starts": np.asarray(starts), "valid": valid, "stop_after": stop_after})
        return real_fit(self, df, starts[::96], valid=None if valid is None else valid[::96], stop_after=stop_after or 2)

    monkeypatch.setattr(tide.TiDEForecaster, "fit", fit)
    model = tide.fit_published(df, "2024-02-15", **small)
    every = training_windows(df.index, "2024-02-15")
    first, second = calls
    assert set(first["starts"]) | set(first["valid"]) <= set(every) and first["stop_after"] is None
    assert np.array_equal(second["starts"], every) and second["valid"] is None
    assert second["stop_after"] == model.best_epochs


def test_forecasts_are_the_forecast_day_in_mw_and_never_cross():
    df = make_features(days=40)
    model = tide.TiDEForecaster(**small).fit(df, windows(df.index, history=720, stride=48), stop_after=1)
    days = day_windows(df.index)[-2:]
    predicted = model.predict(df, days)
    assert predicted.shape == (2, horizon, 3)
    assert (np.diff(predicted, axis=-1) >= 0).all()
    assert 5000 < predicted[..., 1].mean() < 60000


def test_the_date_features_use_the_uk_clock():
    index = pd.DatetimeIndex(["2024-07-01 11:00", "2024-12-01 11:00"])
    hours = tide.date_features(index)[:, 1]  # hour of day, normalised as hours / 23 - 0.5
    assert hours == pytest.approx([12 / 23 - 0.5, 11 / 23 - 0.5])


def test_the_day_ahead_weather_reaches_the_forecast():
    df = make_features(days=40)
    model = tide.TiDEForecaster(**small).fit(df, windows(df.index, history=720, stride=48), stop_after=1)
    days = day_windows(df.index)[-2:]
    hot = {"temperature_2m": np.full((2, steps_ahead), 30.0), "hdd": np.zeros((2, steps_ahead))}
    assert not np.allclose(model.predict(df, days), model.predict(df, days, hot))
    series = model.prepare(df)
    _, future, _, _ = model.window(days[0], series, {name: value[0] for name, value in hot.items()})
    from forecast_windows import names

    assert np.allclose(future[0].numpy()[tide.date_count + names.index("temperature_2m")], 30.0)
    _, plain, _, _ = model.window(days[0], series)
    assert np.allclose(future[0].numpy()[:tide.date_count], plain[0].numpy()[:tide.date_count])  # date features unchanged


def test_a_seed_always_gives_the_same_model_whether_it_runs_alone_or_after_another():
    df = make_features(days=60)
    starts = day_windows(df.index)
    starts = starts[starts >= gap_steps + tide.history]
    train, test = starts[:-3], starts[-3:]
    alone = tide.TiDEForecaster(seed=1, **small).fit(df, train, stop_after=2).predict(df, test)
    again = tide.TiDEForecaster(seed=1, **small).fit(df, train, stop_after=2).predict(df, test)
    tide.TiDEForecaster(seed=42, **small).fit(df, train, stop_after=2)
    after = tide.TiDEForecaster(seed=1, **small).fit(df, train, stop_after=2).predict(df, test)
    assert np.array_equal(alone, again) and np.array_equal(alone, after)


def test_tensorflow_calculates_in_full_precision():
    import tensorflow as tf

    tide.official()
    assert not tf.config.experimental.tensor_float_32_execution_enabled()


def test_one_machine_per_seed_gives_the_same_forecasts_as_one_machine_for_all(tmp_path, monkeypatch):
    from gpu_files import read_all, read_files, runs_frame

    for name, value in {"train_epochs": 1, **small}.items():
        monkeypatch.setitem(tide.defaults, name, value)
    df = make_features(start="2023-01-08", days=50)
    calib_days = day_windows(df.index, "2023-02-14", "2023-02-20")
    test_days = day_windows(df.index, "2023-02-20")

    def run(run_seeds, path):
        runs = tide.tide_runs(df, calib_days, test_days, "2023-02-14", "2023-02-20", verbose=False, run_seeds=run_seeds)
        pd.concat([runs_frame(df.index, calib_days, test_days, *pair, run_seeds, w) for w, pair in runs.items()]
                  ).to_csv(path)
        return path

    seeds = tide.seeds
    together = read_files([run(list(seeds), tmp_path / "all.csv")])
    split = read_files([run([seed], tmp_path / f"seed{seed}.csv") for seed in seeds])
    times = [df.index[(d[:, None] + np.arange(horizon)).ravel()] for d in (calib_days, test_days)]
    for (a_calib, a_test), (b_calib, b_test) in zip(read_all(together, *times).values(), read_all(split, *times).values()):
        assert np.array_equal(a_calib.mean(axis=0), b_calib.mean(axis=0))
        assert np.array_equal(a_test.mean(axis=0), b_test.mean(axis=0))


def test_known_epochs_skip_early_stopping_and_give_the_same_model(monkeypatch):
    for name, value in {"train_epochs": 2, **small}.items():
        monkeypatch.setitem(tide.defaults, name, value)
    df = make_features(start="2023-01-08", days=50)
    test_days = day_windows(df.index, "2023-02-20")
    full = tide.fit_published(df, "2023-02-20", seed=1)
    calls = []
    real_fit = tide.TiDEForecaster.fit

    def fit(self, df, starts, valid=None, stop_after=None, verbose=False):
        calls.append((valid is None, stop_after))
        return real_fit(self, df, starts, valid=valid, stop_after=stop_after, verbose=verbose)

    monkeypatch.setattr(tide.TiDEForecaster, "fit", fit)
    skipped = tide.fit_published(df, "2023-02-20", epochs=full.best_epochs, seed=1)
    assert calls == [(True, full.best_epochs)]  # one training, on every day, for the known epochs: no early stopping
    assert skipped.best_epochs == full.best_epochs
    assert np.array_equal(skipped.predict(df, test_days), full.predict(df, test_days))


def test_a_stopped_run_carries_on_from_its_saved_stages(tmp_path, monkeypatch):
    for name, value in {"train_epochs": 1, **small}.items():
        monkeypatch.setitem(tide.defaults, name, value)
    df = make_features(start="2023-01-08", days=50)
    calib_days = day_windows(df.index, "2023-02-14", "2023-02-20")
    test_days = day_windows(df.index, "2023-02-20")
    prefix = tmp_path / "tide_runs_1.csv.gz.stages"

    def run():
        return tide.tide_runs(df, calib_days, test_days, "2023-02-14", "2023-02-20", verbose=False, run_seeds=[1],
                              checkpoint=prefix)

    first = run()
    stage1, stage2 = (tmp_path / f"tide_runs_1.csv.gz.stages.seed1.stage{n}.npz" for n in (1, 2))
    assert stage1.exists() and stage2.exists()
    stage2.unlink()  # stopped during the second stage: only the first was saved
    trained = []
    real = tide.fit_published

    def fit_published(df, last, **kwargs):
        trained.append(last)
        return real(df, last, **kwargs)

    monkeypatch.setattr(tide, "fit_published", fit_published)
    again = run()
    assert trained == ["2023-02-20"]  # only the unfinished stage is trained again
    for name in first:
        assert np.array_equal(first[name][0], again[name][0]) and np.array_equal(first[name][1], again[name][1])
