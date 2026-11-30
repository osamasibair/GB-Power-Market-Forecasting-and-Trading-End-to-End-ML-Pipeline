import numpy as np
import pandas as pd
import pytest
import torch
from synthetic import make_features

from forecast_windows import (
    day_windows,
    held_out,
    history_steps,
    horizon,
    names,
    training_windows,
)
from own_patchtst import (
    PatchTST,
    PatchTSTForecaster,
    RevIN,
    defaults,
    fit_own,
    own_runs,
    same_time,
    training_starts,
)

torch.set_num_threads(1)
small = {"d_model": 16, "hidden": 32}


def test_its_own_defaults_are_the_ones_it_was_written_with():
    assert {k: defaults[k] for k in ("patch_len", "stride", "d_model", "heads", "layers", "pooling", "learning_rate",
                                     "batch_size", "max_epochs", "patience", "train_stride")} == {
        "patch_len": 24, "stride": 12, "d_model": 64, "heads": 4, "layers": 2, "pooling": "attention",
        "learning_rate": 1e-3, "batch_size": 128, "max_epochs": 40, "patience": 6, "train_stride": 2}


def test_revin_round_trip_returns_the_original_values():
    revin = RevIN()
    x = torch.randn(4, 336) * 3000 + 30000
    normalised, mean, std = revin.normalise(x)
    restored = revin.denormalise(normalised[:, :48, None], mean, std)[..., 0]
    assert torch.allclose(restored, x[:, :48], rtol=1e-4)


@pytest.mark.parametrize("pooling", ["flatten", "mean", "attention"])
def test_every_pooling_gives_forecasts_whose_quantiles_never_cross(pooling):
    torch.manual_seed(0)
    net = PatchTST(n_covariates=len(names), pooling=pooling)
    out = net(torch.randn(8, history_steps) * 3000 + 30000, torch.randn(8, horizon, len(names)))
    assert out.shape == (8, horizon, 3)
    assert (out[..., 0] <= out[..., 1]).all() and (out[..., 1] <= out[..., 2]).all()


def test_each_forecast_half_hour_spreads_its_attention_over_the_27_patches():
    net = PatchTST(len(names)).eval()
    net.keep_attention = True
    net(torch.randn(2, history_steps) * 3000 + 30000, torch.randn(2, horizon, len(names)))
    assert net.attention.shape == (2, horizon, 27)
    assert torch.allclose(net.attention.sum(dim=-1), torch.ones(2, horizon))


def test_same_time_lags_are_the_demand_2_and_7_days_before_each_forecast_half_hour():
    from forecast_windows import arrays

    df = make_features(days=20)
    start = day_windows(df.index)[:1]
    history, _, _ = arrays(df, start)
    lags = same_time(torch.from_numpy(history))
    demand = df["demand"].to_numpy(dtype=np.float32)
    assert np.allclose(lags[0, :, 0], demand[start[0] - 96:start[0] - 96 + horizon])
    assert np.allclose(lags[0, :, 1], demand[start[0] - 336:start[0] - 336 + horizon])


def test_it_reads_every_weather_and_calendar_input_for_the_forecast_day_only():
    df = make_features(days=30)
    model = PatchTSTForecaster(max_epochs=1, **small).fit(df, day_windows(df.index)[:-2])
    history, future, actual = model.tensors(df, day_windows(df.index)[-2:])
    assert history.shape == (2, history_steps) and future.shape == (2, horizon, len(names))
    assert np.allclose(actual[0].numpy(), df["demand"].to_numpy()[day_windows(df.index)[-2]:][:horizon])


def test_same_seed_gives_the_same_forecast_and_saving_keeps_it(tmp_path):
    df = make_features(days=30)
    starts, test = day_windows(df.index)[:-2], day_windows(df.index)[-2:]
    first = PatchTSTForecaster(max_epochs=1, **small).fit(df, starts)
    second = PatchTSTForecaster(max_epochs=1, **small).fit(df, starts)
    assert np.allclose(first.predict(df, test), second.predict(df, test))
    first.save(tmp_path / "own.pt", split_date="2024-01-30")
    loaded, saved = PatchTSTForecaster.load(tmp_path / "own.pt")
    assert saved["split_date"] == "2024-01-30" and np.allclose(first.predict(df, test), loaded.predict(df, test))


def test_it_trains_on_the_same_days_as_every_model_every_second_window_with_the_last_quarter_held_out(monkeypatch):
    df = make_features(start="2023-01-08", days=40)
    last = "2023-02-14"
    seen = []
    real = PatchTSTForecaster.fit

    def record(self, df, starts, valid=None, epochs=None, **kwargs):
        seen.append((np.asarray(starts), None if valid is None else np.asarray(valid), epochs))
        return real(self, df, starts, valid=valid, epochs=epochs if epochs else 1, **kwargs)

    monkeypatch.setattr(PatchTSTForecaster, "fit", record)
    model = fit_own(df, last, max_epochs=1, **small)
    every = training_windows(df.index, last)
    assert np.array_equal(training_starts(df.index, last), every[::2])
    fit_part, valid = held_out(df.index, every[::2], last)
    assert np.array_equal(seen[0][0], fit_part) and np.array_equal(seen[0][1], valid)
    assert np.array_equal(seen[1][0], every[::2]) and seen[1][1] is None and seen[1][2] == model.best_epochs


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
                    settings={"max_epochs": 1, **small}, save_to=tmp_path, verbose=False)
    assert set(runs) == {"archive", "day_ahead"}
    calib, test = runs["archive"]
    assert calib.shape == (3, len(calib_days), horizon, 3) and test.shape == (3, len(test_days), horizon, 3)
    assert not np.allclose(runs["day_ahead"][1], test)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"own_patchtst_seed{s}.pt" for s in sorted((42, 1, 2))]


def test_a_seed_gives_the_same_model_after_another_seed_has_run():
    df = make_features(days=30)
    starts, test = day_windows(df.index)[:-2], day_windows(df.index)[-2:]
    alone = PatchTSTForecaster(max_epochs=1, seed=1, **small).fit(df, starts).predict(df, test)
    PatchTSTForecaster(max_epochs=1, seed=42, **small).fit(df, starts)
    assert np.array_equal(alone, PatchTSTForecaster(max_epochs=1, seed=1, **small).fit(df, starts).predict(df, test))


def test_an_input_never_seen_changing_in_training_stays_on_its_own_scale():
    df = make_features(start="2024-02-01", days=40)  # no Christmas in the training days
    starts = day_windows(df.index)
    model = PatchTSTForecaster(max_epochs=1, **small).fit(df, starts)
    christmas = names.index("is_christmas")
    assert model.cov_std[christmas] == 1.0 and model.cov_mean[christmas] == 0.0
    shown = df.copy()
    shown["is_christmas"] = 1
    _, future, _ = model.tensors(shown, starts[-1:])
    assert np.allclose(future[..., christmas].numpy(), 1.0)
