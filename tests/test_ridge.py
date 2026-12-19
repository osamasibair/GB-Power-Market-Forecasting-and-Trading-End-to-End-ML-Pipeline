import numpy as np
from synthetic import make_features

from ridge import alpha, design, make_model, ridge_forecasts


def test_the_day_of_the_year_wraps_round_so_new_year_neighbours_are_close():
    df = make_features("2024-12-20", days=16)
    x = design(df)
    end_of_year = x[df["dayofyear"] == 366].iloc[0]  # 31 December 2024, a leap year
    new_year = x[df["dayofyear"] == 1].iloc[0]
    distance = np.hypot(end_of_year["year_sin"] - new_year["year_sin"], end_of_year["year_cos"] - new_year["year_cos"])
    assert distance < 0.05


def test_the_penalty_is_the_scikit_learn_default():
    import inspect

    from sklearn.linear_model import Ridge

    assert alpha == inspect.signature(Ridge).parameters["alpha"].default == 1.0
    assert make_model().steps[-1][1].alpha == 1.0


def test_ridge_trains_only_on_the_shared_training_days(monkeypatch):
    import comparison

    df = make_features(days=150)
    calibration_start, split_date = df.index[90 * 48], df.index[120 * 48]
    monkeypatch.setattr(comparison, "first_training_day", str(df.index[30 * 48]))
    fitted = []
    import ridge

    real = ridge.make_model

    def spy(**kwargs):
        model = real(**kwargs)
        original = model.fit
        model.fit = lambda x, y: fitted.append(x.index) or original(x, y)
        return model

    monkeypatch.setattr(ridge, "make_model", spy)
    calib = df[(df.index >= calibration_start) & (df.index < split_date)]
    ridge_forecasts(df, calib, df[df.index >= split_date], calibration_start, split_date)
    assert len(fitted) == 6  # before the calibration year and before the test year, for each seed
    assert all(index.min() == df.index[30 * 48] for index in fitted)
    assert all(index.max() < calibration_start for index in fitted[0::2])
    assert all(calibration_start < index.max() < split_date for index in fitted[1::2])


def test_forecasts_are_close_and_the_range_is_symmetric_and_calibrated_on_the_calibration_period():
    df = make_features(days=150)
    calibration_start, split_date = df.index[90 * 48], df.index[120 * 48]
    calib = df[(df.index >= calibration_start) & (df.index < split_date)]
    test = df[df.index >= split_date]
    out = ridge_forecasts(df, calib, test, calibration_start, split_date)
    point, low, high = (out["forecasts"][k] for k in ("ridge", "ridge_low", "ridge_high"))
    assert len(point) == len(test)
    assert np.allclose(high - point, point - low)
    errors = np.abs(calib["demand"].to_numpy() - out["calibration"]["ridge"])
    assert np.isclose(high[0] - point[0], np.quantile(errors, 0.8))
    assert np.mean(np.abs(point - test["demand"]) / test["demand"]) < 0.05

def test_ridge_is_fitted_with_each_seed_as_its_random_state_and_the_seeds_give_the_same_forecasts(monkeypatch):
    import ridge
    from forecast_windows import seeds

    df = make_features(days=150)
    calibration_start, split_date = df.index[90 * 48], df.index[120 * 48]
    given = []
    real = ridge.make_model
    monkeypatch.setattr(ridge, "make_model", lambda **kwargs: given.append(kwargs["seed"]) or real(**kwargs))
    calib = df[(df.index >= calibration_start) & (df.index < split_date)]
    out = ridge_forecasts(df, calib, df[df.index >= split_date], calibration_start, split_date)
    assert sorted(set(given)) == sorted(seeds) and len(given) == 2 * len(seeds)
    assert [m.steps[-1][1].random_state for m, _ in out["models"]] == list(seeds)
    early_runs, point_runs = out["runs"]
    assert early_runs.shape[0] == point_runs.shape[0] == len(seeds)
    assert np.allclose(point_runs, point_runs[0]) and np.allclose(early_runs, early_runs[0])
    assert np.allclose(out["forecasts"]["ridge"], point_runs.mean(axis=0))


def test_each_seeds_saved_forecasts_calibrate_to_exactly_ridges_range(tmp_path):
    from comparison import calibrated, rows, seed_average
    from forecast_windows import day_windows, seeds
    from gpu_files import read_all
    from ridge import save_runs

    df = make_features(days=150)
    calibration_start, split_date = df.index[90 * 48], df.index[120 * 48]
    calib_days, test_days = day_windows(df.index, calibration_start, split_date), day_windows(df.index, split_date)
    calib, test = df.iloc[rows(calib_days)], df.iloc[rows(test_days)]
    out = ridge_forecasts(df, calib, test, calibration_start, split_date)
    path = tmp_path / "ridge_runs.csv.gz"
    save_runs({"archive": out["runs"]}, df.index, calib_days, test_days, path=path)
    calib_runs, test_runs = read_all(str(path), calib.index, test.index)["archive"]
    assert len(calib_runs) == len(test_runs) == len(seeds)
    _, columns, _ = calibrated("ridge", seed_average(calib_runs), seed_average(test_runs), calib["demand"].to_numpy())
    for key in ("ridge", "ridge_low", "ridge_high"):
        assert np.allclose(columns[key], out["forecasts"][key])
