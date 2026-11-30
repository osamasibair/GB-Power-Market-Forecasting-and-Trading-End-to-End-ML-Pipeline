import numpy as np
from test_patchtst import make_features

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

    def spy():
        model = real()
        original = model.fit
        model.fit = lambda x, y: fitted.append(x.index) or original(x, y)
        return model

    monkeypatch.setattr(ridge, "make_model", spy)
    calib = df[(df.index >= calibration_start) & (df.index < split_date)]
    ridge_forecasts(df, calib, df[df.index >= split_date], calibration_start, split_date)
    assert all(index.min() == df.index[30 * 48] for index in fitted)
    assert fitted[0].max() < calibration_start and fitted[1].max() < split_date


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