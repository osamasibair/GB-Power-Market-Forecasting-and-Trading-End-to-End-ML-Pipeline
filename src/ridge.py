"""Ridge regression baseline on exactly the features LightGBM uses. Comparing the two shows how much of
LightGBM's accuracy comes from the features and how much from LightGBM itself learning non linear effects, such as
temperature mattering differently at different times of day.

A linear model can't learn that 6pm differs from 3am from a number, so the half hour of the day and the day of the week
are one hot encoded, and the day of the year is turned into a sine and cosine so 31 December sits next to 1 January. The
other features are standardised, so the penalty treats them alike. Ridge rather than plain linear regression, because
the demand lags move together, and the penalty keeps their coefficients stable.

The penalty is scikit-learn's default (alpha 1.0), as every model in the comparison uses its published defaults. Ridge
is fitted on the same training days as every other model (comparison.training_rows): on the days before the calibration
year to forecast it, then on all the days before the test year. It forecasts one value, not quantiles, so its 80% range
is the forecast plus or minus the 80th percentile of its absolute errors on the calibration year, the simplest conformal
interval. It has no randomness, so seeds don't apply. Results are added as columns to transformer_forecasts and
transformer_calibration, so run src/train_patchtst.py first (it rewrites those tables), then this.
    python src/ridge.py"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train import features, target

categories = ["period", "dayofweek"]
numeric = [f for f in features if f not in categories + ["dayofyear"]] + ["year_sin", "year_cos"]
alpha = 1.0  # scikit-learn's default


def design(df):
    """The LightGBM features, with the day of the year as a position on a circle."""
    angle = 2 * np.pi * df["dayofyear"] / 365.25
    return df[features].assign(year_sin=np.sin(angle), year_cos=np.cos(angle))


def make_model(alpha=alpha):
    encode = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), categories),
                                ("numeric", StandardScaler(), numeric)])
    return make_pipeline(encode, Ridge(alpha=alpha))


def ridge_forecasts(df, calib, test, calibration_start, split_date, coverage=0.8, key="ridge", models=None):
    """Calibration year forecasts from the model fitted before it, test forecasts from the model fitted on everything
    before the test year, each with an 80% range from the calibration year errors. `models` reuses fitted models (for
    the same models' forecasts with the day-ahead weather)."""
    from comparison import training_rows

    if models is None:
        fit_part, train = training_rows(df, calibration_start), training_rows(df, split_date)
        models = (make_model().fit(design(fit_part), fit_part[target]), make_model().fit(design(train), train[target]))
    early = models[0].predict(design(calib))
    width = float(np.quantile(np.abs(calib[target].to_numpy() - early), coverage))
    point = models[1].predict(design(test))
    return {
        "models": models,
        "calibration": {key: early, f"{key}_low": early - width, f"{key}_high": early + width},
        "forecasts": {key: point, f"{key}_low": point - width, f"{key}_high": point + width},
    }


if __name__ == "__main__":
    from comparison import add_columns, print_scores, rows, scored
    from day_ahead import day_rows
    from db import load_table, save_table
    from forecast_windows import day_windows
    from quantiles import calibration_start
    from tracking import log_run
    from train import split_date

    df = load_table("features")
    calib_days, test_days = day_windows(df.index, calibration_start, split_date), day_windows(df.index, split_date)
    result = ridge_forecasts(df, df.iloc[rows(calib_days)], df.iloc[rows(test_days)], calibration_start, split_date)
    forecasts_table = add_columns(load_table("transformer_forecasts"), result["forecasts"])
    calibration_table = add_columns(load_table("transformer_calibration"), result["calibration"])
    try:
        weather = load_table("day_ahead_weather")
    except ValueError:
        weather = None
        print("day_ahead_weather not found (run src/day_ahead.py): only the archived weather is scored")
    if weather is not None:
        ahead = ridge_forecasts(df, day_rows(df, calib_days, weather)[0], day_rows(df, test_days, weather)[0],
                                calibration_start, split_date, key="ridge_dayahead", models=result["models"])
        forecasts_table = add_columns(forecasts_table, ahead["forecasts"])
        calibration_table = add_columns(calibration_table, ahead["calibration"])
    save_table(forecasts_table, "transformer_forecasts")
    save_table(calibration_table, "transformer_calibration")
    print("added ridge to transformer_forecasts and transformer_calibration")

    everything = scored(forecasts_table, ["baseline", "ridge", "lightgbm", "ridge_dayahead", "lightgbm_dayahead"])
    print_scores(everything)

    log_run(experiment="demand-ridge", params={"alpha": alpha, "features": ",".join(features)},
            metrics={f"ridge_{k}": v for k, v in everything["ridge"].items()}, files=[])