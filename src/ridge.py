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
interval. Like every model that trains, it is fitted with each of the seeds in forecast_windows.seeds, passed as its
random_state, and its forecasts averaged. scikit-learn uses random_state only in its sag and saga solvers, not the one
it picks here, so the seeds give the same forecasts, as LightGBM's do at its defaults. Each seed's forecasts are saved to
data/ridge_runs.csv.gz (src/seed_scores.py scores each seed). Results are added as columns to transformer_forecasts and
transformer_calibration, so run src/train_patchtst.py first (it rewrites those tables), then this.
    python src/ridge.py"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from forecast_windows import seeds
from train import features, target

categories = ["period", "dayofweek"]
numeric = [f for f in features if f not in categories + ["dayofyear"]] + ["year_sin", "year_cos"]
alpha = 1.0  # scikit-learn's default


def design(df):
    """The LightGBM features, with the day of the year as a position on a circle."""
    angle = 2 * np.pi * df["dayofyear"] / 365.25
    return df[features].assign(year_sin=np.sin(angle), year_cos=np.cos(angle))


runs_file = "data/ridge_runs.csv.gz"


def make_model(alpha=alpha, seed=None):
    encode = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), categories),
                                ("numeric", StandardScaler(), numeric)])
    return make_pipeline(encode, Ridge(alpha=alpha, random_state=seed))


def ridge_forecasts(df, calib, test, calibration_start, split_date, coverage=0.8, key="ridge", models=None):
    """Calibration year forecasts from the models fitted before it, test forecasts from the models fitted on everything
    before the test year, one pair per seed and averaged, each with an 80% range from the calibration year errors.
    `models` reuses fitted models (for the same models' forecasts with the day-ahead weather). "runs" holds each seed's
    forecasts, (seeds, half hours) for each year."""
    from comparison import training_rows

    if models is None:
        fit_part, train = training_rows(df, calibration_start), training_rows(df, split_date)
        models = [(make_model(seed=seed).fit(design(fit_part), fit_part[target]),
                   make_model(seed=seed).fit(design(train), train[target])) for seed in seeds]
    early_runs = np.stack([early_model.predict(design(calib)) for early_model, _ in models])
    point_runs = np.stack([final_model.predict(design(test)) for _, final_model in models])
    early, point = early_runs.mean(axis=0), point_runs.mean(axis=0)
    width = float(np.quantile(np.abs(calib[target].to_numpy() - early), coverage))
    return {
        "models": models,
        "runs": (early_runs, point_runs),
        "calibration": {key: early, f"{key}_low": early - width, f"{key}_high": early + width},
        "forecasts": {key: point, f"{key}_low": point - width, f"{key}_high": point + width},
    }


def save_runs(runs, index, calib_days, test_days, path=runs_file):
    """Each seed's forecasts with each weather ({weather: (calib runs, test runs)}, (seeds, half hours) each) in the
    file format every model's runs use. Ridge forecasts one value, saved as its 10%, 50% and 90% forecasts alike, so
    calibrating them (comparison.calibrated) gives exactly its range: the forecast plus or minus the 80th percentile of
    its absolute calibration-year errors."""
    from gpu_files import runs_table

    def as_quantiles(year_runs):
        return [np.repeat(run[:, None], 3, axis=1) for run in year_runs]

    quantile_runs = {weather: (as_quantiles(calib), as_quantiles(test)) for weather, (calib, test) in runs.items()}
    runs_table(quantile_runs, index, calib_days, test_days, seeds).to_csv(path)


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
    runs = {"archive": result["runs"]} | ({"day_ahead": ahead["runs"]} if weather is not None else {})
    save_runs(runs, df.index, calib_days, test_days)
    print(f"saved each seed's forecasts to {runs_file}")

    everything = scored(forecasts_table, ["baseline", "ridge", "lightgbm", "ridge_dayahead", "lightgbm_dayahead"])
    print_scores(everything)

    log_run(experiment="demand-ridge", params={"alpha": alpha, "features": ",".join(features)},
            metrics={f"ridge_{k}": v for k, v in everything["ridge"].items()}, files=[])