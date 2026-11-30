"""Train a next day demand model and compare it to a baseline. LightGBM uses its library defaults (100 trees, learning
rate 0.1, 31 leaves), as every model in the comparison uses its published defaults. Its forecast is the median, its 50%
quantile model, as every model's middle forecast is (with the pinball loss every model trains with); the 10% and 90%
models (src/quantiles.py) give its range."""

from pathlib import Path

import joblib
import lightgbm as lgb

from db import load_table
from evaluate import metrics
from forecast_windows import (
    split_date,
)
from tracking import log_run

models = Path("models")

features = ["temperature_2m", "hdd", "period", "dayofweek", "dayofyear", "is_holiday", "demand_lag_recent", "demand_lag_336", "demand_roll_96", "shortwave_radiation", "is_christmas",
            "wind_speed_10m", "relative_humidity_2m", "cloud_cover", "temperature_24h", "temperature_72h"]
target = "demand"

def train_model(train, seed=42):
    """LightGBM's 50% quantile model at its library defaults, with `seed` as its random seed."""
    model = lgb.LGBMRegressor(objective="quantile", alpha=0.5, random_state=seed, verbose=-1)
    model.fit(train[features], train[target])
    return model

if __name__ == "__main__":
    from comparison import training_rows

    df = load_table("features")
    train = training_rows(df, split_date)
    test = df[df.index >= split_date]
    print(f"train: {len(train)} rows, test: {len(test)} rows")

    baseline = metrics(test[target], test["demand_lag_336"])
    model = train_model(train)
    predictions = model.predict(test[features])
    result = metrics(test[target], predictions)

    for name, m in [("baseline", baseline), ("lightgbm", result)]:
        print(f"{name:10} MAE {m['mae']:6.0f} MW   RMSE {m['rmse']:6.0f} MW   MAPE {m['mape']:5.2f}%")

    models.mkdir(exist_ok=True)
    joblib.dump(model, models / "model.joblib")
    print("saved models/model.joblib")

    log_run(
        experiment="demand",
        params={"split_date": split_date, "features": ",".join(features), "n_estimators": model.n_estimators,
                "learning_rate": model.learning_rate, "train_rows": len(train), "test_rows": len(test)},
        metrics={f"{name}_{key}": value for name, m in [("baseline", baseline), ("lightgbm", result)] for key, value in m.items()},
        files=[models / "model.joblib"],
        model=model,
        registered_name="demand-forecast",
        input_example=test[features].head(),
    )
