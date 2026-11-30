"""Load the trained models and forecast demand for one day."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from db import load_table
from evaluate import metrics
from train import features, split_date

models = Path("models")

def load_model():
    return joblib.load(models / "model.joblib")

def load_quantile_models():
    return joblib.load(models / "quantile_models.joblib")

def predict_day(model, df, date, quantile=None):
    local = df.index.tz_localize("UTC").tz_convert("Europe/London")
    day = df[local.date == pd.Timestamp(date).date()]
    if day.empty:
        raise ValueError(f"no data for {date}")
    forecast = model.predict(day[features])
    if quantile is not None:
        # the 10%, 50% and 90% forecasts sorted so they never cross, then the range calibrated and kept from crossing
        # the median, the same steps every model's forecasts go through in the comparison (src/comparison.py)
        low, forecast, high = np.sort(np.stack([quantile["models"][0.1].predict(day[features]), forecast,
                                                quantile["models"][0.9].predict(day[features])], axis=-1), axis=-1).T
    result = pd.DataFrame({"forecast": forecast, "actual": day["demand"]}, index=day.index)
    if quantile is not None:
        adjustment = quantile["adjustment"]
        result["low"] = np.minimum(low - adjustment, forecast)
        result["high"] = np.maximum(high + adjustment, forecast)
    return result

if __name__ == "__main__":
    date = sys.argv[1] if len(sys.argv) > 1 else "2026-08-26"
    if pd.Timestamp(date) < pd.Timestamp(split_date):
        print("warning: this date was in the training data, so the result will look too good")
    df = load_table("features")
    result = predict_day(load_model(), df, date, load_quantile_models())
    result["error"] = result["actual"] - result["forecast"]
    print(result[["low", "forecast", "high", "actual", "error"]].round().astype(int).to_string())
    m = metrics(result["actual"], result["forecast"])
    inside = ((result["actual"] >= result["low"]) & (result["actual"] <= result["high"])).sum()
    print(f"{date}: MAE {m['mae']:.0f} MW   MAPE {m['mape']:.2f}%   inside range {inside}/{len(result)}")