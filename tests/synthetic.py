"""Synthetic half-hourly features for the tests, without loading PyTorch or TensorFlow."""
import numpy as np
import pandas as pd

from features import build_features


def make_features(start="2024-01-01", days=120, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days * 48, freq="30min")
    step = np.arange(len(index))
    temperature = 10 - 6 * np.cos(2 * np.pi * index.dayofyear / 365.25) + rng.normal(0, 2, len(index))
    daily = np.sin(2 * np.pi * (step % 48 - 14) / 48)
    demand = 28000 + 5000 * daily - 250 * temperature - 2500 * (index.dayofweek >= 5) + rng.normal(0, 300, len(index))
    raw = pd.DataFrame({"demand": demand, "temperature_2m": temperature, "wind_speed_10m": 5.0 + rng.normal(0, 1, len(index)),
                        "relative_humidity_2m": 80 + rng.normal(0, 5, len(index)), "cloud_cover": rng.uniform(0, 100, len(index)),
                        "shortwave_radiation": np.clip(daily, 0, None) * 300}, index=index)
    return build_features(raw)
