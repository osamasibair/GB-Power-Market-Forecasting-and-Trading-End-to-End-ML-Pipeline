import numpy as np
from synthetic import make_features

from quantiles import train_quantile_models
from train import features


def test_lightgbms_quantile_models_give_the_same_forecasts_from_the_same_seed():
    df = make_features(days=40)
    first, second = train_quantile_models(df, seed=1), train_quantile_models(df, seed=1)
    assert all(np.array_equal(first[q].predict(df[features]), second[q].predict(df[features])) for q in first)
