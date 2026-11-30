import importlib.util
from pathlib import Path

import numpy as np
from synthetic import make_features

tuning = Path(__file__).resolve().parents[1] / "experiments" / "tuning"


def load(name):
    spec = importlib.util.spec_from_file_location(f"tuning_{name}", tuning / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lightgbms_first_trial_is_the_comparisons_lightgbm_at_its_library_defaults():
    from train import features, target, train_model

    tune = load("tune_lightgbm")
    df = make_features(days=40)
    ours = tune.make_model(tune.defaults, 0.5).fit(df[features], df[target]).predict(df[features])
    comparisons = train_model(df).predict(df[features])
    assert np.allclose(ours, comparisons)


def test_the_own_patchtsts_first_trial_is_its_own_defaults_and_every_searched_setting_is_one_of_its_settings():
    import optuna

    from own_patchtst import defaults

    tune = load("tune_patchtst")
    assert set(tune.search) <= set(defaults)
    trial = optuna.trial.FixedTrial({name: defaults[name] for name in tune.search})
    suggested = tune.suggest(trial)
    assert all(suggested[name] == defaults[name] for name in [*tune.search, "stride"])
