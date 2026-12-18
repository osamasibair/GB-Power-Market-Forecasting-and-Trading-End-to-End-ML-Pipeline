import importlib.util
from pathlib import Path

import numpy as np
import pytest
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
    assert all(suggested[name] == defaults[name] for name in [*tune.search, "stride", "d_ff"])
    assert tune.best_settings(trial) == {name: defaults[name] for name in [*tune.search, "stride", "d_ff"]}


def test_the_defaults_are_queued_once():
    import optuna

    tune = load("tune_patchtst")
    study = optuna.create_study()
    tune.add_default_trial(study)
    tune.add_default_trial(study)
    assert len(study.trials) == 1 and study.trials[0].system_attrs["fixed_params"] == tune.default_params()


def test_both_tunings_run_the_same_way_no_trial_stopped_early_and_40_finished_trials(tmp_path):
    import inspect

    import optuna

    lightgbm, patchtst = load("tune_lightgbm"), load("tune_patchtst")
    study = patchtst.make_study(f"sqlite:///{tmp_path / 'study.db'}")
    assert isinstance(study.pruner, optuna.pruners.NopPruner)
    assert isinstance(study.sampler, optuna.samplers.TPESampler)
    for tune in (lightgbm, patchtst):
        source = inspect.getsource(tune)
        assert "should_prune" not in source and "MedianPruner" not in source
        assert "TPESampler(seed=42)" in source


def test_the_patchtst_tuning_runs_until_40_trials_have_finished(monkeypatch):
    import optuna

    tune = load("tune_patchtst")
    study = optuna.create_study(pruner=optuna.pruners.NopPruner())
    tune.add_default_trial(study)
    calls = []

    def fake(trial, df, parts):
        calls.append(trial.number)
        if len(calls) == 2:
            raise ValueError("a trial that fails doesn't count as finished")
        return tune.suggest(trial)["dropout"]

    monkeypatch.setattr(tune, "objective", fake)
    with pytest.raises(ValueError):
        tune.run_trials(study, None, None, trials=4)
    tune.run_trials(study, None, None, trials=4)  # run again, as after a stop: it carries on to 4 finished
    assert tune.finished(study) == 4 and tune.is_default(study.trials[0])
    tune.run_trials(study, None, None, trials=4)
    assert tune.finished(study) == 4


def test_lightgbm_trials_score_the_pinball_loss_of_all_three_quantile_models():
    from evaluate import quantile_loss
    from train import features, target

    tune = load("tune_lightgbm")
    df = make_features(days=40)
    fit_part, calib = df.iloc[:1000], df.iloc[1000:1480]
    loss, mape = tune.period_loss(tune.defaults, fit_part, calib)
    expected = np.mean([quantile_loss(calib[target].to_numpy(), tune.make_model(tune.defaults, q).fit(
        fit_part[features], fit_part[target]).predict(calib[features]), q) for q in (0.1, 0.5, 0.9)])
    assert np.isclose(loss, expected) and mape > 0


def test_the_tuning_periods_are_the_four_quarters_before_the_calibration_year_and_never_reach_it():
    import itertools

    import pandas as pd

    from forecast_windows import calibration_start, tuning_folds

    assert tuning_folds[0][0] == "2023-09-01" and tuning_folds[-1][1] == calibration_start
    assert all(end == start for (_, end), (start, _) in itertools.pairwise(tuning_folds))  # back to back
    assert all(pd.Timestamp(end) - pd.Timestamp(start) < pd.Timedelta(days=93) for start, end in tuning_folds)


def test_lightgbm_trains_each_period_on_the_days_before_it_and_scores_its_forecast_days():
    import pandas as pd

    from forecast_windows import first_training_day, tuning_folds

    tune = load("tune_lightgbm")
    df = make_features(start="2023-01-01", days=620)
    parts = tune.folds(df)
    assert len(parts) == len(tuning_folds)
    for (start, end), (fit_part, scored) in zip(tuning_folds, parts):
        assert fit_part.index.min() >= pd.Timestamp(first_training_day)
        assert fit_part.index.max() < pd.Timestamp(start) <= scored.index.min()
        assert scored.index.max() < pd.Timestamp(end)


def test_patchtst_trials_are_trained_as_the_chosen_settings_are_on_each_period_and_averaged(monkeypatch):
    import optuna

    import own_patchtst
    from own_patchtst import defaults

    tune = load("tune_patchtst")
    df = make_features(start="2023-01-08", days=60)
    seen = []

    class Model:
        best_epochs = 3

        def predict(self, df, starts):
            return np.stack([np.full((len(starts), 48), v) for v in (90.0, 100.0, 110.0)], axis=-1)

    def fake_fit_own(df, last, verbose=False, callback=None, **settings):
        seen.append((last, settings))
        return Model()

    monkeypatch.setattr(own_patchtst, "fit_own", fake_fit_own)
    trial = optuna.trial.FixedTrial({name: defaults[name] for name in tune.search})
    parts = [("2023-02-10", np.array([0]), np.full(48, 100.0)), ("2023-02-20", np.array([0, 48]), np.full(96, 120.0))]
    loss = tune.objective(trial, df, parts)
    assert [last for last, _ in seen] == ["2023-02-10", "2023-02-20"]
    assert all({k: s[k] for k in tune.search} == {k: defaults[k] for k in tune.search} for _, s in seen)
    first = np.mean([0.1 * 10, 0.0, 0.1 * 10])  # pinball of 90, 100 and 110 around 100, in MW
    second = np.mean([0.1 * 30, 0.5 * 20, 0.9 * 10])  # around 120
    assert np.isclose(loss, (first + second) / 2)
