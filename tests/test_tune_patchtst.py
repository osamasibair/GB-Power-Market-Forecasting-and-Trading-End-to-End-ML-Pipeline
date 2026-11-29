from types import SimpleNamespace

import optuna
import pytest

from patchtst import CannotRun, PatchTST, PatchTSTForecaster, architecture, defaults
from tune_patchtst import (
    best_settings,
    confirm,
    lookback_comparison,
    natural_ends,
    objective,
    search,
    suggest,
)
from validation import edge_settings

base = {"history_days": 14}


def test_only_the_published_settings_are_searched():
    assert set(search) == {"patch_len", "d_model", "heads", "d_ff", "layers", "dropout", "learning_rate", "batch_size",
                           "epochs"}
    assert not set(base) & set(search)


def test_every_suggested_setting_is_a_valid_model_setting():
    trial = optuna.trial.FixedTrial({"patch_len": 32, "d_model": 64, "heads": 8, "d_ff": 128, "layers": 2,
                                     "dropout": 0.1, "learning_rate": 2e-4, "batch_size": 64, "epochs": 50})
    settings = suggest(trial)
    assert settings["stride"] == 16
    model = PatchTSTForecaster(**base, **settings)
    PatchTST(16, **{name: model.settings[name] for name in architecture})


def test_the_first_trial_is_the_published_defaults():
    trial = optuna.trial.FixedTrial({name: defaults[name] for name in search})
    settings = suggest(trial)
    assert all(settings[name] == defaults[name] for name in settings)


def test_every_default_lies_inside_its_search_range():
    trial = optuna.create_study().ask()
    suggest(trial)
    for name, d in trial.distributions.items():
        if hasattr(d, "choices"):
            assert defaults[name] in d.choices, name
        else:
            assert d.low <= defaults[name] <= d.high, name


def test_the_search_ranges():
    trial = optuna.create_study().ask()
    suggest(trial)
    d = trial.distributions
    assert d["patch_len"].choices == (4, 8, 16, 32, 64)
    assert d["d_model"].choices == (32, 64, 128, 256, 512)
    assert d["heads"].choices == (4, 8, 16, 32, 64)
    assert d["d_ff"].choices == (64, 128, 256, 512, 1024)
    assert d["batch_size"].choices == (32, 64, 128, 256, 512)
    assert (d["layers"].low, d["layers"].high) == (1, 5)
    assert (d["dropout"].low, d["dropout"].high, d["dropout"].log) == (0.05, 0.5, True)
    assert (d["learning_rate"].low, d["learning_rate"].high, d["learning_rate"].log) == (2e-5, 5e-4, True)
    assert (d["epochs"].low, d["epochs"].high, d["epochs"].log) == (20, 500, True)


def test_best_settings_add_the_stride_back_and_keep_the_lookback():
    trial = SimpleNamespace(params={"patch_len": 32, "learning_rate": 1e-3})
    assert best_settings(trial, base) == {**base, "patch_len": 32, "learning_rate": 1e-3, "stride": 16}


def test_settings_that_cant_run_are_skipped_and_dont_count_as_a_trial(monkeypatch):
    import tune_patchtst

    def years(df, settings):
        if settings["heads"] > settings["d_model"]:
            raise CannotRun("heads")
        return [{"loss": 1.0, "mape": 1.0}, {"loss": 1.0, "mape": 1.0}]

    monkeypatch.setattr(tune_patchtst, "patchtst_years", years)
    import parallel

    study = optuna.create_study()
    study.enqueue_trial({**{name: defaults[name] for name in search}, "d_model": 32, "heads": 64})  # can't run
    done = parallel.search(study, lambda trial: objective(trial, None, base), 3, wait=lambda _: None,
                           cannot_run=(CannotRun,))
    failed = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    assert len(done) == 3 and all(t.state == optuna.trial.TrialState.COMPLETE for t in done)
    assert failed and failed[0].user_attrs["cannot_run"] == "heads"


def test_the_best_trials_are_chosen_by_their_loss_averaged_over_every_seed():
    lucky = SimpleNamespace(number=1, value=260.0, params={"patch_len": 16, "dropout": 0.1})
    steady = SimpleNamespace(number=2, value=262.0, params={"patch_len": 16, "dropout": 0.2})
    later = {0.1: 280.0, 0.2: 263.0}  # the lucky trial's first seed was its best, the steady one's weren't
    seen = []

    def years(df, settings):
        seen.append(settings["seed"])
        return [{"loss": later[settings["dropout"]]}, {"loss": later[settings["dropout"]]}]

    results = confirm([lucky, steady], base, None, years)
    assert [r["trial"].number for r in results] == [2, 1]
    assert results[0]["mean"] == (262.0 + 4 * 263.0) / 5 and len(results[0]["losses"]) == 5
    assert seen == [1, 2, 3, 4] * 2


def test_every_lookback_is_trained_with_every_seed_and_ranked_by_its_loss_averaged_over_years_and_seeds():
    seen = []

    def years(df, settings):
        seen.append((settings["history_days"], settings["seed"]))
        loss = 300.0 - settings["history_days"] + settings["seed"]  # 42 days best; seeds move the loss
        return [{"loss": loss, "mape": 3.0}, {"loss": loss + 10, "mape": 4.0}]

    results, skipped = lookback_comparison(None, {"dropout": 0.2}, years=years)
    assert sorted(seen) == sorted((d, s) for d in (7, 14, 21, 28, 42) for s in (42, 1, 2, 3, 4))
    assert [r["days"] for r in results] == [42, 28, 21, 14, 7] and skipped == {}
    best = results[0]
    assert best["loss_year1"] == 300.0 - 42 + 52 / 5 and best["loss"] == best["loss_year1"] + 5 and best["mape"] == 3.5


def test_a_lookback_the_settings_cant_run_at_is_left_out_and_reported():
    def years(df, settings):
        if settings["history_days"] == 42:
            raise CannotRun("doesn't fit in the GPU memory a worker has")
        return [{"loss": 100.0 + settings["history_days"], "mape": 3.0}] * 2

    results, skipped = lookback_comparison(None, {}, years=years)
    assert [r["days"] for r in results] == [7, 14, 21, 28]
    assert skipped == {42: "doesn't fit in the GPU memory a worker has"}


def test_a_choice_at_a_natural_end_is_never_an_edge_to_widen():
    trial = optuna.create_study().ask()
    suggest(trial)
    params = {**trial.params, "dropout": 0.5, "layers": 1}
    flagged = {name for name, _, _ in edge_settings(params, trial.distributions, natural_ends)}
    assert not flagged & {"dropout", "layers"}


def test_the_last_choice_of_a_list_is_an_edge_to_widen():
    trial = optuna.create_study().ask()
    suggest(trial)
    params = {**trial.params, "patch_len": 64, "heads": 16, "d_model": 128, "d_ff": 256, "batch_size": 128,
              "layers": 3, "dropout": 0.2, "learning_rate": 1e-4, "epochs": 100}
    assert [name for name, _, _ in edge_settings(params, trial.distributions, natural_ends)] == ["patch_len"]


def test_every_range_is_where_the_starting_rule_puts_it():
    from validation import starting_range

    trial = optuna.create_study().ask()
    suggest(trial)
    kinds = {"patch_len": "doubling", "d_model": "doubling", "heads": "doubling", "d_ff": "doubling",
             "batch_size": "doubling", "layers": "count"}
    limits = {"layers": (1, None), "dropout": (None, 0.5)}
    for setting, d in trial.distributions.items():
        low, high = starting_range(defaults[setting], kinds.get(setting, "number"), *limits.get(setting, (None, None)))
        ends = (d.choices[0], d.choices[-1]) if hasattr(d, "choices") else (d.low, d.high)
        assert ends == pytest.approx((low, high)), setting
        if hasattr(d, "choices"):
            assert all(b == 2 * a for a, b in zip(d.choices, d.choices[1:])), setting  # doubling in between
