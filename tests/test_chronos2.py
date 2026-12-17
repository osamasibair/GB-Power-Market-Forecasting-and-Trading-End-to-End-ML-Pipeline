import numpy as np
import pandas as pd
import pytest
import torch
from test_patchtst import make_features

from chronos2 import (
    accumulation,
    day_inputs,
    defaults,
    names,
    read_runs,
    regular_grid,
    runs_table,
    steps_ahead,
    training_series,
    variates,
)
from forecast_windows import day_windows, gap_steps, horizon, seeds

torch.set_num_threads(1)


def test_the_fine_tuning_settings_are_the_library_defaults():
    import inspect

    chronos = pytest.importorskip("chronos")
    signature = inspect.signature(chronos.Chronos2Pipeline.fit).parameters
    for name, value in defaults.items():
        assert signature[name].default == value, name
    assert signature["context_length"].default is None  # the model's own context length


def test_accumulated_batches_hold_exactly_the_tasks_of_one_default_batch():
    tasks = -(-256 // variates)  # a default batch fills with whole tasks until it holds at least 256 series
    assert variates == 17 and tasks == 16
    for micro in (1, 2, 4, 8, 16):
        batch_size, accumulate = accumulation(micro)
        per_batch = -(-batch_size // variates)
        assert per_batch == micro and per_batch * accumulate == tasks
    with pytest.raises(SystemExit):
        accumulation(3)


def test_the_grid_has_no_gaps_and_missing_demand_stays_missing():
    df = make_features(days=20)
    df = df.drop(df.index[500:510])
    demand, cov, grid = regular_grid(df)
    assert len(grid) == len(df) + 10 and np.isnan(demand).sum() == 10
    assert not np.isnan(cov).any() and cov.shape == (len(grid), len(names))


def test_each_day_sees_demand_up_to_08_00_and_covariates_for_the_next_80_half_hours():
    df = make_features(days=20)
    demand, cov, grid = regular_grid(df)
    start = day_windows(df.index)[-1:]
    position = grid.get_indexer(df.index[start])[0]
    (item,) = day_inputs(demand, cov, [position], context=500, use_covariates=True)
    assert len(item["target"]) == 500 and item["target"][-1] == demand[position - gap_steps - 1]
    assert all(len(values) == steps_ahead for values in item["future_covariates"].values())
    assert np.allclose(item["future_covariates"]["temperature_2m"][-horizon:], cov[position:position + horizon, 0])
    (plain,) = day_inputs(demand, cov, [position], context=500, use_covariates=False)
    assert set(plain) == {"target"}


def test_fine_tuning_only_sees_the_shared_training_days_before_the_cutoff(monkeypatch):
    import chronos2

    df = make_features(days=40)
    demand, cov, grid = regular_grid(df)
    monkeypatch.setattr(chronos2, "first_training_day", "2024-01-25")
    (series,) = training_series(demand, cov, grid, end=1500)
    first = grid.get_indexer([pd.Timestamp("2024-01-25")])[0] - steps_ahead
    assert len(series["target"]) == 1500 - first and series["target"][0] == demand[first]
    assert all(len(v) == len(series["target"]) for v in series["past_covariates"].values())


def test_runs_made_elsewhere_are_read_back_by_version_and_seed_and_checked(tmp_path):
    df = make_features(days=20)
    _, _, grid = regular_grid(df)
    days = grid.get_indexer(df.index[day_windows(df.index)])
    calib, test = days[:3], days[3:5]
    rng = np.random.default_rng(0)
    runs = {("chronos2_covariates", "archive"): (rng.normal(size=(1, 3, horizon, 3)), rng.normal(size=(1, 2, horizon, 3))),
            ("chronos2_finetuned", "archive"): (rng.normal(size=(len(seeds), 3, horizon, 3)),
                                                rng.normal(size=(len(seeds), 2, horizon, 3))),
            ("chronos2_finetuned", "day_ahead"): (rng.normal(size=(len(seeds), 3, horizon, 3)),
                                                  rng.normal(size=(len(seeds), 2, horizon, 3)))}
    runs_table(runs, grid, calib, test).to_csv(tmp_path / "runs.csv.gz")

    def times(positions):
        return grid[(positions[:, None] + np.arange(horizon)).ravel()]

    back = read_runs(tmp_path / "runs.csv.gz", times(calib), times(test))
    assert set(back) == set(runs)
    for key, (calib_runs, test_runs) in runs.items():
        assert np.allclose(back[key][0], calib_runs.reshape(len(calib_runs), -1, 3))
        assert np.allclose(back[key][1], test_runs.reshape(len(test_runs), -1, 3))
    with pytest.raises(SystemExit):
        read_runs(tmp_path / "runs.csv.gz", times(calib[:2]), times(test))


def tiny_pipeline():
    chronos = pytest.importorskip("chronos")
    from chronos.chronos2.config import Chronos2CoreConfig

    levels = [0.01, 0.05, *[round(x, 1) for x in np.arange(0.1, 0.95, 0.1)], 0.95, 0.99]
    config = Chronos2CoreConfig(d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4, chronos_config={
        "context_length": 512, "input_patch_size": 16, "input_patch_stride": 16, "output_patch_size": 16,
        "quantiles": levels, "use_reg_token": True, "use_arcsinh": True, "max_output_patches": 8})
    pipeline = chronos.Chronos2Pipeline(chronos.Chronos2Model(config))
    pipeline.model.eval()  # as the downloaded model is: from_pretrained sets evaluation mode
    return pipeline


def test_forecasts_read_the_models_own_context_and_have_the_right_shape_and_order(monkeypatch):
    import chronos2

    pipeline = tiny_pipeline()
    df = make_features(days=30)
    demand, cov, grid = regular_grid(df)
    positions = grid.get_indexer(df.index[day_windows(df.index)[-2:]])
    seen = []
    real = chronos2.day_inputs
    monkeypatch.setattr(chronos2, "day_inputs", lambda *a, **k: seen.append(a[3]) or real(*a, **k))
    out = chronos2.forecast(pipeline, demand, cov, positions, use_covariates=True)
    assert seen == [512]
    assert out.shape == (2, horizon, 3)
    assert (out[..., 0] <= out[..., 1]).all() and (out[..., 1] <= out[..., 2]).all()


def test_fine_tuning_runs_every_seed_and_gives_calibration_and_test_forecasts(tmp_path, monkeypatch):
    import chronos2

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chronos2, "first_training_day", "2024-01-25")
    df = make_features(days=60)
    demand, cov, grid = regular_grid(df)
    days = grid.get_indexer(df.index[day_windows(df.index)])
    shift = {name: np.full((3, 80), 5.0) for name in ("temperature_2m", "shortwave_radiation", "hdd")}
    runs = chronos2.fine_tuned_runs(tiny_pipeline(), demand, cov, grid, days[-6:-3], days[-3:],
                                    {"archive": (None, None), "day_ahead": (shift, shift)}, micro_tasks=8, steps=2)
    assert set(runs) == {"archive", "day_ahead"}
    for calib, test in runs.values():
        assert calib.shape == test.shape == (len(seeds), 3, horizon, 3)


def test_the_day_ahead_weather_replaces_only_the_future_weather_inputs():
    df = make_features(days=20)
    demand, cov, grid = regular_grid(df)
    positions = grid.get_indexer(df.index[day_windows(df.index)[-2:]])
    values = {"temperature_2m": np.full((2, steps_ahead), 99.0), "hdd": np.zeros((2, steps_ahead))}
    plain = day_inputs(demand, cov, positions, 500, True)
    ahead = day_inputs(demand, cov, positions, 500, True, values)
    assert (ahead[1]["future_covariates"]["temperature_2m"] == 99).all()
    assert np.array_equal(ahead[1]["past_covariates"]["temperature_2m"], plain[1]["past_covariates"]["temperature_2m"])
    assert np.array_equal(ahead[1]["future_covariates"]["is_holiday"], plain[1]["future_covariates"]["is_holiday"])


def test_fine_tuning_uses_the_library_defaults_and_accumulates_to_one_default_batch(tmp_path, monkeypatch):
    import chronos2

    seen = {}

    class Pipeline:
        model = torch.nn.Module()

        def fit(self, inputs, **kwargs):
            seen.update(kwargs)
            return self

    monkeypatch.setattr(chronos2, "first_training_day", "2024-01-25")
    df = make_features(days=40)
    demand, cov, grid = regular_grid(df)
    chronos2.fine_tune(Pipeline(), demand, cov, grid, 1500, 42, tmp_path, micro_tasks=2)
    assert seen["num_steps"] == 1000 and seen["learning_rate"] == 1e-6 and seen["finetune_mode"] == "full"
    assert "context_length" not in seen  # the model's own
    assert seen["batch_size"] == 34 and seen["gradient_accumulation_steps"] == 8 and seen["seed"] == 42


def test_a_seed_always_gives_the_same_fine_tuned_model_whether_it_runs_alone_or_after_another(tmp_path):
    import chronos2

    torch.manual_seed(0)
    pretrained = tiny_pipeline()  # stands in for the downloaded weights, which are the same every time
    df = make_features(days=60)
    demand, cov, grid = regular_grid(df)
    positions = grid.get_indexer(df.index[day_windows(df.index)[-3:]])

    def run(seed, name):
        tuned = chronos2.fine_tune(pretrained, demand, cov, grid, positions[0] - gap_steps, seed, tmp_path / name,
                                   micro_tasks=2, steps=3)
        return chronos2.forecast(tuned, demand, cov, positions, True)

    alone, again = run(1, "a"), run(1, "b")
    run(42, "c")
    assert np.array_equal(alone, again) and np.array_equal(alone, run(1, "d"))


def test_one_machine_per_seed_gives_the_same_forecasts_as_one_machine_for_all(tmp_path, monkeypatch):
    import chronos2

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chronos2, "first_training_day", "2024-01-25")
    torch.manual_seed(0)
    pretrained = tiny_pipeline()
    df = make_features(days=60)
    demand, cov, grid = regular_grid(df)
    days = grid.get_indexer(df.index[day_windows(df.index)])
    calib_positions, test_positions = days[-6:-3], days[-3:]
    values = {"archive": (None, None)}

    def run(run_seeds, path):
        runs = chronos2.all_runs(pretrained, demand, cov, grid, calib_positions, test_positions, values, 8, 2,
                                 run_seeds=run_seeds, zero_shot=seeds[0] in run_seeds)
        chronos2.runs_table(runs, grid, calib_positions, test_positions, run_seeds).to_csv(path)
        return path

    together = run(list(seeds), tmp_path / "all.csv")
    split = [run([seed], tmp_path / f"seed{seed}.csv") for seed in seeds]
    times = [grid[(positions[:, None] + np.arange(horizon)).ravel()] for positions in (calib_positions, test_positions)]
    one, many = chronos2.read_runs(together, *times), chronos2.read_runs(split, *times)
    assert set(one) == set(many)
    for key in one:
        for a, b in zip(one[key], many[key]):
            assert np.array_equal(np.mean(a, axis=0), np.mean(b, axis=0))
    with pytest.raises(SystemExit, match="seeds"):
        chronos2.read_runs(split[:2], *times)  # a missing seed is refused, never averaged over fewer
    with pytest.raises(SystemExit, match="more than one file"):
        chronos2.read_runs([*split, split[0]], *times)


def test_seeds_must_be_some_of_the_shared_seeds():
    from gpu_files import parse_seeds

    assert parse_seeds(None) == list(seeds) and parse_seeds([1]) == [1]
    for wrong in ([7], [1, 1]):
        with pytest.raises(SystemExit):
            parse_seeds(wrong)


def test_the_fine_tuned_model_forecasts_with_its_dropout_off(tmp_path):
    import chronos2

    torch.manual_seed(0)
    df = make_features(days=60)
    demand, cov, grid = regular_grid(df)
    positions = grid.get_indexer(df.index[day_windows(df.index)[-3:]])
    tuned = chronos2.fine_tune(tiny_pipeline(), demand, cov, grid, positions[0] - gap_steps, 42, tmp_path, 8, 2)
    assert not tuned.model.training
    first, again = (chronos2.forecast(tuned, demand, cov, positions, True) for _ in range(2))
    assert np.array_equal(first, again)


def test_versions_no_longer_compared_are_left_out_when_reading_runs(tmp_path):
    df = make_features(days=20)
    _, _, grid = regular_grid(df)
    days = grid.get_indexer(df.index[day_windows(df.index)])
    calib, test = days[:3], days[3:5]
    rng = np.random.default_rng(1)
    runs = {("chronos2_covariates", "archive"): (rng.normal(size=(1, 3, horizon, 3)), rng.normal(size=(1, 2, horizon, 3)))}
    table = runs_table(runs, grid, calib, test)
    old = table.copy()
    old["version"] = "chronos2"  # the demand-only zero shot version, which runs before 17 Dec 2026 also made
    pd.concat([table, old]).to_csv(tmp_path / "runs.csv.gz")

    def times(positions):
        return grid[(positions[:, None] + np.arange(horizon)).ravel()]

    assert set(read_runs(tmp_path / "runs.csv.gz", times(calib), times(test))) == {("chronos2_covariates", "archive")}
