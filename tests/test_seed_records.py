"""Every model's seeds are recorded: LightGBM, tuned LightGBM and ridge save each seed's forecasts like the sequence
models, and src/seed_scores.py scores each seed and the average of every model."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synthetic import make_features

from forecast_windows import seeds

tuning = Path(__file__).resolve().parents[1] / "experiments" / "tuning"
# on macOS, LightGBM in a process that has loaded pytorch crashes (each brings its own openmp library, which is why
# src/train_patchtst.py scores LightGBM in a separate process), so these tests run where pytorch isn't loaded
needs_lightgbm = pytest.mark.skipif(sys.platform == "darwin" and "torch" in sys.modules,
                                    reason="pytorch is loaded in this process: run this file on its own on macOS")


def load_tuning(name):
    spec = importlib.util.spec_from_file_location(f"tuning_{name}", tuning / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_comparison(monkeypatch):
    """Synthetic features with the calibration and test years moved inside them."""
    import comparison
    import forecast_windows

    df = make_features(days=150)
    calibration_start, split_date = str(df.index[90 * 48].date()), str(df.index[120 * 48].date())
    monkeypatch.setattr(forecast_windows, "calibration_start", calibration_start)
    monkeypatch.setattr(forecast_windows, "split_date", split_date)
    monkeypatch.setattr(comparison, "first_training_day", str(df.index[30 * 48].date()))
    return df, calibration_start, split_date


@needs_lightgbm
def test_lightgbm_saves_each_seeds_forecasts_and_its_saved_average_is_their_average(monkeypatch):
    import train_patchtst
    from comparison import calibrated, seed_average
    from gpu_files import read_all

    df, _, _ = small_comparison(monkeypatch)
    monkeypatch.setattr(train_patchtst, "load_features", lambda: df)
    monkeypatch.setattr(train_patchtst, "load_day_ahead", lambda: None)
    out = train_patchtst.lightgbm_part()
    runs = out["runs"]
    for role in ("calibration", "test"):
        assert list(dict.fromkeys(runs[runs["role"] == role]["seed"])) == list(seeds)
    calib_runs, test_runs = read_all(runs, out["calib_index"], out["test_index"])["archive"]
    actual_calib = df.loc[out["calib_index"], "demand"].to_numpy()
    _, columns, _ = calibrated("lightgbm", seed_average(calib_runs), seed_average(test_runs), actual_calib)
    for key in ("lightgbm", "lightgbm_low", "lightgbm_high"):
        assert np.allclose(columns[key], out["forecasts"][key])
    assert np.allclose(test_runs, test_runs[0])  # LightGBM's seeds change nothing at its defaults


def test_lightgbm_only_replaces_lightgbms_and_the_baselines_columns_and_keeps_every_other_models(monkeypatch):
    import db
    import train_patchtst

    index = pd.date_range("2025-09-01", periods=4, freq="30min")
    calib_index = pd.date_range("2024-09-01", periods=4, freq="30min")
    test_table = pd.DataFrame({"actual": 1.0, "lightgbm": 0.0, "baseline": 0.0, "tide": 7.0}, index=index)
    calib_table = pd.DataFrame({"actual": 1.0, "lightgbm": 0.0, "tide": 7.0}, index=calib_index)
    part = {"test_index": index, "calib_index": calib_index,
            "forecasts": {"lightgbm": np.full(4, 2.0), "lightgbm_low": np.full(4, 1.0), "lightgbm_high": np.full(4, 3.0),
                          "baseline": np.full(4, 5.0)},
            "calibration": {"lightgbm": np.full(4, 2.0), "lightgbm_low": np.full(4, 1.0),
                            "lightgbm_high": np.full(4, 3.0)}}
    saved = {}
    monkeypatch.setattr(db, "save_table", lambda frame, name: saved.__setitem__(name, frame))
    train_patchtst.replace_lightgbm(test_table, calib_table, part)
    assert (saved["transformer_forecasts"]["tide"] == 7.0).all() and (saved["transformer_calibration"]["tide"] == 7.0).all()
    assert (saved["transformer_forecasts"]["lightgbm"] == 2.0).all() and (saved["transformer_forecasts"]["baseline"] == 5.0).all()
    with pytest.raises(SystemExit):
        train_patchtst.replace_lightgbm(test_table.iloc[1:], calib_table, part)


@needs_lightgbm
def test_tuned_lightgbm_saves_each_seeds_forecasts(monkeypatch, tmp_path):
    from comparison import rows
    from forecast_windows import day_windows
    from gpu_files import read_all, runs_table

    tune = load_tuning("tune_lightgbm")
    df, calibration_start, split_date = small_comparison(monkeypatch)
    monkeypatch.setattr(tune, "calibration_start", calibration_start)
    monkeypatch.setattr(tune, "split_date", split_date)
    monkeypatch.setattr(tune, "training_rows", __import__("comparison").training_rows)
    calib_days, test_days = day_windows(df.index, calibration_start, split_date), day_windows(df.index, split_date)
    calib, test = df.iloc[rows(calib_days)], df.iloc[rows(test_days)]
    settings = {**tune.defaults, "n_estimators": 20, "subsample": 0.8}
    runs = tune.tuned_runs(df, {"archive": (calib, test)}, settings)
    path = tmp_path / "lightgbm_tuned_runs.csv.gz"
    runs_table(runs, df.index, calib_days, test_days, seeds).to_csv(path)
    calib_runs, test_runs = read_all(str(path), calib.index, test.index)["archive"]
    assert len(calib_runs) == len(test_runs) == len(seeds)
    assert np.allclose(test_runs, runs["archive"][1])
    source = (tuning / "tune_lightgbm.py").read_text()
    assert "runs_table(runs, df.index, calib_days, test_days, seeds).to_csv(runs_file)" in source


def fake_runs(times_calib, times_test, run_seeds, weather_list=("archive", "day_ahead"), offset=0.0, seed=0):
    from gpu_files import runs_frame

    rng = np.random.default_rng(seed)
    index = times_calib.append(times_test)
    calib_days, test_days = [0], [len(times_calib)]
    parts = []
    for weather in weather_list:
        runs = [[np.sort(1000 + offset + rng.normal(0, 50, (48, 3)), axis=1) for _ in run_seeds] for _ in range(2)]
        parts.append(runs_frame(index, calib_days, test_days, runs[0], runs[1], run_seeds, weather))
    return pd.concat(parts)


def times():
    return pd.date_range("2024-09-02", periods=48, freq="30min"), pd.date_range("2025-09-01", periods=48, freq="30min")


def test_seed_scores_give_each_seed_and_the_average_for_a_seeded_model_scored_as_every_model_is():
    from comparison import calibrated, seed_average, summary
    from gpu_files import read_all
    from seed_scores import model_scores

    calib_times, test_times = times()
    frame = fake_runs(calib_times, test_times, list(seeds))
    rng = np.random.default_rng(1)
    actual_calib, actual_test = 1000 + rng.normal(0, 60, 48), 1000 + rng.normal(0, 60, 48)
    rows, middles = model_scores("m", "comparison", frame, True, calib_times, test_times, actual_calib, actual_test)
    for weather in ("archive", "day_ahead"):
        mine = [r for r in rows if r["weather"] == weather]
        assert [r["run"] for r in mine] == [f"seed {s}" for s in seeds] + ["3-seed average"]
        calib_runs, test_runs = read_all(frame, calib_times, test_times)[weather]
        _, columns, _ = calibrated("x", seed_average(calib_runs), seed_average(test_runs), actual_calib)
        expected = summary(actual_test, columns["x"], columns["x_low"], columns["x_high"])
        assert mine[-1]["mape"] == pytest.approx(expected["mape"])
        assert mine[-1]["coverage"] == pytest.approx(expected["coverage"])
        assert np.allclose(middles[weather], columns["x"])


def test_a_seeded_model_must_have_every_seed_and_one_without_seeds_has_one_run():
    from seed_scores import model_scores

    calib_times, test_times = times()
    actual = np.full(48, 1000.0)
    with pytest.raises(SystemExit):
        model_scores("m", "comparison", fake_runs(calib_times, test_times, list(seeds)[:2]), True, calib_times,
                     test_times, actual, actual)
    rows, _ = model_scores("z", "comparison", fake_runs(calib_times, test_times, [0]), False, calib_times, test_times,
                           actual, actual)
    assert [r["run"] for r in rows] == ["1 run", "1 run"]


def test_the_seed_scores_cover_every_model_and_the_baseline_and_check_each_average_against_its_saved_forecasts(tmp_path):
    from seed_scores import (
        all_scores,
        calibrated_scores,
        column,
        models,
        read_files,
        read_runs,
        seed_average,
    )

    expected = {"Chronos-2 fine-tuned", "TiDE", "PatchTST (official)", "Chronos-2 zero-shot", "LightGBM", "Ridge",
                "Tuned LightGBM", "Own PatchTST", "Tuned own PatchTST"}
    assert {m[0] for m in models} == expected
    assert [m[0] for m in models if not m[4]] == ["Chronos-2 zero-shot"]

    calib_times, test_times = times()
    rng = np.random.default_rng(2)
    actual_calib, actual_test = 1000 + rng.normal(0, 60, 48), 1000 + rng.normal(0, 60, 48)
    tables = {"transformer_forecasts": pd.DataFrame({"actual": actual_test, "baseline": actual_test + 30,
                                                     "baseline_dayahead": actual_test + 30}, index=test_times),
              "transformer_calibration": pd.DataFrame({"actual": actual_calib}, index=calib_times)}
    for number, (_, _, files, version, seeded, _) in enumerate(models):
        frame = fake_runs(calib_times, test_times, list(seeds) if seeded else [0], seed=number)
        if version is not None:
            frame.insert(0, "version", version)
        if len(files) == 1:
            path = tmp_path / files[0]
            frame = pd.concat([pd.read_csv(path, index_col="timestamp", parse_dates=True), frame]) if path.exists() else frame
            frame.to_csv(path)
        else:
            for f, s in zip(files, seeds):
                path = tmp_path / f
                part = frame[frame["seed"] == s]
                if path.exists():
                    part = pd.concat([pd.read_csv(path, index_col="timestamp", parse_dates=True), part])
                part.to_csv(path)

    # the saved tables hold each model's calibrated average, as the models' scripts save them
    for _, _, files, version, _, (table, key) in models:
        frame = read_files([tmp_path / f for f in files])
        if version is not None:
            frame = frame[frame["version"] == version]
        tables.setdefault(table, pd.DataFrame(index=test_times))
        for weather in ("archive", "day_ahead"):
            part = frame[frame["weather"] == weather]
            calib_runs, test_runs = read_runs(part, calib_times, test_times, weather)
            _, middle = calibrated_scores(seed_average(calib_runs), seed_average(test_runs), actual_calib, actual_test)
            tables[table][column(key, weather)] = middle

    scores = all_scores(lambda name: tables[name], folder=tmp_path)
    assert list(dict.fromkeys(scores["model"])) == [m[0] for m in models[:6]] + ["Naive baseline"] + \
        [m[0] for m in models[6:]]
    assert set(scores[scores["model"] == "Naive baseline"]["run"]) == {"1 run"}
    assert (scores.groupby(["model", "weather"]).size().drop(["Chronos-2 zero-shot", "Naive baseline"]) == 4).all()

    tables["transformer_forecasts"]["tide"] += 50  # a saved average that doesn't match its forecasts file
    with pytest.raises(SystemExit):
        all_scores(lambda name: tables[name], folder=tmp_path)
