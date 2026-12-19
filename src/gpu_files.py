"""Running the GPU models (PatchTST, TiDE, fine-tuned Chronos-2) on a machine with no access to the database, such as a
Kaggle notebook: export the features once, train there from the file, and import the forecasts it saves.
    python src/gpu_files.py --export data/gpu_input.csv.gz        # here: the features and which days are forecast
then on the GPU machine, for example (see notebooks/kaggle_gpu_models.ipynb):
    python src/train_patchtst.py --from-file gpu_input.csv.gz --to-file patchtst_runs.csv.gz
and back here:
    python src/train_patchtst.py --import patchtst_runs.csv.gz
The export also holds the day_ahead_weather table (src/day_ahead.py), so every model's run makes a second set of
forecasts with the weather as known at each cutoff. The forecasts file holds every seed's uncalibrated 10%, 50% and 90%
forecasts for each calibration-year and test-year half hour, with each weather; importing averages the seeds and
calibrates the range exactly as for every other model (src/comparison.py)."""
import argparse

import numpy as np
import pandas as pd

from forecast_windows import covariates, cycles, day_windows, horizon

columns = ["demand", *covariates, *cycles]


weathers = ("archive", "day_ahead")  # the archived forecasts the models train on, and the weather known at each cutoff


def export(df, path, calibration_start, split_date, day_ahead=None):
    """The columns the GPU models read, with the start of every calibration-year and test-year day marked, the two
    dates the models are trained up to, and the day_ahead_weather table."""
    frame = df[columns].copy()
    frame["role"] = ""
    frame.iloc[day_windows(df.index, calibration_start, split_date), frame.columns.get_loc("role")] = "calibration"
    frame.iloc[day_windows(df.index, split_date), frame.columns.get_loc("role")] = "test"
    frame.to_csv(path)
    pd.Series({"calibration_start": calibration_start, "split_date": split_date}).to_csv(meta_path(path), header=False)
    if day_ahead is not None:
        day_ahead.to_csv(weather_path(path))


def meta_path(path):
    return f"{path}.dates.csv"


def weather_path(path):
    return f"{path}.day_ahead.csv.gz"


def load(path):
    """The features, the calibration and test day starts, the calibration start and split dates, and the
    day_ahead_weather table (None if it wasn't exported)."""
    from pathlib import Path

    frame = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    frame.index = frame.index.tz_localize(None) if frame.index.tz is not None else frame.index
    role = frame.pop("role").fillna("")
    dates = pd.read_csv(meta_path(path), header=None, index_col=0).iloc[:, 0]
    weather = (pd.read_csv(weather_path(path), index_col="timestamp", parse_dates=True)
               if Path(weather_path(path)).exists() else None)
    return (frame, np.flatnonzero(role == "calibration"), np.flatnonzero(role == "test"),
            dates["calibration_start"], dates["split_date"], weather)


def runs_frame(index, calib_days, test_days, calib_runs, test_runs, seeds, weather="archive"):
    """Every seed's calibration-year and test-year forecasts, (days, 48, 3) each, as one row per half hour, made with
    `weather` (archive or day_ahead)."""
    parts = []
    for role, days, runs in (("calibration", calib_days, calib_runs), ("test", test_days, test_runs)):
        times = index[(np.asarray(days)[:, None] + np.arange(horizon)).ravel()]
        for seed, run in zip(seeds, runs):
            q = np.asarray(run).reshape(-1, 3)
            parts.append(pd.DataFrame({"weather": weather, "role": role, "seed": seed, "low": q[:, 0],
                                       "median": q[:, 1], "high": q[:, 2]}, index=pd.Index(times, name="timestamp")))
    return pd.concat(parts)


def runs_table(runs, index, calib_days, test_days, seeds):
    """Every weather's runs ({weather: (calib runs, test runs)}, one (half hours, 3) array per seed) as one runs table,
    the format every model's forecasts files use."""
    return pd.concat([runs_frame(index, calib_days, test_days, calib, test, seeds, weather)
                      for weather, (calib, test) in runs.items()])


def read_runs(source, calib_times, test_times, weather="archive"):
    """Each seed's calibration-year and test-year forecasts made on another machine (a file, or a table read from one)
    with `weather`, (seeds, half hours, 3) each, checked against the half hours this machine expects."""
    frame = source if isinstance(source, pd.DataFrame) else pd.read_csv(source, index_col="timestamp", parse_dates=True)
    path = "the file" if isinstance(source, pd.DataFrame) else source
    if "weather" in frame:
        frame = frame[frame["weather"] == weather]
        if frame.empty:
            raise SystemExit(f"{path} has no forecasts made with the {weather} weather")
    out = []
    for role, expected in (("calibration", calib_times), ("test", test_times)):
        part = frame[frame["role"] == role]
        runs = []
        for seed, run in part.groupby("seed", sort=False):
            if not run.index.equals(pd.DatetimeIndex(expected)):
                raise SystemExit(f"the {role} half hours in {path} don't match the database, export the inputs again")
            runs.append(run[["low", "median", "high"]].to_numpy())
        out.append(np.stack(runs))
    return out


def read_files(paths):
    """Forecasts files made on one or more machines (for instance one seed each) as one table, refusing a run that is in
    more than one of them."""
    frame = pd.concat([pd.read_csv(path, index_col="timestamp", parse_dates=True) for path in paths])
    keys = ["timestamp", *[name for name in ("version", "weather", "role", "seed") if name in frame]]
    if frame.reset_index().duplicated(subset=keys).any():
        raise SystemExit("the same run is in more than one file: import each seed's file once")
    return frame


def check_seeds(frame, expected):
    """Stop unless the runs are exactly the `expected` seeds, so a model is never averaged over fewer seeds than the
    others."""
    found = sorted(int(seed) for seed in set(frame["seed"]))
    if found != sorted(expected):
        raise SystemExit(f"the files hold seeds {found}, not {sorted(expected)}: import every seed's file together")


def parse_seeds(chosen):
    """The seeds a run trains: all of forecast_windows.seeds by default, or those named (for one machine per seed)."""
    from forecast_windows import seeds

    chosen = list(seeds) if not chosen else chosen
    unknown = sorted(set(chosen) - set(seeds))
    if unknown or len(set(chosen)) != len(chosen):
        raise SystemExit(f"--seeds must be some of {list(seeds)}, each once, not {chosen}")
    return chosen


def read_all(source, calib_times, test_times):
    """Every weather's runs in a forecasts file: {weather: (calib runs, test runs)}."""
    frame = source if isinstance(source, pd.DataFrame) else pd.read_csv(source, index_col="timestamp", parse_dates=True)
    present = [w for w in weathers if w in set(frame.get("weather", pd.Series(["archive"])))]
    return {w: tuple(read_runs(frame, calib_times, test_times, w)) for w in present}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", metavar="FILE", required=True, help="where to save the features for the GPU machine")
    args = parser.parse_args()

    from db import load_table
    from forecast_windows import calibration_start, split_date

    features = load_table("features")
    try:
        day_ahead = load_table("day_ahead_weather")
    except ValueError:
        raise SystemExit("day_ahead_weather not found, run src/day_ahead.py first") from None
    export(features, args.export, calibration_start, split_date, day_ahead)
    print(f"saved {args.export}, {meta_path(args.export)} and {weather_path(args.export)}: upload all three to the GPU machine")
