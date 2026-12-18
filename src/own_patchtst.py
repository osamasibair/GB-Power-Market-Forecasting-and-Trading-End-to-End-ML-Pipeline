"""This project's own PatchTST: the official PatchTST (src/patchtst.py: the authors' code, their published ETTm1 settings
and training loop, the same input path for the weather and calendar and the same three quantiles) with one part
changed, its head. The official flatten head joins every patch summary of the past week into one long vector and
forecasts all 80 half hours from the cutoff through one linear layer. The cross attention head here gives each of the 80
half hours its own query, made from that half hour's weather, calendar and time inputs and its place in the forecast,
and lets it pick the patches of the week it needs. Everything else is the official model's, so the difference between
the two is the head alone.

Its cross attention shows where each of tomorrow's half hours looks in the past week, which the official model's
attention can't, so the dashboard's Inside the Transformer page walks through it (src/walkthrough.py), in its tuned
version: experiments/tuning/tune_patchtst.py chooses its settings (on the four quarters before the calibration year),
with the head fixed by design. This version, at the official model's published settings, is the tuning's starting
point. Neither is in the model comparison, which uses the official PatchTST.

It's trained exactly as the official PatchTST is (patchtst.fit_published): on the same training days, stopped early on
their last quarter, then trained again on all of them for the epochs that run chose; three seeds averaged, both
weathers, and the same sorting and conformal calibration as every model (src/comparison.py). The forecasts are kept in
the own_patchtst_forecasts table, apart from the comparison's. The version written from the paper with its own encoder,
size and training loop, used until 18 Dec 2026, is in the git history (commit 2397fab).

On a GPU machine without the database (see src/gpu_files.py), then back here:
    python src/own_patchtst.py --from-file gpu_input.csv.gz --to-file own_patchtst_runs.csv.gz   # on the GPU
    python src/own_patchtst.py --import own_patchtst_runs.csv.gz                                  # here
Or everything here, with the database (slow without a GPU):
    python src/own_patchtst.py"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import patchtst
from forecast_windows import seeds, steps_ahead
from patchtst import architecture, defaults, fit_published, quantiles

models = Path("models")
table = "own_patchtst_forecasts"
__all__ = ["CrossAttentionHead", "PatchTST", "PatchTSTForecaster", "architecture", "defaults", "fit_own", "own_runs",
           "quantiles", "save_forecasts"]


class CrossAttentionHead(nn.Module):
    """In place of the official flatten head: each of the 80 half hours from the cutoff makes a query from its own
    (standardised) inputs plus a learned vector for its place in the forecast, attends over the encoder's patch
    summaries with the model's number of heads, and maps what it reads to its three values (10%, 50%, 90%) through one
    linear layer, as the flatten head maps its vector to all of them. Takes and returns the official head's shapes."""

    def __init__(self, n_inputs, d_model, heads):
        super().__init__()
        self.query = nn.Linear(n_inputs, d_model)
        self.step = nn.Parameter(torch.zeros(steps_ahead, d_model))
        self.cross = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.out = nn.Linear(d_model, len(quantiles))
        # the half hours' inputs for the batch being forecast, set by PatchTST.forward for the length of one call
        self.future = None
        self.keep_attention, self.attention = False, None

    def forward(self, z):
        """z: [batch, 1 series, d_model, patches], the official encoder's output. Returns [batch, 1, 80 * 3] in the
        official head's order (each half hour's three values together)."""
        if self.future is None:
            raise RuntimeError("the cross attention head needs the forecast half hours' inputs: call PatchTST, not the head")
        patches = z[:, 0].transpose(1, 2)  # [batch, patches, d_model]
        queries = self.query(self.future) + self.step  # [batch, 80, d_model]
        read, self.attention = self.cross(queries, patches, patches, need_weights=self.keep_attention)
        return self.out(read).reshape(len(z), 1, -1)


class PatchTST(patchtst.PatchTST):
    """The official PatchTST of src/patchtst.py, its flatten head replaced by the cross attention head. With
    `keep_attention` on, `attention` holds the last call's weights, averaged over the heads: (batch, 80, patches)."""

    def __init__(self, n_inputs, patch_len=16, stride=8, d_model=128, heads=16, d_ff=256, layers=3, dropout=0.2):
        super().__init__(n_inputs, patch_len, stride, d_model, heads, d_ff, layers, dropout)
        self.official.model.head = CrossAttentionHead(n_inputs, d_model, heads)

    @property
    def head(self):
        return self.official.model.head

    @property
    def keep_attention(self):
        return self.head.keep_attention

    @keep_attention.setter
    def keep_attention(self, keep):
        self.head.keep_attention = keep

    @property
    def attention(self):
        return self.head.attention

    def forward(self, history, future):
        self.head.future = future
        try:
            return super().forward(history, future)
        finally:
            self.head.future = None


class PatchTSTForecaster(patchtst.PatchTSTForecaster):
    """The official PatchTST's forecaster (its training loop, inputs, saving), training this network."""

    network = PatchTST
    saved_as = "own_cross_attention"


def fit_own(df, last, verbose=False, **settings):
    """Trained as the official PatchTST is (patchtst.fit_published): on the first three quarters of the training days
    before `last`, stopped on the last quarter, then trained again on all of them for the epochs that run chose."""
    return fit_published(df, last, verbose=verbose, forecaster=PatchTSTForecaster, **settings)


def own_runs(df, calib_days, test_days, calibration_start, split_date, weather=None, settings=None, save_to=None,
             name="own_patchtst", verbose=True):
    """Each seed's forecasts for the calibration days (trained before them) and the test days (trained before the test
    year), with each weather: {weather: (calib runs, test runs)}, each (seeds, days, 48, 3). Each seed's final model is
    saved in `save_to` as {name}_seed{seed}.pt."""
    from comparison import day_ahead_values

    values = {"archive": (None, None)}
    if weather is not None:
        values["day_ahead"] = (day_ahead_values(df, calib_days, weather, "calibration days"),
                               day_ahead_values(df, test_days, weather, "test days"))
    runs = {w: ([], []) for w in values}
    for seed in seeds:
        started = time.perf_counter()
        print(f"{name} seed {seed}: training on the days before {calibration_start}", flush=True)
        early = fit_own(df, calibration_start, verbose=verbose, **{**(settings or {}), "seed": seed})
        print(f"{name} seed {seed}: training on the days before {split_date}", flush=True)
        final = fit_own(df, split_date, verbose=verbose, **{**(settings or {}), "seed": seed})
        for w, (calib_values, test_values) in values.items():
            runs[w][0].append(early.predict(df, calib_days, calib_values))
            runs[w][1].append(final.predict(df, test_days, test_values))
        if save_to is not None:
            Path(save_to).mkdir(parents=True, exist_ok=True)
            final.save(Path(save_to) / f"{name}_seed{seed}.pt", split_date=split_date)
        print(f"{name} seed {seed}: {early.best_epochs} and {final.best_epochs} epochs "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    return {w: (np.stack(calib), np.stack(test)) for w, (calib, test) in runs.items()}


def save_forecasts(runs, df, calib_days, test_days, target="demand", name=table, key="patchtst"):
    """Each weather's seed-averaged forecasts, sorted and calibrated like every model's, in the `name` table (test
    days), and the calibration days' in `name`_calibration."""
    import pandas as pd

    from comparison import calibrated, column, rows, seed_average
    from db import save_table

    actual_calib = df[target].to_numpy()[rows(calib_days)]
    test_table = {"actual": df[target].to_numpy()[rows(test_days)]}
    calib_table = {"actual": actual_calib}
    for w, (calib, test) in runs.items():
        calib_columns, test_columns, adjustment = calibrated(
            column(key, w), seed_average(calib).reshape(-1, 3), seed_average(test).reshape(-1, 3), actual_calib)
        test_table.update(test_columns)
        calib_table.update(calib_columns)
        print(f"{column(key, w)}: {len(calib)} runs averaged, range adjusted by {adjustment:.0f} MW")
    test_frame = pd.DataFrame(test_table, index=df.index[rows(test_days)])
    save_table(test_frame, name)
    save_table(pd.DataFrame(calib_table, index=df.index[rows(calib_days)]), f"{name}_calibration")
    print(f"saved {name} and {name}_calibration")
    return test_frame


def read_settings(path):
    return json.loads(Path(path).read_text()) if path else None


def time_epoch(df, split_date, forecaster):
    """Seconds for one epoch of `forecaster` at its defaults over every training window before `split_date`, after a
    short warm-up, and the number of windows."""
    from forecast_windows import training_windows

    starts = training_windows(df.index, split_date)
    forecaster().fit(df, starts[:2000], stop_after=1)  # warm-up
    began = time.perf_counter()
    forecaster().fit(df, starts, stop_after=1)
    return time.perf_counter() - began, len(starts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-file", metavar="FILE", help="on the GPU machine: train from src/gpu_files.py's export")
    parser.add_argument("--to-file", metavar="FILE", default="own_patchtst_runs.csv.gz",
                        help="where --from-file saves the forecasts (the models are saved next to it)")
    parser.add_argument("--import", dest="import_file", metavar="FILE", help="add forecasts made on another machine")
    parser.add_argument("--time-epoch", action="store_true",
                        help="with --from-file: time one epoch of this model and of the official PatchTST, then stop")
    args = parser.parse_args()

    if args.from_file:
        from comparison import check_training_days
        from gpu_files import load, runs_frame

        df, calib_days, test_days, calibration_start, split_date, weather = load(args.from_file)
        check_training_days(df.index, calibration_start)
        if args.time_epoch:
            own, windows = time_epoch(df, split_date, PatchTSTForecaster)
            official, _ = time_epoch(df, split_date, patchtst.PatchTSTForecaster)
            raise SystemExit(f"one epoch over {windows:,} windows: {own:.0f}s for this model, {official:.0f}s for the "
                             f"official PatchTST (ratio {own / official:.2f})")
        runs = own_runs(df, calib_days, test_days, calibration_start, split_date, weather,
                        save_to=Path(args.to_file).parent)
        import pandas as pd

        pd.concat([runs_frame(df.index, calib_days, test_days, *pair, seeds, w) for w, pair in runs.items()]
                  ).to_csv(args.to_file)
        raise SystemExit(f"saved {args.to_file} and the models next to it: import it with --import {args.to_file}")

    from comparison import print_scores, rows, scored
    from db import load_table
    from forecast_windows import calibration_start, day_windows, split_date

    df = load_table("features")
    calib_days = day_windows(df.index, calibration_start, split_date)
    test_days = day_windows(df.index, split_date)
    if args.import_file:
        from gpu_files import read_all

        runs = read_all(args.import_file, df.index[rows(calib_days)], df.index[rows(test_days)])
    else:
        try:
            weather = load_table("day_ahead_weather")
        except ValueError:
            weather = None
        runs = own_runs(df, calib_days, test_days, calibration_start, split_date, weather, save_to=models)
    forecasts = save_forecasts(runs, df, calib_days, test_days)
    print_scores(scored(forecasts, ["patchtst", "patchtst_dayahead"]))
