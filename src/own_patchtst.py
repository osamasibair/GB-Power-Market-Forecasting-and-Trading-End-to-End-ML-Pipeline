"""This project's own PatchTST, implemented from the paper with a cross attention head, at its own default settings. Its
cross attention shows where each of tomorrow's half hours looks in the past week, which the official model's attention
can't, so the dashboard's Inside the Transformer page walks through it (src/walkthrough.py), in its tuned version:
experiments/tuning/tune_patchtst.py chooses its other settings (on the four quarters before the calibration year),
with the head fixed by design.
This default version is the tuning's starting point. Neither is in the model comparison, which uses the official
PatchTST (src/patchtst.py).

It reads the past week of demand as 27 overlapping 12 hour patches, rescaled by RevIN, and forecasts the 48 half hours of
the forecast day from them and that day's weather and calendar inputs: each half hour builds a query from its inputs and
uses cross attention to pick the patches it needs. It trains with its own loop (AdamW, a warm-up then cosine learning
rate, gradient clipping, every second window), as written before the comparison moved to published models.

It's trained like every model in this project: on the same training days (from forecast_windows.first_training_day),
with early stopping on the last quarter of them and then trained again on all of them for the epochs that run chose,
three seeds averaged, both weathers, and the same sorting and conformal calibration (src/comparison.py). The forecasts
are kept in the own_patchtst_forecasts table, apart from the comparison's.

On a GPU machine without the database (see src/gpu_files.py), then back here:
    python src/own_patchtst.py --from-file gpu_input.csv.gz --to-file own_patchtst_runs.csv.gz   # on the GPU
    python src/own_patchtst.py --import own_patchtst_runs.csv.gz                                  # here
Or everything here, with the database (slow without a GPU):
    python src/own_patchtst.py"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from forecast_windows import (
    arrays,
    covariate_columns,
    covariate_matrix,
    gap_steps,
    held_out,
    history_steps,
    horizon,
    names,
    seeds,
    sort_quantiles,
    training_windows,
)

quantiles = (0.1, 0.5, 0.9)
poolings = ("flatten", "mean", "attention")
lag_steps = (96, 336)  # the same half hour 2 days and 7 days earlier, both inside the history window
models = Path("models")
table = "own_patchtst_forecasts"

defaults = {"patch_len": 24, "stride": 12, "d_model": 64, "heads": 4, "layers": 2, "dropout": 0.1, "hidden": 128,
            "pooling": "attention", "lags": 0, "revin": 1, "weather": 1, "learning_rate": 1e-3, "weight_decay": 1e-2,
            "batch_size": 128, "max_epochs": 40, "patience": 6, "warmup": 0.05, "train_stride": 2, "seed": 42}
architecture = ["patch_len", "stride", "d_model", "heads", "layers", "dropout", "hidden", "pooling", "lags", "revin"]


def device():
    """Where training runs: the PATCHTST_DEVICE environment variable (cpu, mps, cuda or cuda:1), or cuda if there is
    one, otherwise cpu. Only the speed changes: the model is moved back to the CPU after training."""
    return torch.device(os.environ.get("PATCHTST_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))


def same_time(history):
    """For each of tomorrow's 48 half hours, the demand at the same half hour 2 days and 7 days earlier, taken from the
    history window, shape (batch, 48, 2). Same time yesterday isn't used, history stops at 08:00 the day before."""
    end = history_steps + gap_steps
    return torch.stack([history[:, end - lag:end - lag + horizon] for lag in lag_steps], dim=-1)


class RevIN(nn.Module):
    """Reversible instance normalisation: scale each week of history to mean 0 and spread 1, then undo it on the
    forecast, so the model learns the shape of demand and copes when the overall level drifts between seasons and
    years."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def normalise(self, x):
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False) + 1e-5
        return (x - mean) / std * self.weight + self.bias, mean, std

    def denormalise(self, y, mean, std):
        return (y - self.bias) / (self.weight + 1e-8) * std[..., None] + mean[..., None]


class PatchTST(nn.Module):
    """The transformer reads the past week as 27 overlapping patches. `pooling` decides how those 27 patch summaries
    become forecasts for each of tomorrow's 48 half hours:
    - "flatten": join them into one long vector and pass it through a large linear layer, as in the PatchTST paper
    - "mean": average them into one summary of the week
    - "attention": each forecast half hour builds a query from its time of day, weather and calendar, and uses
      cross attention to pick the patches it needs, so every half hour gets its own summary of the week"""

    def __init__(self, n_covariates, patch_len=24, stride=12, d_model=64, heads=4, layers=2, dropout=0.1, hidden=128,
                 pooling="attention", lags=0, revin=1):
        super().__init__()
        if pooling not in poolings:
            raise ValueError(f"pooling must be one of {poolings}, not {pooling!r}")
        if lags not in (0, 1):
            raise ValueError(f"lags must be 0 or 1, not {lags!r}")
        if revin not in (0, 1):
            raise ValueError(f"revin must be 0 or 1, not {revin!r}")
        self.lags, self.use_revin = lags, revin
        self.patch_len, self.stride, self.pooling = patch_len, stride, pooling
        n_patches = (history_steps - patch_len) // stride + 1
        self.revin = RevIN()
        self.embed = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        if pooling == "flatten":
            self.summary = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_patches * d_model, hidden), nn.GELU())
        else:
            self.summary = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, hidden), nn.GELU())
        self.covariate = nn.Sequential(nn.Linear(n_covariates + lags * len(lag_steps), hidden // 4), nn.GELU())
        self.step = nn.Parameter(torch.zeros(horizon, hidden // 4))
        self.head = nn.Sequential(nn.Linear(hidden + hidden // 4, hidden), nn.GELU(), nn.Linear(hidden, len(quantiles)))
        if pooling == "attention":
            self.norm = nn.LayerNorm(d_model)
            self.query = nn.Linear(hidden // 4, d_model)
            self.cross = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        if not revin:
            # without RevIN every week is scaled by the same mean and spread, those of the training data
            self.register_buffer("scale", torch.tensor([0.0, 1.0]))
        self.keep_attention, self.attention = False, None

    def normalise(self, history):
        if self.use_revin:
            return self.revin.normalise(history)
        mean, std = self.scale[0].expand(len(history), 1), self.scale[1].expand(len(history), 1)
        return (history - mean) / std, mean, std

    def denormalise(self, y, mean, std):
        if self.use_revin:
            return self.revin.denormalise(y, mean, std)
        return y * std[..., None] + mean[..., None]

    def forward(self, history, future):
        x, mean, std = self.normalise(history)
        patches = x.unfold(1, self.patch_len, self.stride)
        encoded = self.encoder(self.embed(patches) + self.position)
        if self.lags:
            future = torch.cat([future, same_time(x)], dim=-1)
        ahead = self.covariate(future) + self.step
        if self.pooling == "attention":
            encoded = self.norm(encoded)
            attended, self.attention = self.cross(self.query(ahead), encoded, encoded, need_weights=self.keep_attention)
            week = self.summary(attended)
        else:
            pooled = encoded if self.pooling == "flatten" else encoded.mean(dim=1)
            week = self.summary(pooled)[:, None, :].expand(-1, horizon, -1)
        out = self.head(torch.cat([week, ahead], dim=-1))
        median = out[..., 1]
        low = median - nn.functional.softplus(out[..., 0])
        high = median + nn.functional.softplus(out[..., 2])
        return self.denormalise(torch.stack([low, median, high], dim=-1), mean, std)


def pinball_loss(predicted, actual, scale):
    error = (actual[..., None] - predicted) / scale[..., None]
    q = torch.tensor(quantiles, dtype=predicted.dtype, device=predicted.device)
    return torch.maximum(q * error, (q - 1) * error).mean()


class PatchTSTForecaster:
    def __init__(self, **settings):
        unknown = set(settings) - set(defaults)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        self.settings = {**defaults, **settings}
        self.net = None

    def columns(self):
        return covariate_columns(bool(self.settings["weather"]))

    def tensors(self, df, starts, values=None):
        """For each window: the week of history in MW, the standardised inputs for the 48 half hours of the forecast
        day, and their actual demand. `values` replaces the weather inputs with the weather known at each cutoff
        (src/day_ahead.py's window_values)."""
        history, future, actual = arrays(df, np.asarray(starts))
        if values is not None:
            from day_ahead import replace_covariates

            future = replace_covariates(future, starts, values, names)
        future = (future[..., self.columns()] - self.cov_mean) / self.cov_std
        return torch.from_numpy(history), torch.from_numpy(future.astype(np.float32)), torch.from_numpy(actual)

    def loss(self, history, future, actual):
        scale = history.std(dim=1, unbiased=False) + 1e-5
        return pinball_loss(self.net(history, future), actual, scale[:, None])

    def fit(self, df, starts, valid=None, epochs=None, verbose=False, callback=None):
        """Train on the windows at `starts`. With `valid`, stop when the loss on those windows stops improving, keeping
        the best epoch; with `epochs`, train for exactly that many (used to train again on all the training days once
        the best length is known). `callback(epoch, loss)` is called after each epoch's validation loss, which lets
        Optuna stop poor trials early."""
        s = self.settings
        torch.manual_seed(s["seed"])
        starts = np.asarray(starts)
        cov = covariate_matrix(df)[starts[:, None] + np.arange(horizon)][..., self.columns()].reshape(-1, len(self.columns()))
        # an input that never changes in the training data (Christmas, when training ends before any) is left
        # unscaled, as sklearn's StandardScaler does; dividing by its zero spread would blow it up when it appears
        spread = cov.std(axis=0)
        self.cov_mean, self.cov_std = cov.mean(axis=0), np.where(spread > 1e-8, spread + 1e-6, 1.0).astype(np.float32)
        where = device()
        history, future, actual = (t.to(where) for t in self.tensors(df, starts))
        if valid is not None:
            valid_tensors = tuple(t.to(where) for t in self.tensors(df, valid))

        self.net = PatchTST(future.shape[-1], **{name: s[name] for name in architecture})
        if not s["revin"]:
            self.net.scale.copy_(torch.stack([history.mean(), history.std()]).cpu())
        self.net = self.net.to(where)
        epochs = epochs or s["max_epochs"]
        steps = epochs * math.ceil(len(history) / s["batch_size"])
        warmup = max(1, int(steps * s["warmup"]))
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"])
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda step: min(1, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(step, steps) / steps)))

        self.valid_losses, best, best_state, waited = [], float("inf"), None, 0
        generator = torch.Generator().manual_seed(s["seed"])
        for epoch in range(1, epochs + 1):
            self.net.train()
            started = time.perf_counter()
            for batch in torch.randperm(len(history), generator=generator).split(s["batch_size"]):
                batch = batch.to(where)
                optimiser.zero_grad()
                loss = self.loss(history[batch], future[batch], actual[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimiser.step()
                schedule.step()
            if valid is None:
                if verbose:
                    print(f"  epoch {epoch}/{epochs} ({time.perf_counter() - started:.0f}s)")
                continue
            self.net.eval()
            with torch.no_grad():
                valid_loss = self.valid_loss(*valid_tensors)
            self.valid_losses.append(valid_loss)
            if callback is not None:
                callback(epoch, valid_loss)
            if verbose:
                print(f"  epoch {epoch}: held-out loss {valid_loss:.4f} ({time.perf_counter() - started:.0f}s)")
            if valid_loss < best:
                best, waited = valid_loss, 0
                best_state = {name: value.detach().clone() for name, value in self.net.state_dict().items()}
            else:
                waited += 1
                if waited >= s["patience"]:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epochs = int(np.argmin(self.valid_losses)) + 1 if self.valid_losses else epochs
        self.net = self.net.to("cpu").eval()
        return self

    def valid_loss(self, history, future, actual):
        """The loss over held-out windows, in batches so a long stretch fits in a GPU's memory."""
        total = 0.0
        for part in torch.arange(len(history), device=history.device).split(4096):
            total += self.loss(history[part], future[part], actual[part]).item() * len(part)
        return total / len(history)

    def predict(self, df, starts, values=None):
        """Forecasts in MW for each window, shape (windows, 48, 3): the 10%, 50% and 90% quantiles, sorted by the step
        every model's forecasts go through. `values` replaces the weather inputs with the weather known at each cutoff."""
        history, future, _ = self.tensors(df, starts, values)
        with torch.no_grad():
            out = torch.cat([self.net(h, f) for h, f in zip(history.split(1024), future.split(1024))]).numpy()
        return sort_quantiles(out)

    def save(self, path, **extra):
        torch.save({"own": True, "settings": self.settings, "state": self.net.state_dict(),
                    "cov_mean": self.cov_mean.tolist(), "cov_std": self.cov_std.tolist(),
                    "best_epochs": self.best_epochs, **extra}, path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, weights_only=False)
        if not saved.get("own"):
            raise SystemExit(f"{path} isn't this project's own PatchTST")
        model = cls(**saved["settings"])
        model.cov_mean = np.array(saved["cov_mean"], dtype=np.float32)
        model.cov_std = np.array(saved["cov_std"], dtype=np.float32)
        model.best_epochs = saved["best_epochs"]
        model.net = PatchTST(len(model.cov_mean), **{name: model.settings[name] for name in architecture})
        model.net.load_state_dict(saved["state"])
        model.net.eval()
        return model, saved


def training_starts(index, last, settings=None):
    """The training windows before `last` (the same days every model trains on), every `train_stride`-th as its own
    default reads them."""
    stride = {**defaults, **(settings or {})}["train_stride"]
    return training_windows(index, last)[::stride]


def fit_own(df, last, verbose=False, callback=None, **settings):
    """Trained like every model with early stopping: on the first three quarters of the training days before `last`,
    stopped on the last quarter, then trained again on all of them for the epochs that run chose. `callback(epoch,
    loss)` gets the first run's held-out loss after each epoch (for Optuna's pruning)."""
    starts = training_starts(df.index, last, settings)
    fit_part, valid = held_out(df.index, starts, last)
    first = PatchTSTForecaster(**settings).fit(df, fit_part, valid=valid, verbose=verbose, callback=callback)
    if verbose:
        print(f"  early stopping chose {first.best_epochs} epochs; training again on all {len(starts):,} windows")
    final = PatchTSTForecaster(**settings).fit(df, starts, epochs=first.best_epochs, verbose=verbose)
    final.valid_losses = first.valid_losses
    return final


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
        print(f"{name} seed {seed}: training on the days before {calibration_start}")
        early = fit_own(df, calibration_start, verbose=verbose, **{**(settings or {}), "seed": seed})
        print(f"{name} seed {seed}: training on the days before {split_date}")
        final = fit_own(df, split_date, verbose=verbose, **{**(settings or {}), "seed": seed})
        for w, (calib_values, test_values) in values.items():
            runs[w][0].append(early.predict(df, calib_days, calib_values))
            runs[w][1].append(final.predict(df, test_days, test_values))
        if save_to is not None:
            Path(save_to).mkdir(parents=True, exist_ok=True)
            final.save(Path(save_to) / f"{name}_seed{seed}.pt", split_date=split_date)
        print(f"{name} seed {seed}: {early.best_epochs} and {final.best_epochs} epochs ({time.perf_counter() - started:.0f}s)")
    return {w: (np.stack(calib), np.stack(test)) for w, (calib, test) in runs.items()}


def save_forecasts(runs, df, calib_days, test_days, target="demand", name=table, key="patchtst"):
    """Each weather's seed-averaged forecasts, sorted and calibrated like every model's, in the `name` table (test
    days), and the calibration days' in `name`_calibration."""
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
    import pandas as pd

    test_frame = pd.DataFrame(test_table, index=df.index[rows(test_days)])
    save_table(test_frame, name)
    save_table(pd.DataFrame(calib_table, index=df.index[rows(calib_days)]), f"{name}_calibration")
    print(f"saved {name} and {name}_calibration")
    return test_frame


def read_settings(path):
    return json.loads(Path(path).read_text()) if path else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-file", metavar="FILE", help="on the GPU machine: train from src/gpu_files.py's export")
    parser.add_argument("--to-file", metavar="FILE", default="own_patchtst_runs.csv.gz",
                        help="where --from-file saves the forecasts (the models are saved next to it)")
    parser.add_argument("--import", dest="import_file", metavar="FILE", help="add forecasts made on another machine")
    parser.add_argument("--time-epoch", action="store_true", help="with --from-file: time one epoch, then stop")
    args = parser.parse_args()

    if args.from_file:
        from comparison import check_training_days
        from gpu_files import load, runs_frame

        df, calib_days, test_days, calibration_start, split_date, weather = load(args.from_file)
        check_training_days(df.index, calibration_start)
        if args.time_epoch:
            starts = training_starts(df.index, split_date)
            PatchTSTForecaster().fit(df, starts[:2000], epochs=1)  # warm-up
            began = time.perf_counter()
            PatchTSTForecaster().fit(df, starts, epochs=1)
            epoch = time.perf_counter() - began
            from forecast_windows import tuning_folds

            default_run = epoch * defaults["max_epochs"] * 4 * len(seeds)
            # a trial trains as fit_own does for each tuning period: on three quarters of the days before it, then all
            trial = sum(epoch * len(training_starts(df.index, start)) / len(starts) * defaults["max_epochs"] * 1.75
                        for start, _ in tuning_folds)
            raise SystemExit(f"one epoch over {len(starts):,} windows: {epoch:.0f}s, so at most "
                             f"{default_run / 60:.0f} minutes for all {len(seeds)} seeds ({defaults['max_epochs']} epochs, "
                             f"four trainings per seed), and roughly {(40 * trial + default_run) / 3600:.1f} hours for the "
                             "tuning's 40 trials and its winner at this size (larger trials take longer, pruned ones less)")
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
