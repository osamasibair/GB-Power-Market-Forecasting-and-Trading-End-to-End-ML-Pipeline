"""PatchTST, the published model (Nie et al., "A Time Series is Worth 64 Words", ICLR 2023), run from the authors' own
code, unchanged (src/patchtst_official, commit 204c21e), with their training loop, as every model in this project is
used in its published form. It gets only the two adaptations every model gets:
- the 10%, 50% and 90% forecasts, trained with the pinball loss: the official head forecasts three values for each half
  hour instead of one (the official model forecasts one value, trained with the squared error)
- a fixed way to take the weather and calendar inputs, as the official model reads only past demand: each forecast half
  hour's inputs go through one hidden layer of 128 units (the official default d_model) with GELU (the official
  activation) to three values, added to the official model's three. Its size is fixed and never searched.
Like the official model, it forecasts every half hour after its history: the 80 from the 08:00 cutoff to the end of the
forecast day (forecast_windows.steps_ahead). It trains on all 80 and is scored, like every model, on the 48 of the
forecast day.

The official training loop (PatchTST_supervised/exp/exp_main.py): Adam, the one-cycle learning rate stepped every batch
(pct_start 0.4), shuffled windows with the last incomplete batch dropped, no gradient clipping, and the demand scaled
once by the mean and spread of the training data (the official StandardScaler), with RevIN inside the model as in the
official code. Training windows start every half hour, the official stride of 1. The number of epochs is a setting run
in full, as the number of trees is for the boosting models: nothing stops training by looking at a year being scored.

The defaults are the authors' published settings for ETTm1 (PatchTST_supervised/scripts/PatchTST/ettm1.sh), the
published dataset closest to this one in length (about 70,000 points), number of series and time step: 3 layers, 16
heads, d_model 128, d_ff 256, dropout 0.2, patches of 16 with a stride of 8, learning rate 1e-4, batches of 128, 100
epochs. The lookback is chosen like every model's (forecast_windows.lookbacks); 7 days is the official 336 steps.

A combination of settings the official code can't run (more heads than d_model) or that doesn't fit in the GPU memory a
worker has (PATCHTST_GPU_SHARE of the GPU) raises CannotRun before it trains: the search skips it and runs another in
its place, so it still gets its full number of trained trials (src/parallel.py)."""
import gc
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from forecast_windows import (
    arrays,
    covariate_columns,
    gap_steps,
    horizon,
    longest_history,
    lookbacks,
    sort_quantiles,
    steps_ahead,
    training_windows,
)

official_path = Path(__file__).resolve().parent / "patchtst_official"
sys.path.insert(0, str(official_path))  # the official files import each other by these folder names
from models.PatchTST import Model as OfficialPatchTST

if not Path(sys.modules[OfficialPatchTST.__module__].__file__).resolve().is_relative_to(official_path):
    raise ImportError("models.PatchTST must be the official file in src/patchtst_official")

quantiles = (0.1, 0.5, 0.9)
# the official settings that aren't searched, at their published ETTm1 values (or the official defaults where the
# script doesn't set them): fc_dropout isn't used by the official flatten head
official = {"fc_dropout": 0.2, "head_dropout": 0.0, "padding_patch": "end", "revin": 1, "affine": 0, "subtract_last": 0,
            "decomposition": 0, "kernel_size": 25, "individual": 0, "pct_start": 0.4}
input_hidden = 128  # the input path's width: the official default d_model, fixed
defaults = {"history_days": 7, "patch_len": 16, "stride": 8, "d_model": 128, "heads": 16, "d_ff": 256, "layers": 3,
            "dropout": 0.2, "learning_rate": 1e-4, "batch_size": 128, "epochs": 100,
            "weather": 1, "solar": 1, "christmas": 1, "seed": 42}
architecture = ["history_days", "patch_len", "stride", "d_model", "heads", "d_ff", "layers", "dropout"]


class CannotRun(Exception):
    """These settings can't run here: the official code can't build them, or they don't fit in the GPU memory."""


def device():
    """Where training runs: the PATCHTST_DEVICE environment variable (cpu, mps for a Mac's GPU, cuda for an Nvidia GPU),
    cpu if it isn't set. On a GPU each worker may use PATCHTST_GPU_SHARE of its memory (1 if it isn't set; 0.45 when two
    workers share a GPU), so whether settings fit is decided the same way every time. Only the speed changes: the model
    is moved back to the CPU after training, so saved models and the live job don't depend on where it was trained."""
    where = torch.device(os.environ.get("PATCHTST_DEVICE", "cpu"))
    if where.type == "cuda":
        index = where.index if where.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("PATCHTST_GPU_SHARE", "1")), index)
    return where


class PatchTST(nn.Module):
    """The official PatchTST, forecasting the 10%, 50% and 90% quantiles of the 80 half hours after its history, plus
    the input path for the weather and calendar. Takes the history in MW and the inputs standardised, and returns MW."""

    def __init__(self, n_inputs, history_days=7, patch_len=16, stride=8, d_model=128, heads=16, d_ff=256, layers=3,
                 dropout=0.2):
        super().__init__()
        if history_days not in lookbacks:
            raise ValueError(f"history_days must be one of {lookbacks}, not {history_days!r}")
        if d_model % heads:
            raise CannotRun(f"{heads} heads don't divide d_model {d_model} (the official code splits d_model between them)")
        if patch_len > history_days * 48:
            raise CannotRun(f"patches of {patch_len} are longer than {history_days} days of history")
        configs = SimpleNamespace(enc_in=1, seq_len=history_days * 48, pred_len=steps_ahead * len(quantiles),
                                  e_layers=layers, n_heads=heads, d_model=d_model, d_ff=d_ff, dropout=dropout,
                                  patch_len=patch_len, stride=stride,
                                  **{k: v for k, v in official.items() if k != "pct_start"})
        self.official = OfficialPatchTST(configs)
        self.inputs = nn.Sequential(nn.Linear(n_inputs, input_hidden), nn.GELU(), nn.Linear(input_hidden, len(quantiles)))
        # the demand's mean and spread in the training data, the one scale (the official StandardScaler)
        self.register_buffer("scale", torch.tensor([0.0, 1.0]))

    def forward(self, history, future):
        """history: (batch, half hours) in MW; future: (batch, 80, inputs), standardised. Returns (batch, 80, 3) in MW:
        the official model's three values for each half hour plus the input path's, unsorted as the official outputs
        are (every model's forecasts are sorted by forecast_windows.sort_quantiles)."""
        mean, std = self.scale[0], self.scale[1]
        x = ((history - mean) / std)[..., None]  # the official input: [batch, length, 1 series]
        out = self.official(x)[..., 0].reshape(len(history), steps_ahead, len(quantiles))
        return (out + self.inputs(future)) * std + mean


def pinball_loss(predicted, actual, scale):
    """The pinball loss over the 10%, 50% and 90% forecasts, in units of `scale` (the one training-data spread)."""
    error = (actual[..., None] - predicted) / scale
    q = torch.tensor(quantiles, dtype=predicted.dtype, device=predicted.device)
    return torch.maximum(q * error, (q - 1) * error).mean()


class PatchTSTForecaster:
    def __init__(self, **settings):
        unknown = set(settings) - set(defaults)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        self.settings = {**defaults, **settings}
        self.net = None

    def history(self):
        """How many past half hours each forecast reads."""
        return self.settings["history_days"] * 48

    def columns(self):
        return covariate_columns(bool(self.settings["weather"]), bool(self.settings["solar"]), bool(self.settings["christmas"]))

    def tensors(self, df, starts):
        """For each window: the history in MW, the standardised inputs for the 80 half hours from the cutoff, and the
        actual demand for them."""
        history, future, actual = arrays(df, starts, self.history(), steps_ahead)
        future = (future[..., self.columns()] - self.input_mean) / self.input_std
        return torch.from_numpy(history), torch.from_numpy(future.astype(np.float32)), torch.from_numpy(actual)

    def fit(self, df, starts, valid=None, epochs=None, verbose=False, callback=None):
        """Train on the windows at `starts` for exactly `epochs` (the setting if not given), with the official training
        loop. With `valid` (forecast days), the pinball loss on them is recorded after every epoch for the learning curve
        only: nothing is chosen from it. `callback(epoch, loss)` is called after each. Raises CannotRun if the settings
        can't be built or don't fit in the GPU memory."""
        s = self.settings
        epochs = epochs or s["epochs"]
        steps_per_epoch = len(starts) // s["batch_size"]  # the last incomplete batch is dropped, as in the official loader
        if steps_per_epoch == 0:
            raise ValueError(f"{len(starts)} training windows, fewer than one batch of {s['batch_size']}")
        demand = df["demand"].to_numpy(dtype=np.float64)[starts.min() - gap_steps:starts.max() + horizon]
        inputs = arrays(df, starts, self.history(), steps_ahead)[1][..., self.columns()].reshape(-1, len(self.columns()))
        # standardised as sklearn's StandardScaler does: an input that never changes in the training data is left unscaled
        spread = inputs.std(axis=0)
        self.input_mean, self.input_std = inputs.mean(axis=0), np.where(spread > 1e-8, spread, 1.0)
        history, future, actual = self.tensors(df, starts)

        torch.manual_seed(s["seed"])
        self.net = PatchTST(future.shape[-1], **{name: s[name] for name in architecture})
        self.net.scale.copy_(torch.tensor([demand.mean(), demand.std()]))
        where = device()
        failed = None
        try:
            self.valid_losses = self._train(history, future, actual, where, epochs, steps_per_epoch, valid, df, verbose,
                                            callback)
        except torch.cuda.OutOfMemoryError:
            failed = "doesn't fit in the GPU memory a worker has"
        if failed:
            self.net = None
            gc.collect()
            torch.cuda.empty_cache()
            raise CannotRun(failed)
        self.best_epochs = epochs
        self.net.to("cpu").eval()
        return self

    def _reserve(self, df, where, tensors):
        """On a GPU, memory set aside so that the training data and this reserve always take as much as the largest
        training set this data allows (every window up to its end), so whether settings fit in the memory doesn't depend
        on which year is being trained for. None on a CPU."""
        if where.type != "cuda":
            return None
        largest = len(training_windows(df.index, last=df.index.max() + pd.Timedelta(minutes=30), history=longest_history))
        per_window = sum(t[0].numel() * t.element_size() for t in tensors)
        used = sum(t.numel() * t.element_size() for t in tensors)
        return torch.empty(max(largest * per_window - used, 0), dtype=torch.uint8, device=where)

    def _train(self, history, future, actual, where, epochs, steps_per_epoch, valid, df, verbose, callback):
        s, net = self.settings, self.net.to(where)
        # the training data is kept on the training device: copying each batch from the CPU took over half of every
        # training step on a GPU. Only the speed changes: the batches and the results are the same
        history, future, actual = history.to(where), future.to(where), actual.to(where)
        reserved = self._reserve(df, where, (history, future, actual))  # noqa: F841 (held until training ends)
        optimiser = torch.optim.Adam(net.parameters(), lr=s["learning_rate"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimiser, steps_per_epoch=steps_per_epoch,
                                                       pct_start=official["pct_start"], epochs=epochs,
                                                       max_lr=s["learning_rate"])
        scale = net.scale[1]
        generator = torch.Generator().manual_seed(s["seed"])
        losses = []
        for epoch in range(1, epochs + 1):
            net.train()
            order = torch.randperm(len(history), generator=generator)[:steps_per_epoch * s["batch_size"]].to(where)
            for batch in order.split(s["batch_size"]):
                optimiser.zero_grad()
                loss = pinball_loss(net(history[batch], future[batch]), actual[batch], scale)
                loss.backward()
                optimiser.step()
                schedule.step()
            if valid is None:
                if verbose:
                    print(f"  epoch {epoch}/{epochs}")
                continue
            loss = self.pinball_mw(df, valid)
            losses.append(loss)
            if callback is not None:
                callback(epoch, loss)
            if verbose:
                print(f"  epoch {epoch}/{epochs}: loss on the recorded days {loss:.1f} MW (recorded only)")
        return losses

    def forecast(self, df, starts):
        """The 80 half hours from the cutoff for each window, in MW, as the model gives them (unsorted), computed in
        batches on the training device."""
        history, future, _ = self.tensors(df, starts)
        where = device()
        net = self.net.to(where)
        was_training = net.training
        net.eval()
        size = self.settings["batch_size"]
        failed = False
        try:
            with torch.no_grad():
                out = torch.cat([net(h.to(where), f.to(where)).cpu()
                                 for h, f in zip(history.split(size), future.split(size))])
        except torch.cuda.OutOfMemoryError:
            failed = True
        if failed:
            gc.collect()
            torch.cuda.empty_cache()
            raise CannotRun("doesn't fit in the GPU memory a worker has")
        net.train(was_training)
        return out.numpy()

    def pinball_mw(self, df, starts):
        from validation import pinball_mw

        actual = df["demand"].to_numpy()[starts[:, None] + np.arange(horizon)]
        return pinball_mw(actual, sort_quantiles(self.forecast(df, starts)[:, gap_steps:, :]), quantiles)

    def predict(self, df, starts):
        """Forecasts in MW for each forecast day, shape (days, 48, 3): the 10%, 50% and 90% quantiles of the 48 half
        hours of the forecast day, sorted by the step every model's forecasts go through."""
        out = self.forecast(df, starts)[:, gap_steps:, :]
        self.net.to("cpu")
        return sort_quantiles(out)

    def save(self, path, **extra):
        torch.save({"official": True, "settings": self.settings, "state": self.net.state_dict(),
                    "input_mean": self.input_mean.tolist(), "input_std": self.input_std.tolist(),
                    "best_epochs": self.best_epochs, **extra}, path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path)
        if not saved.get("official"):
            raise SystemExit(f"{path} is from the earlier PatchTST, not the official one: train it again")
        model = cls(**saved["settings"])
        model.input_mean = np.array(saved["input_mean"], dtype=np.float32)
        model.input_std = np.array(saved["input_std"], dtype=np.float32)
        model.best_epochs = saved["best_epochs"]
        model.net = PatchTST(len(model.input_mean), **{name: model.settings[name] for name in architecture})
        model.net.load_state_dict(saved["state"])
        model.net.eval()
        return model, saved


def chronos_forecast(df, starts, pipeline, context=2048):
    """Zero shot forecasts from a pretrained Chronos model given only past demand, cut off at the same time as the others."""
    demand = df["demand"].to_numpy(dtype=np.float32)
    out = []
    for chunk in np.array_split(starts, max(1, len(starts) // 64)):
        inputs = [torch.from_numpy(demand[max(0, s - gap_steps - context):s - gap_steps]) for s in chunk]
        predicted, _ = pipeline.predict_quantiles(inputs, prediction_length=gap_steps + horizon, quantile_levels=list(quantiles))
        out.append(predicted[:, gap_steps:, :].numpy())
    return np.concatenate(out)
