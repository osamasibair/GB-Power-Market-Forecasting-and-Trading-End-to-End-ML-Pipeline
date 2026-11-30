"""PatchTST, the published model (Nie et al., "A Time Series is Worth 64 Words", ICLR 2023), run from the authors' own
code, unchanged (src/patchtst_official, commit 204c21e), with their published settings and training loop, as every model
in this project is used at its published defaults. It gets only the two adaptations every model needs here:
- the 10%, 50% and 90% forecasts, trained with the pinball loss: the official head forecasts three values for each half
  hour instead of one (the official model forecasts one value, trained with the squared error)
- a fixed way to take the weather and calendar inputs, as the official model reads only past demand: each forecast half
  hour's inputs go through one hidden layer of 128 units (the official default d_model) with GELU (the official
  activation) to three values, added to the official model's three. Its size is fixed.
Like the official model, it forecasts every half hour after its history: the 80 from the 08:00 cutoff to the end of the
forecast day (forecast_windows.steps_ahead). It trains on all 80 and is scored, like every model, on the 48 of the
forecast day.

The settings are the authors' published settings for ETTm1 (PatchTST_supervised/scripts/PatchTST/ettm1.sh): a history
of 336 steps (7 days here), 3 layers, 16 heads, d_model 128, d_ff 256, dropout 0.2, patches of 16 with a stride of 8,
learning rate 1e-4, batches of 128, up to 100 epochs with early stopping after 20 without improvement. ETTm1 is the
published dataset closest to this one (one sub-hourly series of about two years).

The official training loop (PatchTST_supervised/exp/exp_main.py): Adam, the one-cycle learning rate stepped every batch
(pct_start 0.4), shuffled windows with the last incomplete batch dropped, no gradient clipping, and the demand scaled
once by the mean and spread of the training data (the official StandardScaler), with RevIN inside the model. Training
windows start every half hour, the official stride of 1.

Early stopping, as every model with early stopping in its published recipe gets it (fit_published): trained on the first
three quarters of the training days, stopped on the last quarter (the official ETTm1 split's share), then trained again
on all the training days for the epochs that run chose, so it learns from the same days as every other model and nothing
is chosen by looking at a year it's scored on."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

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
# the official settings at their published ETTm1 values (or the official defaults where the script doesn't set them)
official = {"fc_dropout": 0.2, "head_dropout": 0.0, "padding_patch": "end", "revin": 1, "affine": 0, "subtract_last": 0,
            "decomposition": 0, "kernel_size": 25, "individual": 0}
pct_start = 0.4
input_hidden = 128  # the input path's width: the official default d_model, fixed
defaults = {"patch_len": 16, "stride": 8, "d_model": 128, "heads": 16, "d_ff": 256, "layers": 3, "dropout": 0.2,
            "learning_rate": 1e-4, "batch_size": 128, "epochs": 100, "patience": 20, "weather": 1, "seed": 42}
architecture = ["patch_len", "stride", "d_model", "heads", "d_ff", "layers", "dropout"]


def device():
    """Where training runs: the PATCHTST_DEVICE environment variable (cpu, mps for a Mac's GPU, cuda for an Nvidia GPU),
    or cuda if there is one, otherwise cpu. Only the speed changes: the model is moved back to the CPU after training."""
    return torch.device(os.environ.get("PATCHTST_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))


class PatchTST(nn.Module):
    """The official PatchTST, forecasting the 10%, 50% and 90% quantiles of the 80 half hours after its history, plus
    the input path for the weather and calendar. Takes the history in MW and the inputs standardised, and returns MW."""

    def __init__(self, n_inputs, patch_len=16, stride=8, d_model=128, heads=16, d_ff=256, layers=3, dropout=0.2):
        super().__init__()
        configs = SimpleNamespace(enc_in=1, seq_len=history_steps, pred_len=steps_ahead * len(quantiles),
                                  e_layers=layers, n_heads=heads, d_model=d_model, d_ff=d_ff, dropout=dropout,
                                  patch_len=patch_len, stride=stride, **official)
        self.official = OfficialPatchTST(configs)
        self.inputs = nn.Sequential(nn.Linear(n_inputs, input_hidden), nn.GELU(), nn.Linear(input_hidden, len(quantiles)))
        # the demand's mean and spread in the training data, the one scale (the official StandardScaler)
        self.register_buffer("scale", torch.tensor([0.0, 1.0]))

    def forward(self, history, future):
        """history: (batch, 336) in MW; future: (batch, 80, inputs), standardised. Returns (batch, 80, 3) in MW: the
        official model's three values for each half hour plus the input path's, unsorted as the official outputs are
        (every model's forecasts are sorted by forecast_windows.sort_quantiles)."""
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

    def columns(self):
        return covariate_columns(bool(self.settings["weather"]))

    def tensors(self, df, starts, values=None):
        """For each window: the history in MW, the standardised inputs for the 80 half hours from the cutoff, and the
        actual demand for them. `values` replaces the weather inputs (src/day_ahead.py's window_values)."""
        history, future, actual = arrays(df, starts, history_steps, steps_ahead)
        if values is not None:
            from day_ahead import replace_covariates

            future = replace_covariates(future, starts, values, names)
        future = (future[..., self.columns()] - self.input_mean) / self.input_std
        return torch.from_numpy(history), torch.from_numpy(future.astype(np.float32)), torch.from_numpy(actual)

    def series(self, df):
        """The whole demand series in MW and the whole standardised input series, once each: training reads its windows
        straight from them (window), so the data takes a few MB however many windows there are."""
        inputs = (covariate_matrix(df)[:, self.columns()] - self.input_mean) / self.input_std
        return torch.from_numpy(df["demand"].to_numpy(dtype=np.float32)), torch.from_numpy(inputs.astype(np.float32))

    def window(self, starts, series):
        """The history, inputs and actual demand of the windows at `starts`, read from `series`: the same values as
        tensors(df, starts) gives."""
        demand, inputs = series
        back = torch.arange(-gap_steps - history_steps, -gap_steps, device=demand.device)
        ahead = torch.arange(horizon - steps_ahead, horizon, device=demand.device)
        starts = starts[:, None]
        return demand[starts + back], inputs[starts + ahead], demand[starts + ahead]

    def fit(self, df, starts, valid=None, stop_after=None, verbose=False):
        """Train on the windows at `starts` with the official training loop, its learning-rate schedule set for the
        `epochs` setting. With `valid` (windows held out of training), stop as the official early stopping does: after
        `patience` epochs without a lower loss on them, keeping the model from the epoch with the lowest. With
        `stop_after`, stop after that many epochs (the epochs an early-stopped run chose)."""
        s = self.settings
        steps_per_epoch = len(starts) // s["batch_size"]  # the last incomplete batch is dropped, as in the official loader
        if steps_per_epoch == 0:
            raise ValueError(f"{len(starts)} training windows, fewer than one batch of {s['batch_size']}")
        _, inputs, _ = arrays(df, starts, history_steps, steps_ahead)
        inputs = inputs[..., self.columns()].reshape(-1, len(self.columns()))
        # standardised as sklearn's StandardScaler does: an input that never changes in the training data is left unscaled
        spread = inputs.std(axis=0)
        self.input_mean, self.input_std = inputs.mean(axis=0), np.where(spread > 1e-8, spread, 1.0)
        demand = df["demand"].to_numpy(dtype=np.float64)[np.unique(np.asarray(starts)[:, None]
                                                                   + np.arange(-gap_steps, horizon))]

        torch.manual_seed(s["seed"])
        self.net = PatchTST(len(self.columns()), **{name: s[name] for name in architecture})
        self.net.scale.copy_(torch.tensor([demand.mean(), demand.std()]))
        where = device()
        net = self.net.to(where)
        series = tuple(t.to(where) for t in self.series(df))
        train = torch.from_numpy(np.asarray(starts)).to(where)
        valid = None if valid is None else torch.from_numpy(np.asarray(valid)).to(where)
        optimiser = torch.optim.Adam(net.parameters(), lr=s["learning_rate"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimiser, steps_per_epoch=steps_per_epoch,
                                                       pct_start=pct_start, epochs=s["epochs"], max_lr=s["learning_rate"])
        scale = net.scale[1]
        generator = torch.Generator().manual_seed(s["seed"])
        self.valid_losses, best, best_state, waited = [], float("inf"), None, 0
        last = stop_after or s["epochs"]
        for epoch in range(1, last + 1):
            net.train()
            order = torch.randperm(len(train), generator=generator)[:steps_per_epoch * s["batch_size"]].to(where)
            for batch in order.split(s["batch_size"]):
                optimiser.zero_grad()
                history, future, target = self.window(train[batch], series)
                loss = pinball_loss(net(history, future), target, scale)
                loss.backward()
                optimiser.step()
                schedule.step()
            if valid is None:
                if verbose:
                    print(f"  epoch {epoch}/{last}")
                continue
            loss = self.held_out_loss(valid, series)
            self.valid_losses.append(loss)
            if verbose:
                print(f"  epoch {epoch}: held-out loss {loss:.4f}")
            if loss < best:
                best, waited = loss, 0
                best_state = {name: value.detach().clone() for name, value in net.state_dict().items()}
            else:
                waited += 1
                if waited >= s["patience"]:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.best_epochs = int(np.argmin(self.valid_losses)) + 1 if self.valid_losses else last
        self.net = net.to("cpu").eval()
        return self

    def held_out_loss(self, valid, series):
        """The training loss on the held-out windows, the official early stopping's criterion."""
        net = self.net
        net.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in valid.split(self.settings["batch_size"]):
                history, future, target = self.window(batch, series)
                total += pinball_loss(net(history, future), target, net.scale[1]).item() * len(batch)
                count += len(batch)
        return total / count

    def predict(self, df, starts, values=None):
        """Forecasts in MW for each forecast day, shape (days, 48, 3): the 10%, 50% and 90% quantiles of the 48 half
        hours of the forecast day, sorted by the step every model's forecasts go through. `values` replaces the weather
        inputs with the weather known at each cutoff (src/day_ahead.py)."""
        history, future, _ = self.tensors(df, starts, values)
        where = device()
        net = self.net.to(where).eval()
        size = self.settings["batch_size"]
        with torch.no_grad():
            out = torch.cat([net(h.to(where), f.to(where)).cpu() for h, f in zip(history.split(size), future.split(size))])
        self.net = net.to("cpu")
        return sort_quantiles(out.numpy()[:, gap_steps:, :])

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


def fit_published(df, last, verbose=False, **settings):
    """PatchTST trained as published, on the training days before `last`: early stopping on the last quarter of them,
    then trained again on all of them, its schedule unchanged, stopping after the epochs the first run chose."""
    starts = training_windows(df.index, last)
    fit_part, valid = held_out(df.index, starts, last)
    first = PatchTSTForecaster(**settings).fit(df, fit_part, valid=valid, verbose=verbose)
    if verbose:
        print(f"  early stopping chose {first.best_epochs} epochs; training again on all {len(starts):,} windows")
    final = PatchTSTForecaster(**settings).fit(df, starts, stop_after=first.best_epochs, verbose=verbose)
    final.valid_losses = first.valid_losses
    return final


def chronos_forecast(df, starts, pipeline):
    """Zero shot forecasts from a pretrained Chronos model given only past demand, cut off at the same time as the
    others, reading as much history as the model's own default context length (2048 half hours for Chronos-Bolt)."""
    context = pipeline.model.config.chronos_config["context_length"]
    demand = df["demand"].to_numpy(dtype=np.float32)
    out = []
    for chunk in np.array_split(starts, max(1, len(starts) // 64)):
        inputs = [torch.from_numpy(demand[max(0, s - gap_steps - context):s - gap_steps]) for s in chunk]
        predicted, _ = pipeline.predict_quantiles(inputs, prediction_length=gap_steps + horizon, quantile_levels=list(quantiles))
        out.append(predicted[:, gap_steps:, :].numpy())
    return sort_quantiles(np.concatenate(out))
