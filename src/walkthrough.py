"""Save what this project's own PatchTST (src/own_patchtst.py: the official PatchTST with a cross attention head) does
inside for every test day, for the dashboard's "Inside the Transformer" page: the week of demand it reads, how RevIN
rescales that week, and how much each of tomorrow's 48 half hours attends to each of the patches of the week through
the cross attention head. It's the tuned version (experiments/tuning/tune_patchtst.py: its settings chosen on the four
quarters before the calibration year, the head fixed by design).
The deployed dashboard has no PyTorch, so this is worked out once here, from seed 42's model trained before the test
year, and saved:
- transformer_inputs: one row per test day, with the week of demand it read and the RevIN mean, spread and weights
- transformer_attention: one row per forecast half hour, with its attention over the patches (adding up to 1)
- docs/own_patchtst_influence.png: which past half hours each of tomorrow's forecasts depends on most
Run after the tuning's --import, with its saved own_patchtst_tuned_seed42.pt put in models/:
    python src/walkthrough.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from forecast_windows import gap_steps, history_steps, horizon, seeds

model_path = Path("models") / f"own_patchtst_tuned_seed{seeds[0]}.pt"
influence_path = Path("docs") / "own_patchtst_influence.png"


def walkthrough(model, df, starts):
    """The inputs and the cross attention of `model` (src/own_patchtst.py) for the forecast days starting at `starts`.
    The official model scales the week once by the training data's mean and spread, then its RevIN (without learned
    weights) by the week's own: together, the week's own mean and spread in MW, which are what is saved."""
    net = model.net
    if not hasattr(net, "attention"):
        raise SystemExit("the walkthrough needs the own PatchTST with the cross attention head (src/own_patchtst.py)")
    history, future, _ = model.tensors(df, starts)
    revin = net.official.model.revin_layer
    scale_mean, scale_std = (float(v) for v in net.scale)
    net.keep_attention = True
    weights, means, stds = [], [], []
    with torch.no_grad():
        for h, f in zip(history.split(256), future.split(256)):
            net(h, f)
            weights.append(net.attention[:, gap_steps:, :])  # the forecast day's 48 half hours, averaged over the heads
            means.append(scale_mean + scale_std * revin.mean[:, 0, 0])
            stds.append(scale_std * revin.stdev[:, 0, 0])
    net.keep_attention = False
    weights = torch.cat(weights).numpy()

    day_start = df.index[starts]
    inputs = pd.DataFrame(history.numpy(), index=pd.Index(day_start, name="timestamp"),
                          columns=[f"d{i:03d}" for i in range(history_steps)])
    inputs.insert(0, "history_start", df.index[starts - gap_steps - history_steps])
    inputs.insert(1, "mean", torch.cat(means).numpy())
    inputs.insert(2, "std", torch.cat(stds).numpy())
    inputs.insert(3, "revin_weight", 1.0)  # the official RevIN has no learned weights (affine off)
    inputs.insert(4, "revin_bias", 0.0)
    inputs.insert(5, "patch_len", model.settings["patch_len"])
    inputs.insert(6, "stride", model.settings["stride"])

    times = df.index[(np.asarray(starts)[:, None] + np.arange(horizon)).ravel()]
    attention = pd.DataFrame(weights.reshape(-1, weights.shape[-1]), index=pd.Index(times, name="timestamp"),
                             columns=[f"p{i:02d}" for i in range(weights.shape[-1])])
    return inputs, attention


if __name__ == "__main__":
    from db import load_table, save_table
    from forecast_windows import day_windows
    from own_patchtst import PatchTSTForecaster
    from plot_patchtst import influence, influence_plot

    if not model_path.exists():
        raise SystemExit(f"{model_path} not found: put the model experiments/tuning/tune_patchtst.py --from-file saved "
                         "in models/")
    model, saved = PatchTSTForecaster.load(model_path)
    df = load_table("features")
    starts = day_windows(df.index, saved["split_date"])
    inputs, attention = walkthrough(model, df, starts)
    save_table(inputs, "transformer_inputs")
    save_table(attention, "transformer_attention")
    print(f"saved transformer_inputs ({len(inputs)} days) and transformer_attention ({len(attention)} half hours, "
          f"{attention.shape[1]} patches)")
    influence_path.parent.mkdir(exist_ok=True)
    influence_plot(influence(df, model, starts), influence_path)
    print(f"saved {influence_path}")
