"""The two validation years every choice is made on. Each year is forecast by a model trained only on the data before
it, and a choice's score is its average over the two years, so no choice rests on one year. The 80% ranges are still
calibrated on the second year alone (calibration_start in quantiles.py), the year closest to the test year, and the
test year (from split_date in train.py) is never used here."""
import numpy as np

from forecast_windows import day_windows, horizon

folds = [("2023-09-01", "2024-09-01"), ("2024-09-01", "2025-09-01")]


def fold_rows(df, start, end):
    """The rows of df forecast on the days of the validation year from start to end: every half hour of each forecast
    day, the same days every model is scored on."""
    starts = day_windows(df.index, start, end)
    return df.iloc[(starts[:, None] + np.arange(horizon)).ravel()]


def before(df, start):
    """The data a model scored on the validation year starting at start is trained on: from the first training day
    every model shares (forecast_windows.py) to the start of the year."""
    from forecast_windows import first_training_day

    return df[(df.index >= first_training_day) & (df.index < start)]


def pinball_mw(actual, predicted, quantiles):
    """The pinball loss in MW, averaged over the quantiles and every forecast half hour: the score every choice is made
    by, for every model. It isn't scaled by anything that depends on the model, such as the spread of the history it
    reads, so models and settings that read different amounts of history are scored on the same scale."""
    error = actual[..., None] - predicted
    q = np.asarray(quantiles)
    return float(np.maximum(q * error, (q - 1) * error).mean())


def best_so_far(values, checkpoints=(20, 40, 60, 80, 100)):
    """The best (lowest) loss among the first n trials, for each n in checkpoints the search has reached: how far the
    search was from its final best after fewer trials, to see how many trials it needs."""
    return [(n, min(values[:n])) for n in checkpoints if n <= len(values)]


def scale_step(value, steps):
    """`value` moved `steps` places along the 1-2-5 scale (... 0.1, 0.2, 0.5, 1, 2, 5 ...), up for positive steps and
    down for negative: the spacing of every range of numbers, both where it starts and when it's widened. A value
    between two marks (31, 0.3) counts its first step to the next mark."""
    marks = sorted(m * 10.0 ** k for k in range(-9, 10) for m in (1, 2, 5))
    if steps > 0:
        return [m for m in marks if m > value * (1 + 1e-9)][steps - 1]
    return [m for m in marks if m < value * (1 - 1e-9)][::-1][-steps - 1]


def starting_range(default, kind, low_limit=None, high_limit=None, steps=2, pair_high=None):
    """Where a setting's search range starts, the same rule for every model: `steps` (two) steps either side of its
    published default, in the setting's own spacing, stopping at its natural limits. `kind` is "doubling" for sizes that
    double (patch length, d_model, heads, batch size), "count" for whole numbers that go up in ones (layers, tree depth),
    or "number" for everything else (the 1-2-5 scale). A number whose default is 0 has no steps on that scale, so it
    runs from 0 to `pair_high`: the top the same setting gets in the other model of its pair (LightGBM's L2 takes
    XGBoost's). Returns (low, high)."""
    if kind == "number" and default == 0:
        if pair_high is None:
            raise ValueError("a default of 0 needs the top of the same setting in the other model of its pair")
        return 0.0, pair_high
    if kind == "doubling":
        low, high = default / 2 ** steps, default * 2 ** steps
    elif kind == "count":
        low, high = default - steps, default + steps
    else:
        low, high = scale_step(default, -steps), scale_step(default, steps)
    if low_limit is not None:
        low = max(low, low_limit)
    if high_limit is not None:
        high = min(high, high_limit)
    return low, high


def edge_settings(params, distributions, natural=None, margin=0.1):
    """The rule every model's search follows, applied the same way to each: the best settings `params` that lie in the
    outer `margin` (10%) of their search range, measured on the scale searched (log or linear), or at the first or last
    of a list of choices. Such a range is widened and that model's search rerun. `natural` gives the limits a setting
    can't go past, as {(setting, "low" or "high"): limit} (no dropout, a full sample of rows): an end already at its
    limit isn't flagged. `distributions` are optuna's, from a finished trial. Returns (setting, value, "low" or "high")
    for each setting at an edge.

    How far a flagged range is widened, the same for every model: a list of choices gets one more choice past the end
    that was picked, the next in its own spacing (patches of 48 → 96, a hidden size of 512 → 1024); a range of numbers
    goes to the next round number past that end on a 1-2-5 scale (... 0.1, 0.2, 0.5, 1, 2, 5 ...), or to the setting's
    natural limit if it has one (a learning rate of 0.003 → 0.005; XGBoost's learning rate → 1.0, its own limit). The
    amount is set from the range alone, before the rerun, and every widening is listed in the decision log."""
    import math

    natural = natural or {}
    out = []
    for name, d in distributions.items():
        value = params[name]
        if hasattr(d, "choices"):
            choices = list(d.choices)
            side = "low" if value == choices[0] else "high" if value == choices[-1] else None
            end = choices[0] if side == "low" else choices[-1]
        else:
            if getattr(d, "log", False):
                position = math.log(value / d.low) / math.log(d.high / d.low)
            else:
                position = (value - d.low) / (d.high - d.low)
            side = "low" if position < margin else "high" if position > 1 - margin else None
            end = d.low if side == "low" else d.high
        if side and natural.get((name, side)) != end:
            out.append((name, value, side))
    return out


def patchtst_years(df, settings, target="demand"):
    """Train PatchTST with settings once for each validation year, on the windows from the first training day to the
    year (forecast_windows.training_windows), for exactly its number of epochs (a setting, chosen by tuning like the
    boosting models' number of trees): nothing is chosen by looking at the year being scored. For each year: the pinball
    loss in MW on that year (the score every PatchTST choice is made by), the median forecast's MAPE, the number of
    epochs and the model's size. Raises patchtst.CannotRun for settings that can't run here."""
    from evaluate import metrics
    from forecast_windows import longest_history, training_windows
    from patchtst import PatchTSTForecaster, quantiles

    results = []
    for start, end in folds:
        days = day_windows(df.index, start, end)
        model = PatchTSTForecaster(**settings)
        train = training_windows(df.index, last=start, history=longest_history)
        model.fit(df, train, epochs=model.settings["epochs"])
        predicted = model.predict(df, days)
        actual = df[target].to_numpy()[days[:, None] + np.arange(horizon)]
        results.append({"loss": pinball_mw(actual, predicted, quantiles), "epochs": model.settings["epochs"],
                        "mape": float(metrics(actual.ravel(), predicted[..., 1].ravel())["mape"]),
                        "parameters": sum(p.numel() for p in model.net.parameters())})
        print(f"  validation year {start} to {end}: loss {results[-1]['loss']:.1f} MW, MAPE {results[-1]['mape']:.2f}%, "
              f"{model.settings['epochs']} epochs")
    return results