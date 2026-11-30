"""Which differences between the models are real: three tests on each model's daily test-year errors (one loss per day,
since neighbouring half hours move together), with the weather known at each cutoff (src/day_ahead.py) when it's there:
- Diebold-Mariano: is one model's error really lower than another's? On the daily mean absolute error (MW) and the daily
  pinball loss of the 10/50/90% forecasts, with a Newey-West variance over 7 days of lags and the Harvey, Leybourne and
  Newbold small-sample correction (a Student t with n - 1 degrees of freedom). The pairs are fixed in advance (every
  model against production LightGBM, and the best model against the second best) and corrected together (Holm).
- Stationary block bootstrap (Politis and Romano): a 95% interval for each model's MAPE minus LightGBM's, resampling
  stretches of days (7 days on average) 10,000 times, so the weekly pattern is kept.
- Model confidence set (Hansen, Lunde and Nason): the models not significantly worse than the best at the 10% level, on
  the daily mean absolute error, which handles comparing many models at once (arch's MCS, max statistic).
    python src/significance.py
Saves significance_pairs, significance_bootstrap and significance_mcs."""
import numpy as np
import pandas as pd
from scipy import stats

from forecast_windows import horizon

quantile_levels = (0.1, 0.5, 0.9)
lags = 7  # days of lags in the Newey-West variance
block = 7  # the stationary bootstrap's average block length, in days
reps = 10_000
mcs_size = 0.10
seed = 42


def daily_losses(table, models):
    """Each model's daily mean absolute error (MW) and daily pinball loss (MW), one row per test day."""
    actual = table["actual"].to_numpy().reshape(-1, horizon)
    absolute, pinball = {}, {}
    for model in models:
        middle = table[model].to_numpy().reshape(-1, horizon)
        absolute[model] = np.abs(actual - middle).mean(axis=1)
        quantiles = [table[f"{model}_low"], table[model], table[f"{model}_high"]]
        losses = [np.maximum(q * (actual - f.to_numpy().reshape(-1, horizon)), (q - 1) * (actual - f.to_numpy().reshape(-1, horizon)))
                  for q, f in zip(quantile_levels, quantiles)]
        pinball[model] = np.mean(losses, axis=0).mean(axis=1)
    days = table.index[::horizon]
    return pd.DataFrame(absolute, index=days), pd.DataFrame(pinball, index=days)


def newey_west(d, lags=lags):
    """The long-run variance of the mean of `d` (Bartlett weights)."""
    d = np.asarray(d, dtype=np.float64) - np.mean(d)
    n = len(d)
    variance = d @ d / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (d[lag:] @ d[:-lag]) / n
    return variance / n


def diebold_mariano(loss_a, loss_b, horizon_days=1):
    """The Diebold-Mariano statistic for loss_a minus loss_b, with the Harvey-Leybourne-Newbold correction, and its
    two-sided p-value from a Student t with n - 1 degrees of freedom. Negative: a's loss is lower."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n, h = len(d), horizon_days
    statistic = np.mean(d) / np.sqrt(newey_west(d))
    statistic *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(statistic), float(2 * stats.t.sf(abs(statistic), df=n - 1))


def holm(p_values):
    """Holm's step-down adjustment of a list of p-values (controls the chance of any false positive)."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def pairs(models, absolute, reference="lightgbm"):
    """The pairs fixed in advance: every model against `reference`, and the best model against the second best."""
    out = [(m, reference) for m in models if m != reference]
    best, second = absolute[models].mean().sort_values().index[:2]
    if (best, second) not in out and (second, best) not in out:
        out.append((best, second))
    return out


def pair_tests(models, absolute, pinball, reference="lightgbm"):
    rows = []
    for a, b in pairs(models, absolute, reference):
        for name, losses in (("absolute error", absolute), ("pinball", pinball)):
            statistic, p = diebold_mariano(losses[a], losses[b])
            rows.append({"model": a, "against": b, "loss": name, "mean_difference_mw": float((losses[a] - losses[b]).mean()),
                         "dm": statistic, "p": p})
    table = pd.DataFrame(rows)
    for name in table["loss"].unique():
        part = table["loss"] == name
        table.loc[part, "p_holm"] = holm(table.loc[part, "p"])
    return table


def mape_difference_intervals(table, models, reference="lightgbm"):
    """For each model, its test MAPE minus `reference`'s with a 95% stationary-bootstrap interval over days."""
    from arch.bootstrap import StationaryBootstrap

    actual = table["actual"].to_numpy().reshape(-1, horizon)
    daily = pd.DataFrame({m: (np.abs(table[m].to_numpy().reshape(-1, horizon) - actual) / actual).sum(axis=1)
                          for m in models})  # per day: the sum of the half hours' percentage errors
    rows = []
    for model in models:
        if model == reference:
            continue
        d = (daily[model] - daily[reference]).to_numpy() / horizon * 100  # each day's mean percentage-point difference
        bootstrap = StationaryBootstrap(block, d, seed=seed)
        draws = np.array([data[0][0].mean() for data in bootstrap.bootstrap(reps)])
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append({"model": model, "against": reference, "mape_difference": float(d.mean()),
                     "low_95": float(low), "high_95": float(high)})
    return pd.DataFrame(rows)


def confidence_set(absolute):
    """The model confidence set at the 10% level on the daily mean absolute error."""
    from arch.bootstrap import MCS

    mcs = MCS(absolute, size=mcs_size, reps=reps, block_size=block, method="max", bootstrap="stationary", seed=seed)
    mcs.compute()
    out = mcs.pvalues.rename(columns={"Pvalue": "p"}).rename_axis("model").reset_index()
    out["in_set"] = out["model"].isin(mcs.included)
    return out


if __name__ == "__main__":
    from comparison import column
    from db import load_table, save_table
    from ensemble import candidates

    table = load_table("transformer_forecasts")
    weather = "day_ahead" if "lightgbm_dayahead" in table else "archive"
    keys = [column(m, weather) for m in [*candidates, "blend"]]
    models = [k for k in keys if all(f"{k}{part}" in table for part in ("", "_low", "_high"))]
    reference = column("lightgbm", weather)
    print(f"{len(models)} models, {len(table) // horizon} test days, {weather} weather")
    absolute, pinball = daily_losses(table, models)

    tests = pair_tests(models, absolute, pinball, reference)
    print("\nDiebold-Mariano (negative: the first model's loss is lower), Holm-adjusted p-values:")
    print(tests.round(4).to_string(index=False))
    intervals = mape_difference_intervals(table, models, reference)
    print(f"\nMAPE minus {reference}'s, with 95% stationary-bootstrap intervals (points):")
    print(intervals.round(3).to_string(index=False))
    mcs = confidence_set(absolute)
    print(f"\nmodel confidence set at {mcs_size:.0%} (daily mean absolute error):")
    print(mcs.round(4).to_string(index=False))

    save_table(tests, "significance_pairs")
    save_table(intervals, "significance_bootstrap")
    save_table(mcs, "significance_mcs")
    print("\nsaved significance_pairs, significance_bootstrap and significance_mcs")
