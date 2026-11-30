"""The benchmark that matters in practice: NESO's own day-ahead national demand forecast, which the system operator
publishes each morning for the next day (its "Day Ahead Half Hourly Demand Forecast Performance" dataset, from April
2021). Every model is compared with it on the same test-year half hours, against the same actual demand the models are
scored on (Elexon's initial national demand outturn), with the same daily Diebold-Mariano test as src/significance.py.

NESO publishes at about 08:45 the day before, 45 minutes after this project's 08:00 cutoff, so it has slightly more
information than the models; the publish times are checked and reported. Its forecast has no range, so only the middle
forecasts are compared.
    python src/neso.py                      # fetch, align and compare
    python src/neso.py --file neso.csv      # from a file downloaded from the NESO data portal"""
import argparse

import numpy as np
import pandas as pd

from forecast_windows import horizon

datapackage = "https://api.neso.energy/api/3/action/datapackage_show?id=day-ahead-half-hourly-demand-forecast-performance"


def download():
    """The dataset's CSV, found from its data package (the NESO data portal's API)."""
    from io import StringIO

    from ingest import session

    response = session.get(datapackage, timeout=60)
    response.raise_for_status()
    paths = [r.get("path", "") for r in response.json()["result"]["resources"]]
    csv = next((p for p in paths if p.lower().endswith(".csv")), None)
    if csv is None:
        raise SystemExit(f"no CSV in {datapackage}: download it from the NESO data portal and pass --file")
    data = session.get(csv, timeout=120)
    data.raise_for_status()
    return pd.read_csv(StringIO(data.text))


def align(raw):
    """NESO's forecasts indexed by the UTC start of each half hour, like the features table: from the settlement date
    and period (period 1 starts at UK midnight, and clock-change days have 46 or 50), with when each was published."""
    local_midnight = pd.to_datetime(raw["Date"]).dt.tz_localize("Europe/London")
    start = local_midnight.dt.tz_convert("UTC") + pd.to_timedelta((raw["Settlement_Period"] - 1) * 30, unit="min")
    published = pd.to_datetime(raw["Publish_Datetime"], utc=True)
    out = pd.DataFrame({"neso": raw["Demand_Forecast"].to_numpy(np.float64), "published": published.dt.tz_localize(None).to_numpy()},
                       index=pd.DatetimeIndex(start.dt.tz_localize(None), name="timestamp"))
    return out[~out.index.duplicated(keep="last")].sort_index()


def compare(table, neso, models):
    """Each model's MAPE and NESO's on the test days NESO forecast in full, with the daily Diebold-Mariano test of
    each model against NESO (negative: the model's error is lower)."""
    from significance import diebold_mariano, holm

    forecast = neso["neso"].reindex(table.index).to_numpy().reshape(-1, horizon)
    complete = ~np.isnan(forecast).any(axis=1)
    actual = table["actual"].to_numpy().reshape(-1, horizon)[complete]
    forecast = forecast[complete]

    def daily(prediction):
        return np.abs(actual - prediction).mean(axis=1)

    rows = [{"model": "neso", "mape": float(np.mean(np.abs(actual - forecast) / actual) * 100),
             "mae": float(np.abs(actual - forecast).mean()), "dm": np.nan, "p": np.nan}]
    for model in models:
        prediction = table[model].to_numpy().reshape(-1, horizon)[complete]
        statistic, p = diebold_mariano(daily(prediction), daily(forecast))
        rows.append({"model": model, "mape": float(np.mean(np.abs(actual - prediction) / actual) * 100),
                     "mae": float(np.abs(actual - prediction).mean()), "dm": statistic, "p": p})
    out = pd.DataFrame(rows)
    out.loc[out["model"] != "neso", "p_holm"] = holm(out.loc[out["model"] != "neso", "p"])
    return out, int(complete.sum()), int((~complete).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", help="the dataset's CSV, downloaded from the NESO data portal")
    args = parser.parse_args()

    from comparison import column
    from db import load_table, save_table
    from ensemble import candidates

    neso = align(pd.read_csv(args.file) if args.file else download())
    table = load_table("transformer_forecasts")
    weather = "day_ahead" if "lightgbm_dayahead" in table else "archive"
    models = [k for k in (column(m, weather) for m in [*candidates, "blend"]) if k in table]
    result, days, skipped = compare(table, neso, models)
    published = neso["published"].reindex(table.index[::horizon]).dropna()  # each test day's first half hour (UTC)
    late = published.to_numpy() > (published.index - pd.Timedelta(hours=16)).to_numpy()  # after 08:00 the day before
    print(f"{days} test days compared ({skipped} skipped: NESO's forecast incomplete), {weather} weather")
    print(f"NESO published after this project's 08:00 cutoff on {int(late.sum())} of {len(published)} days")
    print(result.round(4).to_string(index=False))
    save_table(neso[["neso"]], "neso_forecast")
    save_table(result, "neso_benchmark")
    print("saved neso_forecast and neso_benchmark")
