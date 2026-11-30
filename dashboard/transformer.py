"""Gradient boosting vs deep learning page: LightGBM against PatchTST, Chronos Bolt and Chronos 2, and their blends, over the test year."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from db import load_table
from ensemble import score, weights

alt.data_transformers.disable_max_rows()
names = {
    "baseline": "Same time last week",
    "chronos": "Chronos (pretrained, zero shot)",
    "chronos2": "Chronos-2 (zero shot, demand only)",
    "chronos2_covariates": "Chronos-2 (zero shot, with weather)",
    "chronos2_finetuned": "Chronos-2 (fine tuned, with weather)",
    "patchtst": "PatchTST (official, trained from scratch)",
    "ridge": "Ridge regression baseline (linear, same features as LightGBM)",
    "lightgbm": "LightGBM",
    "tide": "TiDE (trained from scratch)",
    "blend": "Best blend (chosen on the calibration year)",
}
colours = {"Actual": "#888780", "LightGBM": "#eb6834", "PatchTST": "#2a78d6",
           "Chronos-2 fine tuned": "#7f56d9", "Best blend": "#1baf7a", "Ensemble": "#e87ba4"}


def load_optional(name):
    try:
        return load_table(name)
    except ValueError:
        return None


def chosen_blend():
    """The final blend's shares, as src/ensemble.py chose them on the calibration year (models with a share only)."""
    table = load_optional("ensemble_best")
    if table is None:
        return {}
    return {row.model: round(float(row.weight), 2) for row in table.itertuples() if row.weight > 0}


best_blend = chosen_blend()
blend_names = {model: names.get(model, model).split(" (")[0] for model in best_blend}


def scores(forecasts):
    actual = forecasts["actual"]
    rows = []
    for key, label in names.items():
        if key not in forecasts:
            continue
        error = forecasts[key] - actual
        row = {"Model": label, "MAE (MW)": error.abs().mean(), "RMSE (MW)": (error ** 2).mean() ** 0.5,
               "MAPE (%)": (error.abs() / actual).mean() * 100}
        if f"{key}_low" in forecasts:
            low, high = forecasts[f"{key}_low"], forecasts[f"{key}_high"]
            row["In 80% range (%)"] = ((actual >= low) & (actual <= high)).mean() * 100
            row["Average width (MW)"] = (high - low).mean()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("Model").sort_values("MAPE (%)", ascending=False)
    return table.round({"MAE (MW)": 0, "RMSE (MW)": 0, "MAPE (%)": 2, "In 80% range (%)": 1, "Average width (MW)": 0})

def add_best_blend(forecasts, calibration):
    """Add the final blend to the test year forecasts, with its 80% range recalibrated on the calibration year like the other models, so it matches src/ensemble.py."""
    if "blend" in forecasts:
        return forecasts  # saved by src/ensemble.py
    if not best_blend or calibration is None or any(m not in forecasts or m not in calibration for m in best_blend):
        return forecasts
    def mix(frame, part):
        return sum(weight * frame[f"{model}{part}"] for model, weight in best_blend.items())
    low, high = mix(calibration, "_low"), mix(calibration, "_high")
    adjustment = float(np.quantile(np.maximum(low - calibration["actual"], calibration["actual"] - high), 0.8))
    return forecasts.assign(blend=mix(forecasts, ""), blend_low=mix(forecasts, "_low") - adjustment,
                            blend_high=mix(forecasts, "_high") + adjustment)

def week_chart(week, chosen):
    data = week.rename_axis("time").reset_index()
    band = alt.Chart(data).mark_area(opacity=0.35, color=colours["PatchTST"]).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%a %d %b", tickCount="day")),
        y=alt.Y("patchtst_low:Q", title="Demand (MW)", scale=alt.Scale(zero=False)), y2="patchtst_high:Q")
    columns = {key: name for key, name in {"actual": "Actual", "lightgbm": "LightGBM", "patchtst": "PatchTST",
               "chronos2_finetuned": "Chronos-2 fine tuned", "blend": "Best blend",
               "ensemble": "Ensemble"}.items() if key in data and (name == "Actual" or name in chosen)}
    lines = data.melt("time", list(columns), var_name="model", value_name="demand")
    lines["model"] = lines["model"].map(columns)
    shown = [name for name in colours if name in set(lines["model"])]
    line = alt.Chart(lines).mark_line(strokeWidth=1.8).encode(
        x="time:T", y="demand:Q",
        color=alt.Color("model:N", title=None, sort=shown,
                        scale=alt.Scale(domain=shown, range=[colours[name] for name in shown])),
        tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), "model:N", alt.Tooltip("demand:Q", format=",.0f")])
    chart = band + line if "PatchTST" in chosen else line
    return chart.properties(height=420)

def rebalance(moved):
    """Share what the moved slider leaves between the others in their current ratio, so the shares always add up to 100%."""
    others = [model for model in best_blend if model != moved]
    if not others:
        st.session_state[f"share_{moved}"] = 1.0
        return
    left = round(1 - st.session_state[f"share_{moved}"], 2)
    current = [st.session_state[f"share_{model}"] for model in others]
    total = sum(current)
    shares = [left / len(others) if total == 0 else left * share / total for share in current]
    rounded = [round(round(share / 0.05) * 0.05, 2) for share in shares[:-1]]
    for model, share in zip(others, [*rounded, round(left - sum(rounded), 2)]):
        st.session_state[f"share_{model}"] = share


def reset_shares():
    st.session_state.update({f"share_{model}": weight for model, weight in best_blend.items()})


def share_table(calibration, forecasts, model, shares):
    """The error for every share of `model`, with the other two models sharing the rest in their current ratio."""
    others = {m: s for m, s in shares if m != model}
    total = sum(others.values())
    rows = []
    for weight in weights:
        mix = {model: weight, **{m: (1 - weight) * (s / total if total else 0.5) for m, s in others.items()}}
        rows.append({"weight": weight, **score(calibration, forecasts, {m: w for m, w in mix.items() if w > 0.0001})})
    return pd.DataFrame(rows).set_index("weight")


def weight_chart(table, weight, name, label):
    data = table.reset_index().melt("weight", ["calibration_mape", "test_mape"], var_name="year", value_name="mape")
    data["year"] = data["year"].map({"calibration_mape": "Calibration year", "test_mape": "Test year"})
    lines = alt.Chart(data).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("weight:Q", title=label, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("mape:Q", title="MAPE (%)", scale=alt.Scale(zero=False)),
        color=alt.Color("year:N", title=None, scale=alt.Scale(range=["#888780", colours["Ensemble"]]), legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("weight:Q", title=f"{name} share", format=".0%"), "year:N", alt.Tooltip("mape:Q", title="MAPE", format=".2f")])
    slider_rule = alt.Chart(pd.DataFrame({"weight": [weight]})).mark_rule(color=colours["Ensemble"], strokeWidth=2).encode(x="weight:Q")
    return (lines + slider_rule).properties(height=300)


def month_chart(forecasts):
    """The test MAPE in each month for the slider blend, the best blend and the main models."""
    lines = {"ensemble": "Ensemble", "blend": "Best blend", "chronos2_finetuned": "Chronos-2 fine tuned",
             "lightgbm": "LightGBM", "patchtst": "PatchTST"}
    lines = {key: name for key, name in lines.items() if key in forecasts}
    actual = forecasts["actual"]
    errors = pd.DataFrame({name: (forecasts[key] - actual).abs() / actual * 100 for key, name in lines.items()})
    data = errors.groupby(errors.index.to_period("M")).mean()
    data = data.set_axis(data.index.to_timestamp()).rename_axis("month").reset_index().melt("month", var_name="model", value_name="mape")
    shown = list(lines.values())
    return alt.Chart(data).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y", tickCount="month")),
        y=alt.Y("mape:Q", title="MAPE (%)", scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", title=None, sort=shown, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=shown, range=[colours[name] for name in shown])),
        tooltip=[alt.Tooltip("month:T", format="%B %Y"), "model:N", alt.Tooltip("mape:Q", title="MAPE", format=".2f")],
    ).properties(height=300)


def influence_chart(influence):
    data = influence.assign(start=-influence["hours_before_midnight"], end=-influence["hours_before_midnight"] + 0.5)
    blues = alt.Scale(scheme="blues")
    return alt.Chart(data).mark_rect(strokeWidth=1).encode(
        x=alt.X("start:Q", title="Hours before tomorrow's midnight", scale=alt.Scale(domain=[-184, -16], nice=False),
                axis=alt.Axis(values=list(range(-168, 0, 24)), labelExpr="-datum.value")),
        x2="end:Q",
        y=alt.Y("forecast_time:O", title="Forecast time tomorrow", axis=alt.Axis(values=[f"{h:02d}:00" for h in range(0, 24, 3)])),
        color=alt.Color("influence:Q", title="MW per MW", scale=blues),
        stroke=alt.Stroke("influence:Q", scale=blues, legend=None),
        tooltip=["forecast_time:O", alt.Tooltip("hours_before_midnight:Q", title="hours before midnight"),
                 alt.Tooltip("influence:Q", format=".4f")],
    ).properties(height=380)


st.title("Gradient Boosting vs Deep Learning")
st.caption("Every model at its published defaults, with no tuning, so the comparison is about the models alone: LightGBM (gradient boosting), ridge regression (linear), PatchTST and TiDE (the authors' official code, trained from scratch on this data), Chronos-Bolt and Chronos-2 (Amazon's pretrained models, used without training) and Chronos-2 fine tuned on this data. Every model that learns from the data trains on the same days with three random seeds averaged, sees demand up to 08:00 the day before plus tomorrow's weather and calendar (except the demand only versions), gets the same conformal calibration, and is scored on the same test days (1 September 2025 to 31 August 2026, clock change days skipped).")

forecasts = load_optional("transformer_forecasts")
if forecasts is None:
    st.info("No transformer results yet. Run src/train_patchtst.py to create them.")
    st.stop()
calibration = load_optional("transformer_calibration")
forecasts = add_best_blend(forecasts, calibration)
forecasts = forecasts.set_axis(forecasts.index.tz_localize("UTC").tz_convert("Europe/London").tz_localize(None))

st.dataframe(scores(forecasts))
if "blend" in forecasts:
    actual = forecasts["actual"]
    def mape(key):
        return ((forecasts[key] - actual).abs() / actual).mean() * 100
    def width(key):
        return (forecasts[f"{key}_high"] - forecasts[f"{key}_low"]).mean()
    covered = ((actual >= forecasts["blend_low"]) & (actual <= forecasts["blend_high"])).mean() * 100
    left, middle, right = st.columns(3)
    left.metric("Best blend: test MAPE", f"{mape('blend'):.2f}%", f"{mape('blend') - mape('lightgbm'):+.2f} vs LightGBM", delta_color="inverse")
    middle.metric("In 80% range", f"{covered:.1f}%", "target 80%", delta_color="off")
    right.metric("Average range width", f"{width('blend'):,.0f} MW", f"{width('blend') - width('lightgbm'):+,.0f} MW vs LightGBM", delta_color="inverse")
st.caption("Lower error is better, and a well calibrated 80% range contains about 80% of actual values. The best blend is the weighted average of the models with the lowest calibration-year error, scored once on the test year.")

if "blend" in forecasts and best_blend:
    st.subheader("Blending the models")
    for model, name in blend_names.items():
        st.session_state.setdefault(f"share_{model}", best_blend[model])
        st.slider(f"Share of {name} in the blend", 0.0, 1.0, step=0.05, key=f"share_{model}", on_change=rebalance, args=(model,))
    st.button("Reset to the best blend", on_click=reset_shares)
    shares = {model: round(st.session_state[f"share_{model}"], 2) for model in best_blend}
    row = score(calibration, forecasts, {m: w for m, w in shares.items() if w > 0})
    lightgbm_row = score(calibration, forecasts, {"lightgbm": 1.0})
    forecasts["ensemble"] = sum(weight * forecasts[model] for model, weight in shares.items())
    left, middle, right = st.columns(3)
    left.metric("Test MAPE", f"{row['test_mape']:.2f}%", f"{row['test_mape'] - lightgbm_row['test_mape']:+.2f} vs LightGBM", delta_color="inverse")
    middle.metric("In 80% range", f"{row['test_coverage']:.1f}%", "target 80%", delta_color="off")
    right.metric("Average range width", f"{row['test_width']:,.0f} MW", f"{row['test_width'] - lightgbm_row['test_width']:+,.0f} MW vs LightGBM", delta_color="inverse")
    moved = max(best_blend, key=best_blend.get)  # the model with the largest share
    table = st.cache_data(share_table)(calibration, forecasts, moved, tuple(shares.items()))
    label = ", ".join(f"{shares[model]:.0%} {name}" for model, name in blend_names.items())
    st.altair_chart(weight_chart(table, shares[moved], blend_names[moved], label), width="stretch")
    chosen_label = ", ".join(f"{share:.0%} {blend_names[model]}" for model, share in best_blend.items())
    st.caption(f"The shares always add up to 100%: moving one slider shares the rest between the others in their current ratio. The chart moves the share of {blend_names[moved]} from 0% to 100%, with the others sharing the rest in their current ratio. The defaults are the best blend, chosen on the calibration year ({chosen_label}) and scored once on the test year. The test-year line is shown for transparency: choosing the weights from it would be cheating. Each blend's 80% range is recalibrated on the calibration year.")

first, last = forecasts.index.min().date(), forecasts.index.max().date()
default = min(max(pd.Timestamp("2026-01-05").date(), first), last)
start = st.date_input("Week starting", value=default, min_value=first, max_value=last)
week = forecasts.loc[pd.Timestamp(start):pd.Timestamp(start) + pd.Timedelta(days=7) - pd.Timedelta(minutes=30)]
available = [name for key, name in [("blend", "Best blend"), ("chronos2_finetuned", "Chronos-2 fine tuned"), ("lightgbm", "LightGBM"),
             ("patchtst", "PatchTST"), ("ensemble", "Ensemble")] if key in forecasts]
chosen = st.multiselect("Models to show", available, default=[name for name in ("Best blend", "LightGBM") if name in available])
st.altair_chart(week_chart(week, chosen), width="stretch")
st.caption("Forecasts against actual demand (the PatchTST 80% range is shaded when PatchTST is shown). Pick any week in the test year: the models often make different mistakes, which is why blending them beats each of them alone. Ensemble is the blend picked with the sliders above.")

if "ensemble" in forecasts:
    st.subheader("Error by month")
    st.altair_chart(month_chart(forecasts), width="stretch")
    st.caption("The test-year error in each month for the blend picked with the sliders above (Ensemble), the best blend, and LightGBM, PatchTST and fine tuned Chronos-2 on their own. The pink and green lines overlap until the sliders are moved away from the best blend.")

influence = load_optional("transformer_influence")
if influence is not None:
    st.subheader("What the transformer looks at")
    st.altair_chart(influence_chart(influence), width="stretch")
    st.caption("How many MW each of PatchTST's forecasts for tomorrow moves per MW change in each past half-hour, averaged over every test day (the gradient of the forecast, seed 42).")

training = load_optional("transformer_training")
if training is not None:
    st.subheader("Training")
    st.line_chart(training.rename_axis("epoch").rename(columns={"loss": "held-out loss"}), x_label="Epoch", y_label="Loss")
    st.caption(f"PatchTST (seed 42): the loss on the held-out last quarter of the training days after each pass over the rest, as its published recipe stops early. The best epoch ({int(training['loss'].idxmin())}) was kept, and the model then trained again on all the training days for that many epochs.")