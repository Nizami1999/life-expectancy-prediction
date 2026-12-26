import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.model import TARGET, fill_gaps
from src.ui import INK, SERIES, get_data, get_metrics, get_model, label, show

data, metrics, model = fill_gaps(get_data()), get_metrics(), get_model()
features = metrics["features"]
SLIDERS = list(metrics["importance"])[:6]


def scale(name):
    """Return the slider step and number format that suit a factor."""
    highest = data[name].max()
    if highest > 10_000:
        return 100.0, "%.0f"
    return (1.0, "%.0f") if highest > 500 else (0.1, "%.1f")


st.title("Estimate life expectancy")
st.write("Start from a real country, then change the main factors to see how the model's estimate responds.")

left, right = st.columns([2, 1])
countries = sorted(data["Country"].unique())
country = left.selectbox("Country", countries, index=countries.index("Hungary"))
year = right.select_slider("Starting year", range(int(data["Year"].min()), int(data["Year"].max()) + 1), value=int(data["Year"].max()))

row = data[(data["Country"] == country) & (data["Year"] == year)].iloc[0]
values = row[features].astype(float)
filled = values.fillna(data[features].median())

controls, result = st.columns([1, 1], gap="large")
with controls:
    st.subheader("Main factors")
    # Keys include the starting point, so a new country resets the sliders.
    prefix = f"{country}-{year}-"
    if st.button("Reset", icon=":material/restart_alt:"):
        for name in SLIDERS:
            st.session_state.pop(prefix + name, None)
    changed = values.copy()
    for name in SLIDERS:
        step, number = scale(name)
        low, high = float(data[name].min()), float(data[name].max())
        value = st.slider(
            label(name), low, high, float(filled[name]), step=step,
            format=number, key=prefix + name,
            help="Missing for this country, so it starts at the middle value of all data."
            if pd.isna(values[name]) else None,
        )
        # An untouched slider keeps the exact original value, including "missing".
        if not np.isclose(value, filled[name], atol=step / 2, rtol=0):
            changed[name] = value

before, after = model.predict(pd.DataFrame([values, changed]).astype(float)[features])
spread = metrics["typical_error"]["within_80_percent"]
with result:
    st.subheader("Model estimate")
    st.metric(
        "Life expectancy", f"{after:.1f} years",
        f"{after - before:+.1f} from the starting point" if abs(after - before) >= 0.05 else None,
    )
    st.write(f"Likely range: **{after - spread:.1f} to {after + spread:.1f} years**")
    st.caption(f"For countries it had not seen, 8 in 10 of the model's estimates were within {spread:.1f} years.")
    st.write(f"Recorded value for {country} in {year}: **{row[TARGET]:.1f} years**")
    st.caption("The final model was trained on this country too, so a close match here is expected.")

    factor = st.selectbox("Show the effect of", SLIDERS, format_func=label)
    grid = np.linspace(data[factor].min(), data[factor].max(), 80)
    table = pd.DataFrame([changed] * len(grid)).astype(float)
    table[factor] = grid
    current = float(changed[factor] if pd.notna(changed[factor]) else filled[factor])
    estimates = model.predict(table[features])
    curve = go.Figure()
    curve.add_scatter(
        x=grid, y=estimates, mode="lines", line=dict(color=SERIES[0], width=2),
        hovertemplate="%{x:,.4~g}<br>%{y:.1f} years<extra></extra>",
    )
    curve.add_scatter(
        x=[current], y=[after], mode="markers+text", text=["Now"],
        textposition="top left" if estimates[-1] > estimates[0] else "top right",
        textfont=dict(color=INK), marker=dict(color=SERIES[0], size=12, line=dict(color="white", width=2)),
        hovertemplate="%{x:,.4~g}<br>%{y:.1f} years<extra></extra>",
    )
    curve.update_xaxes(title=label(factor))
    curve.update_yaxes(title="Estimated years")
    show(curve, height=300)

st.warning(
    "These estimates show patterns in past data, not cause and effect. Changing one factor in real life would "
    "not necessarily change life expectancy this way, and unusual combinations are less reliable.",
    icon=":material/warning:",
)
with st.expander("Values used for the other factors"):
    others = [name for name in features if name not in SLIDERS]
    st.dataframe(
        pd.DataFrame({"Factor": [label(n) for n in others], "Value": [values[n] for n in others]}), hide_index=True
    )
    st.caption("Missing years use the country's nearest known values. If a country has none, the cell is empty and the model uses the middle value of all countries.")
