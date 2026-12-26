import plotly.graph_objects as go
import streamlit as st

from src.model import TARGET
from src.ui import INK, MUTED, SERIES, get_metrics, get_predictions, label, show

metrics, predictions = get_metrics(), get_predictions()
test, models = metrics["test"], metrics["models"]

st.title("How good is the model?")
st.write(
    f"The main model is a **{metrics['main_model'].lower()}**. It estimates life expectancy from "
    f"living conditions and was tested on {test['countries']} countries "
    "that were kept aside and never used to build or tune it."
)
tiles = st.columns(3)
tiles[0].metric("Average error", f"{test['mae']:.2f} years")
tiles[1].metric("R²", f"{test['r2']:.3f}", help="1 is perfect. 0 is no better than always guessing the average.")
tiles[2].metric("Test data", f"{test['rows']} rows", help=f"{test['countries']} countries, up to 16 years each.")

st.subheader("Seen countries are easier than new ones")
st.write(
    "With a random split, the model has often seen other years of the same country, so the error looks smaller. "
    "Keeping whole countries apart is a fairer test."
)
names = sorted(models, key=lambda name: models[name]["unseen_countries"]["mae"])
bars = go.Figure()
for color, key, title in [(SERIES[0], "unseen_countries", "Unseen countries"), (SERIES[1], "random_rows", "Random rows")]:
    errors = [models[name][key]["mae"] for name in names]
    bars.add_bar(
        x=names, y=errors, name=title, marker_color=color, width=0.2, text=[f"{e:.2f}" for e in errors],
        textposition="outside", textfont=dict(color=INK), hovertemplate="%{x}<br>%{y:.2f} years<extra>" + title + "</extra>",
    )
bars.update_layout(barmode="group", bargap=0.5)
bars.update_yaxes(title="Average error (years), lower is better", range=[0, 9])
show(bars, height=380, legend=True)
st.dataframe(
    [
        {
            "Model": name,
            "R², unseen countries": models[name]["unseen_countries"]["r2"],
            "Error, unseen countries": models[name]["unseen_countries"]["mae"],
            "R², random rows": models[name]["random_rows"]["r2"],
            "Error, random rows": models[name]["random_rows"]["mae"],
        }
        for name in names
    ],
    hide_index=True,
    column_config={
        f"{kind}, {split}": st.column_config.NumberColumn(format="%.3f" if kind == "R²" else "%.2f")
        for kind in ("R²", "Error") for split in ("unseen countries", "random rows")
    },
)
gap = models[names[2]]["unseen_countries"]["mae"] - models[names[0]]["unseen_countries"]["mae"]
st.caption(
    f"Averages over five folds of the {metrics['training']['countries']} training countries. "
    f"The top three models are only {gap:.2f} years apart, so there is no clear winner. "
    f"The app uses {metrics['main_model'].lower()} because it is the method this project studies."
)

st.subheader("Why death rates are left out")
best = models[metrics["main_model"]]
st.write(
    "Life expectancy is calculated from death rates. Adding adult and under-five mortality makes the estimates look "
    "much better, but says little about why countries differ."
)
compare = st.columns(3)
compare[0].metric("Error, living conditions only", f"{best['unseen_countries']['mae']:.2f} years")
compare[1].metric("Error with death rates added", f"{best['with_death_rates']['mae']:.2f} years")
compare[2].metric("R² with death rates added", f"{best['with_death_rates']['r2']:.3f}")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Which factors matter most")
    top = list(metrics["importance"].items())[:8][::-1]
    rank = go.Figure(
        go.Bar(
            x=[value for _, value in top], y=[label(name).split(" (")[0] for name, _ in top], orientation="h",
            marker_color=SERIES[0], width=0.6, text=[f"{value:.2f}" for _, value in top], textposition="outside",
            textfont=dict(color=INK), cliponaxis=False, hovertemplate="%{y}<br>+%{x:.2f} years<extra></extra>",
        )
    )
    rank.update_xaxes(title="Extra error (years)", range=[0, 1.2 * top[-1][1]])
    show(rank, height=420)
    st.caption(
        "Shows how much the error grows when one factor's values are shuffled. "
        "Related factors share importance, which can make each one look weaker."
    )
with right:
    st.subheader("Estimated and recorded values")
    points = go.Figure()
    points.add_scatter(
        x=predictions[TARGET], y=predictions["Predicted"], mode="markers",
        text=predictions["Country"] + ", " + predictions["Year"].astype(str),
        marker=dict(color=SERIES[0], size=8, opacity=0.35),
        hovertemplate="<b>%{text}</b><br>Recorded %{x:.1f}<br>Estimated %{y:.1f}<extra></extra>",
    )
    points.add_scatter(x=[25, 88], y=[25, 88], mode="lines", line=dict(color=MUTED, width=1.5, dash="dash"), hoverinfo="skip")
    points.add_annotation(x=82, y=86, text="Perfect estimate", showarrow=False, xanchor="right", font=dict(color=MUTED))
    points.update_xaxes(title="Recorded life expectancy (years)", range=[24, 90])
    points.update_yaxes(title="Estimated (years)", range=[24, 90])
    show(points, height=420)
    st.caption("Each estimate comes from a model that had not seen that country.")

st.subheader("Largest errors")
worst = predictions.assign(Error=predictions["Predicted"] - predictions[TARGET])
worst = worst.reindex(worst["Error"].abs().sort_values(ascending=False).index).head(10)
st.dataframe(
    worst[["Country", "Year", TARGET, "Predicted", "Error"]], hide_index=True,
    column_config={
        "Year": st.column_config.NumberColumn(format="%d"),
        **{c: st.column_config.NumberColumn(format="%.1f") for c in (TARGET, "Predicted")},
        "Error": st.column_config.NumberColumn(format="%+.1f"),
    },
)
st.caption(
    "Many are sudden losses of life that living conditions cannot show, such as conflicts and Haiti's 2010 earthquake. "
    "Eswatini has the highest HIV rate in the data, and the model underestimates its effect there."
)
