import plotly.graph_objects as go
import streamlit as st

from src.model import TARGET
from src.ui import BLUES, SERIES, get_data, get_metrics, show

data, metrics = get_data(), get_metrics()
known = data.dropna(subset=[TARGET])

st.title("Life expectancy around the world")
st.write("Explore 193 countries from 2000 to 2015, and see how well a model can estimate life expectancy.")

year = st.slider("Year", 2000, 2015, 2015)
now = known[known["Year"] == year]
start = known.loc[known["Year"] == 2000, TARGET].mean()
average = now[TARGET].mean()

tiles = st.columns(4)
tiles[0].metric(
    f"Country average, {year}", f"{average:.1f} years",
    None if year == 2000 else f"{average - start:+.1f} since 2000",
    help="Each country counts equally, whatever its population.",
)
tiles[1].metric("Gap, highest to lowest", f"{now[TARGET].max() - now[TARGET].min():.1f} years")
tiles[2].metric("Countries with data", now["Country"].nunique())
tiles[3].metric(
    "Model's average error", f"{metrics['test']['mae']:.1f} years",
    help=f"Measured on {metrics['test']['countries']} countries the model had not seen.",
)

st.subheader(f"Life expectancy by country, {year}")
world = go.Figure(
    go.Choropleth(
        locations=now["ISO3"], z=now[TARGET], text=now["Country"], zmin=45, zmax=85,
        colorscale=[[i / (len(BLUES) - 1), color] for i, color in enumerate(BLUES)],
        marker=dict(line=dict(color="white", width=0.5)),
        colorbar=dict(title="Years", thickness=12, len=0.7, outlinewidth=0),
        hovertemplate="<b>%{text}</b><br>%{z:.1f} years<extra></extra>",
    )
)
world.update_geos(
    projection_type="natural earth", showframe=False, showcoastlines=False, bgcolor="rgba(0,0,0,0)",
    showland=True, landcolor="#e7e7e7", showcountries=False, lataxis_range=[-58, 85],
)
show(world, height=480)
st.caption("Gray areas have no data. Darker blue means a longer life expectancy.")

left, right = st.columns(2)
table = now[["Country", TARGET]].rename(columns={TARGET: "Years"})
column = {"Years": st.column_config.NumberColumn(format="%.1f")}
with left:
    st.subheader("Highest")
    st.dataframe(table.nlargest(10, "Years"), hide_index=True, column_config=column)
with right:
    st.subheader("Lowest")
    st.dataframe(table.nsmallest(10, "Years"), hide_index=True, column_config=column)

st.subheader("The gap between country groups")
trend = known.groupby(["Year", "Status"])[TARGET].mean().unstack()
lines = go.Figure()
for color, status in zip(SERIES, ["Developed", "Developing"]):
    lines.add_scatter(
        x=trend.index, y=trend[status], name=status, mode="lines", line=dict(color=color, width=2),
        hovertemplate="%{y:.1f} years",
    )
    lines.add_annotation(
        x=trend.index[-1], y=trend[status].iloc[-1], text=f"{trend[status].iloc[-1]:.1f}",
        showarrow=False, xanchor="left", xshift=6,
    )
lines.update_layout(hovermode="x unified")
lines.update_yaxes(title="Average life expectancy (years)")
show(lines, height=340, legend=True)

st.subheader("Main findings")
best = metrics["models"][metrics["best_model"]]
first, last = trend.iloc[0], trend.iloc[-1]
st.markdown(
    f"""
- **The gap narrowed a little.** Developed countries were ahead by {first.Developed - first.Developing:.1f} years
  in 2000 and {last.Developed - last.Developing:.1f} years in 2015.
- **Three factors matter most to the model:** {", ".join(list(metrics["importance"])[:3])}.
- **New countries are harder.** The average error is {best["unseen_countries"]["mae"]:.1f} years for countries the
  model has not seen, against {best["random_rows"]["mae"]:.1f} when it has seen other years of the same country.
"""
)
st.info(
    "Some source values look wrong. For example, Italy is listed at 89 years in 2004, a jump of 9 years, and "
    "France and Canada are labelled as developing. The data is shown as published.",
    icon=":material/info:",
)
