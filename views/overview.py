import plotly.graph_objects as go
import streamlit as st

from src.model import TARGET
from src.ui import BLUES, INCOME_COLORS, get_data, get_metrics, show

known, metrics = get_data(), get_metrics()
FIRST, LAST = int(known["Year"].min()), int(known["Year"].max())

st.title("Life expectancy around the world")
st.write("Explore 183 countries from 2000 to 2023, and see how well a model can estimate life expectancy.")

year = st.slider("Year", FIRST, LAST, LAST)
now = known[known["Year"] == year]
start = known.loc[known["Year"] == FIRST, TARGET].mean()
average = now[TARGET].mean()

tiles = st.columns(4)
tiles[0].metric(
    f"Country average, {year}", f"{average:.1f} years",
    None if year == FIRST else f"{average - start:+.1f} since {FIRST}",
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
        locations=now["ISO3"], z=now[TARGET], text=now["Country"], zmin=50, zmax=85,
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

st.subheader("Life expectancy by income group")
trend = known.groupby(["Year", "Income group"])[TARGET].mean().unstack()
lines = go.Figure()
for status, color in INCOME_COLORS.items():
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
show(lines, height=380, legend=True)
st.caption("Groups use the World Bank's current classification for every year.")

st.subheader("Main findings")
gap = trend["High income"] - trend["Low income"]
world_average = known.groupby("Year")[TARGET].mean()
st.markdown(
    f"""
- **Life expectancy rose, with a setback.** The country average went from {world_average[2000]:.1f} years in 2000 to
  {world_average[2019]:.1f} in 2019, fell to {world_average[2021]:.1f} in 2021 during the COVID-19 pandemic, and was
  {world_average[2023]:.1f} in 2023.
- **The gap narrowed.** High-income countries were ahead of low-income countries by {gap[2000]:.1f} years in 2000 and
  {gap[2023]:.1f} years in 2023.
- **Three factors matter most to the model:** {", ".join(list(metrics["importance"])[:3])}.
- **New countries are hard to estimate.** The model's average error is {metrics["test"]["mae"]:.1f} years for countries it
  has not seen.
"""
)
st.info(
    "Figures come from the World Health Organization, the World Bank and the UN Development Programme. Sharp drops often "
    "reflect real events, such as Haiti's 2010 earthquake.",
    icon=":material/info:",
)
