import plotly.graph_objects as go
import streamlit as st

from src.i18n import num, t, years
from src.model import TARGET
from src.ui import BLUES, INCOME_COLORS, get_data, get_metrics, label, short, show, style

known, metrics = get_data(), get_metrics()
FIRST, LAST = int(known["Year"].min()), int(known["Year"].max())

st.title(t("Life expectancy around the world", "Dünyada yaşam beklentisi"))
st.write(
    t(
        "Explore 183 countries from 2000 to 2023, and see how well a model can estimate life expectancy.",
        "183 ülkeyi 2000'den 2023'e kadar inceleyin ve bir modelin yaşam beklentisini ne kadar iyi tahmin ettiğini görün.",
    )
)

st.session_state.setdefault("overview_year", LAST)
year = st.slider(t("Year", "Yıl"), FIRST, LAST, key="overview_year")
now = known[known["Year"] == year]
start = known.loc[known["Year"] == FIRST, TARGET].mean()
average = now[TARGET].mean()

tiles = st.columns(4)
change = num(average - start, sign=True)
tiles[0].metric(
    t(f"Country average, {year}", f"Ülke ortalaması, {year}"), years(average),
    None if year == FIRST else t(f"{change} since {FIRST}", f"{change} ({FIRST} yılına göre)"),
    help=t("Each country counts equally, whatever its population.", "Nüfusu ne olursa olsun her ülke eşit sayılır."),
)
tiles[1].metric(
    t("Gap, highest to lowest", "En yüksek ve en düşük farkı"), years(now[TARGET].max() - now[TARGET].min())
)
tiles[2].metric(t("Countries with data", "Verisi olan ülkeler"), now["Country"].nunique())
tiles[3].metric(
    t("Model's average error", "Modelin ortalama hatası"), years(metrics["test"]["mae"]),
    help=t(
        f"Measured on {metrics['test']['countries']} countries the model had not seen.",
        f"Modelin daha önce görmediği {metrics['test']['countries']} ülkede ölçüldü.",
    ),
)

st.subheader(t(f"Life expectancy by country, {year}", f"Ülkelere göre yaşam beklentisi, {year}"))
world = go.Figure(
    go.Choropleth(
        locations=now["ISO3"], z=now[TARGET], text=now["Country"], zmin=50, zmax=85,
        colorscale=[[i / (len(BLUES) - 1), color] for i, color in enumerate(BLUES)],
        marker=dict(line=dict(color="white", width=0.5)),
        colorbar=dict(title=t("Years", "Yıl"), thickness=12, len=0.7, outlinewidth=0),
        hovertemplate="<b>%{text}</b><br>%{z:.1f}" + t(" years", " yıl") + "<extra></extra>",
    )
)
world.update_geos(
    projection_type="natural earth", showframe=False, showcoastlines=False, bgcolor="rgba(0,0,0,0)",
    showland=True, landcolor="#e7e7e7", showcountries=False, lataxis_range=[-58, 85],
)
show(world, height=480)
st.caption(
    t(
        "Gray areas have no data. Darker blue means a longer life expectancy.",
        "Gri alanlarda veri yoktur. Koyu mavi, daha uzun yaşam beklentisi demektir.",
    )
)

left, right = st.columns(2)
COUNTRY, YEARS = t("Country", "Ülke"), t("Years", "Yıl")
table = now[["Country", TARGET]].rename(columns={"Country": COUNTRY, TARGET: YEARS})
with left:
    st.subheader(t("Highest", "En yüksek"))
    st.dataframe(style(table.nlargest(10, YEARS), {YEARS: num}), hide_index=True)
with right:
    st.subheader(t("Lowest", "En düşük"))
    st.dataframe(style(table.nsmallest(10, YEARS), {YEARS: num}), hide_index=True)

st.subheader(t("Life expectancy by income group", "Gelir grubuna göre yaşam beklentisi"))
trend = known.groupby(["Year", "Income group"])[TARGET].mean().unstack()
lines = go.Figure()
for status, color in INCOME_COLORS.items():
    lines.add_scatter(
        x=trend.index, y=trend[status], name=label(status), mode="lines", line=dict(color=color, width=2),
        hovertemplate="%{y:.1f}" + t(" years", " yıl"),
    )
    lines.add_annotation(
        x=trend.index[-1], y=trend[status].iloc[-1], text=num(trend[status].iloc[-1]),
        showarrow=False, xanchor="left", xshift=6,
    )
lines.update_layout(hovermode="x unified")
lines.update_yaxes(title=t("Average life expectancy (years)", "Ortalama yaşam beklentisi (yıl)"))
show(lines, height=380, legend=True)
st.caption(
    t(
        "Groups use the World Bank's current classification for every year.",
        "Tüm yıllar için Dünya Bankası'nın güncel sınıflandırması kullanılır.",
    )
)

st.subheader(t("Main findings", "Ana bulgular"))
gap = trend["High income"] - trend["Low income"]
world_average = known.groupby("Year")[TARGET].mean()
a2000, a2019, a2021, a2023 = (num(world_average[y]) for y in (2000, 2019, 2021, 2023))
factors = ", ".join(short(name) for name in list(metrics["importance"])[:3])
error = num(metrics["test"]["mae"])
st.markdown(
    t(
        f"""
- **Life expectancy rose, with a setback.** The country average went from {a2000} years in 2000 to {a2019} in 2019,
  fell to {a2021} in 2021 during the COVID-19 pandemic, and was {a2023} in 2023.
- **The gap narrowed.** High-income countries were ahead of low-income countries by {num(gap[2000])} years in 2000 and
  {num(gap[2023])} years in 2023.
- **Three factors matter most to the model:** {factors}.
- **New countries are hard to estimate.** The model's average error is {error} years for countries it has not seen.
""",
        f"""
- **Yaşam beklentisi arttı, ancak bir dönem geriledi.** Ülke ortalaması 2000'de {a2000} yıldı ve 2019'da {a2019} yıla
  çıktı. COVID-19 salgını sırasında, 2021'de {a2021} yıla düştü. 2023'te ise {a2023} yıl oldu.
- **Fark azaldı.** Yüksek gelirli ülkeler ile düşük gelirli ülkeler arasındaki fark 2000'de {num(gap[2000])} yıl,
  2023'te {num(gap[2023])} yıldı.
- **Model için en önemli üç etken:** {factors}.
- **Yeni ülkeleri tahmin etmek zordur.** Modelin görmediği ülkelerdeki ortalama hatası {error} yıldır.
""",
    )
)
st.info(
    t(
        "Figures come from the World Health Organization, the World Bank and the UN Development Programme. Sharp drops "
        "often reflect real events, such as Haiti's 2010 earthquake.",
        "Veriler Dünya Sağlık Örgütü, Dünya Bankası ve BM Kalkınma Programı'ndan alınmıştır. Ani düşüşler çoğu zaman "
        "2010 Haiti depremi gibi gerçek olayları yansıtır.",
    ),
    icon=":material/info:",
)
