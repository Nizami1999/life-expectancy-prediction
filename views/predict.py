import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.i18n import compact, num, t, years
from src.model import TARGET, fill_gaps
from src.ui import INK, SERIES, get_data, get_metrics, get_model, label, show, style

data, metrics, model = fill_gaps(get_data()), get_metrics(), get_model()
features = metrics["features"]
SLIDERS = list(metrics["importance"])[:6]


def scale(name):
    """Return the slider step and number format that suit a factor."""
    highest = data[name].max()
    if highest > 10_000:
        return 100.0, "%.0f"
    return (1.0, "%.0f") if highest > 500 else (0.1, "%.1f")


st.title(t("Estimate life expectancy", "Yaşam beklentisini tahmin edin"))
st.write(
    t(
        "Start from a real country, then change the main factors to see how the model's estimate responds.",
        "Gerçek bir ülkeyle başlayın, ardından ana etkenleri değiştirerek modelin tahmininin nasıl değiştiğini görün.",
    )
)

left, right = st.columns([2, 1])
countries = sorted(data["Country"].unique())
first_year, last_year = int(data["Year"].min()), int(data["Year"].max())
st.session_state.setdefault("predict_country", "Hungary")
st.session_state.setdefault("predict_year", last_year)
country = left.selectbox(t("Country", "Ülke"), countries, key="predict_country")
year = right.select_slider(t("Starting year", "Başlangıç yılı"), range(first_year, last_year + 1), key="predict_year")

row = data[(data["Country"] == country) & (data["Year"] == year)].iloc[0]
values = row[features].astype(float)
filled = values.fillna(data[features].median())

controls, result = st.columns([1, 1], gap="large")
with controls:
    st.subheader(t("Main factors", "Ana etkenler"))
    # Keys include the starting point, so a new country resets the sliders.
    prefix = f"{country}-{year}-"
    if st.button(t("Reset", "Sıfırla"), icon=":material/restart_alt:"):
        for name in SLIDERS:
            st.session_state.pop(prefix + name, None)
    changed = values.copy()
    for name in SLIDERS:
        step, number = scale(name)
        low, high = float(data[name].min()), float(data[name].max())
        st.session_state.setdefault(prefix + name, float(filled[name]))
        value = st.slider(
            label(name), low, high, step=step,
            format=number, key=prefix + name,
            help=t(
                "Missing for this country, so it starts at the middle value of all data.",
                "Bu ülke için değer yok. Bu nedenle tüm verinin ortanca değeriyle başlar.",
            )
            if pd.isna(values[name]) else None,
        )
        # An untouched slider keeps the exact original value, including "missing".
        if not np.isclose(value, filled[name], atol=step / 2, rtol=0):
            changed[name] = value

before, after = model.predict(pd.DataFrame([values, changed]).astype(float)[features])
spread = metrics["typical_error"]["within_80_percent"]
with result:
    st.subheader(t("Model estimate", "Modelin tahmini"))
    st.metric(
        t("Life expectancy", "Yaşam beklentisi"), years(after),
        num(after - before, sign=True) + t(" from the starting point", " (başlangıca göre)") if abs(after - before) >= 0.05 else None,
    )
    low, high = num(after - spread), num(after + spread)
    st.write(t(f"Likely range: **{low} to {high} years**", f"Olası aralık: **{low} - {high} yıl**"))
    st.caption(
        t(
            f"For countries it had not seen, 8 in 10 of the model's estimates were within {num(spread)} years.",
            f"Modelin görmediği ülkelerde her 10 tahminden 8'inin hatası en fazla {num(spread)} yıldı.",
        )
    )
    st.write(
        t(f"Recorded value for {country} in {year}: ", f"Kayıtlı değer ({country}, {year}): ")
        + f"**{years(row[TARGET])}**"
    )
    st.caption(
        t(
            "The final model was trained on this country too, so a close match here is expected.",
            "Son model bu ülkeyle de eğitildi. Bu nedenle yakın bir sonuç beklenir.",
        )
    )

    factor = st.selectbox(
        t("Show the effect of", "Etkisini göster"), SLIDERS, format_func=label, key="predict_factor"
    )
    grid = np.linspace(data[factor].min(), data[factor].max(), 80)
    table = pd.DataFrame([changed] * len(grid)).astype(float)
    table[factor] = grid
    current = float(changed[factor] if pd.notna(changed[factor]) else filled[factor])
    estimates = model.predict(table[features])
    curve = go.Figure()
    curve.add_scatter(
        x=grid, y=estimates, mode="lines", line=dict(color=SERIES[0], width=2),
        hovertemplate="%{x:,.4~g}<br>%{y:.1f}" + t(" years", " yıl") + "<extra></extra>",
    )
    curve.add_scatter(
        x=[current], y=[after], mode="markers+text", text=[t("Now", "Şimdi")],
        textposition="top left" if estimates[-1] > estimates[0] else "top right",
        textfont=dict(color=INK), marker=dict(color=SERIES[0], size=12, line=dict(color="white", width=2)),
        hovertemplate="%{x:,.4~g}<br>%{y:.1f}" + t(" years", " yıl") + "<extra></extra>",
    )
    curve.update_xaxes(title=label(factor))
    curve.update_yaxes(title=t("Estimated years", "Tahmin (yıl)"))
    show(curve, height=300)

st.warning(
    t(
        "These estimates show patterns in past data, not cause and effect. Changing one factor in real life would "
        "not necessarily change life expectancy this way, and unusual combinations are less reliable.",
        "Bu tahminler geçmiş verilerdeki örüntüleri gösterir, neden-sonuç ilişkisini göstermez. Gerçek hayatta bir "
        "etkeni değiştirmek yaşam beklentisini aynı şekilde değiştirmeyebilir. Alışılmadık birleşimler daha az güvenilirdir.",
    ),
    icon=":material/warning:",
)
with st.expander(t("Values used for the other factors", "Diğer etkenler için kullanılan değerler")):
    others = [name for name in features if name not in SLIDERS]
    factor_column, value_column = t("Factor", "Etken"), t("Value", "Değer")
    table = pd.DataFrame({factor_column: [label(n) for n in others], value_column: [values[n] for n in others]})
    st.dataframe(style(table, {value_column: compact}), hide_index=True)
    st.caption(
        t(
            "Missing years use the country's nearest known values. If a country has none, the cell is empty and the "
            "model uses the middle value of all countries.",
            "Eksik yıllar için ülkenin en yakın bilinen değerleri kullanılır. Ülkenin hiç değeri yoksa hücre boştur ve "
            "model tüm ülkelerin ortanca değerini kullanır.",
        )
    )
