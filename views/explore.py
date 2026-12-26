import plotly.graph_objects as go
import streamlit as st

from src.i18n import compact, num, t
from src.model import DEATH_RATES, TARGET
from src.ui import INCOME_COLORS, SERIES, get_data, get_metrics, label, show, style

data, features = get_data(), get_metrics()["features"] + DEATH_RATES
FIRST, LAST = int(data["Year"].min()), int(data["Year"].max())

st.session_state.setdefault("explore_countries", ["Hungary", "Türkiye", "Japan", "Nigeria"])
st.session_state.setdefault("explore_measure", TARGET)
st.session_state.setdefault("explore_factor", "Expected schooling")
st.session_state.setdefault("explore_year", LAST)

st.title(t("Explore the data", "Veriyi keşfedin"))
countries_tab, factors_tab = st.tabs(
    [t("Compare countries", "Ülkeleri karşılaştır"), t("Compare factors", "Etkenleri karşılaştır")]
)

with countries_tab:
    left, right = st.columns([2, 1])
    chosen = left.multiselect(
        t("Countries (up to 5)", "Ülkeler (en fazla 5)"), sorted(data["Country"].unique()),
        max_selections=5, key="explore_countries", placeholder=t("Choose countries", "Ülke seçin"),
    )
    measure = right.selectbox(
        t("Measure", "Ölçüt"), [TARGET] + features, format_func=label, key="explore_measure"
    )

    # Each country keeps its color while others are added or removed.
    slots = {c: s for c, s in st.session_state.get("color_slots", {}).items() if c in chosen}
    for country in chosen:
        if country not in slots:
            slots[country] = min(set(range(len(SERIES))) - set(slots.values()))
    st.session_state["color_slots"] = slots

    if chosen:
        lines = go.Figure()
        for country in chosen:
            rows = data[data["Country"] == country].sort_values("Year")
            lines.add_scatter(
                x=rows["Year"], y=rows[measure], name=country, mode="lines+markers",
                line=dict(color=SERIES[slots[country]], width=2), marker=dict(size=8, line=dict(color="white", width=2)),
                hovertemplate="%{y:,.4~g}",
            )
        lines.update_layout(hovermode="x unified")
        lines.update_yaxes(title=label(measure))
        lines.update_xaxes(range=[FIRST - 0.5, LAST + 0.5])
        show(lines, legend=True)
        st.caption(
            t(
                "Gaps mean the value is missing. Sudden drops in life expectancy often reflect disasters, conflicts or "
                "COVID-19.",
                "Boşluklar, değerin eksik olduğunu gösterir. Yaşam beklentisindeki ani düşüşler çoğu zaman afetleri, "
                "çatışmaları veya COVID-19'u yansıtır.",
            )
        )
        with st.expander(t("Show as a table", "Tablo olarak göster")):
            rows = data[data["Country"].isin(chosen)]
            table = rows.pivot(index="Year", columns="Country", values=measure)[chosen]
            st.dataframe(style(table.rename_axis(index=t("Year", "Yıl"), columns=None), compact))
    else:
        st.info(t("Choose at least one country.", "En az bir ülke seçin."))

with factors_tab:
    left, right = st.columns([2, 1])
    factor = left.selectbox(t("Factor", "Etken"), features, format_func=label, key="explore_factor")
    year = right.select_slider(t("Year", "Yıl"), range(FIRST, LAST + 1), key="explore_year")
    rows = data[data["Year"] == year].dropna(subset=[factor, TARGET])

    # These cover several orders of magnitude, so a log axis is easier to read.
    log = factor in ("GDP", "Population", "HIV")
    shown = rows[rows[factor] > 0] if log else rows

    if len(shown) < 3:
        st.info(
            t(
                "There is too little data for this factor and year. Try another year.",
                "Bu etken ve yıl için yeterli veri yok. Başka bir yıl deneyin.",
            )
        )
    else:
        points = go.Figure()
        for status, color in INCOME_COLORS.items():
            group = shown[shown["Income group"] == status]
            points.add_scatter(
                x=group[factor], y=group[TARGET], text=group["Country"], name=label(status), mode="markers",
                marker=dict(color=color, size=10, line=dict(color="white", width=1.5)),
                hovertemplate="<b>%{text}</b><br>%{x:,.4~g}<br>%{y:.1f}" + t(" years", " yıl") + "<extra></extra>",
            )
        points.update_xaxes(
            title=label(factor) + (t(", log scale", ", logaritmik ölçek") if log else ""), type="log" if log else "linear"
        )
        points.update_yaxes(title=label(TARGET))
        show(points, height=460, legend=True)

        strength = rows[factor].corr(rows[TARGET], method="spearman")
        st.metric(
            t("Rank correlation with life expectancy", "Yaşam beklentisi ile sıra korelasyonu"),
            num(strength, 2, sign=True),
            help=t(
                "Spearman correlation: -1 or +1 is the strongest link, 0 means no link.",
                "Spearman korelasyonu: -1 veya +1 en güçlü ilişkiyi, 0 ise ilişki olmadığını gösterir.",
            ),
        )
        hidden = len(rows) - len(shown)
        notes = [t(f"{len(shown)} countries shown.", f"{len(shown)} ülke gösteriliyor.")]
        if hidden:
            notes.append(
                t(
                    f"{hidden} with a value of zero cannot appear on a log scale.",
                    f"Değeri sıfır olan {hidden} ülke logaritmik ölçekte gösterilemez.",
                )
            )
        notes.append(
            t(
                "A link between two measures does not mean that one causes the other.",
                "İki ölçüt arasındaki ilişki, birinin diğerine neden olduğu anlamına gelmez.",
            )
        )
        st.caption(" ".join(notes))
        with st.expander(t("Show as a table", "Tablo olarak göster")):
            table = rows[["Country", "Income group", factor, TARGET]].assign(
                **{"Income group": rows["Income group"].map(label)}
            )
            table.columns = [t("Country", "Ülke"), t("Income group", "Gelir grubu"), label(factor), label(TARGET)]
            st.dataframe(style(table, {label(factor): compact, label(TARGET): num}), hide_index=True)
