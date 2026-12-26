import plotly.graph_objects as go
import streamlit as st

from src.model import DEATH_RATES, TARGET
from src.ui import INCOME_COLORS, SERIES, get_data, get_metrics, label, show

data, features = get_data(), get_metrics()["features"] + DEATH_RATES
FIRST, LAST = int(data["Year"].min()), int(data["Year"].max())

st.title("Explore the data")
countries_tab, factors_tab = st.tabs(["Compare countries", "Compare factors"])

with countries_tab:
    left, right = st.columns([2, 1])
    chosen = left.multiselect(
        "Countries (up to 5)", sorted(data["Country"].unique()),
        default=["Hungary", "Türkiye", "Japan", "Nigeria"], max_selections=5,
    )
    measure = right.selectbox("Measure", [TARGET] + features, format_func=label)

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
        st.caption("Gaps mean the value is missing. Sudden drops in life expectancy often reflect disasters, conflicts or COVID-19.")
        with st.expander("Show as a table"):
            rows = data[data["Country"].isin(chosen)]
            st.dataframe(rows.pivot(index="Year", columns="Country", values=measure)[chosen])
    else:
        st.info("Choose at least one country.")

with factors_tab:
    left, right = st.columns([2, 1])
    factor = left.selectbox("Factor", features, index=features.index("Expected schooling"), format_func=label)
    year = right.select_slider("Year", range(FIRST, LAST + 1), value=LAST, key="factor_year")
    rows = data[data["Year"] == year].dropna(subset=[factor, TARGET])

    # These cover several orders of magnitude, so a log axis is easier to read.
    log = factor in ("GDP", "Population", "HIV")
    shown = rows[rows[factor] > 0] if log else rows

    if len(shown) < 3:
        st.info("There is too little data for this factor and year. Try another year.")
    else:
        points = go.Figure()
        for status, color in INCOME_COLORS.items():
            group = shown[shown["Income group"] == status]
            points.add_scatter(
                x=group[factor], y=group[TARGET], text=group["Country"], name=status, mode="markers",
                marker=dict(color=color, size=10, line=dict(color="white", width=1.5)),
                hovertemplate="<b>%{text}</b><br>%{x:,.4~g}<br>%{y:.1f} years<extra></extra>",
            )
        points.update_xaxes(title=label(factor) + (", log scale" if log else ""), type="log" if log else "linear")
        points.update_yaxes(title=label(TARGET))
        show(points, height=460, legend=True)

        strength = rows[factor].corr(rows[TARGET], method="spearman")
        st.metric(
            "Rank correlation with life expectancy", f"{strength:+.2f}",
            help="Spearman correlation: -1 or +1 is the strongest link, 0 means no link.",
        )
        hidden = len(rows) - len(shown)
        st.caption(
            f"{len(shown)} countries shown."
            + (f" {hidden} with a value of zero cannot appear on a log scale." if hidden else "")
            + " A link between two measures does not mean that one causes the other."
        )
        with st.expander("Show as a table"):
            st.dataframe(rows[["Country", "Income group", factor, TARGET]], hide_index=True)
