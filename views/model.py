from functools import partial

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.i18n import num, t, years
from src.model import TARGET
from src.ui import INK, MUTED, SERIES, get_metrics, get_predictions, label, short, show, style

metrics, predictions = get_metrics(), get_predictions()
test, models = metrics["test"], metrics["models"]
main_model = label(metrics["main_model"]).lower()

st.title(t("How good is the model?", "Model ne kadar iyi?"))
st.write(
    t(
        f"The main model is a **{main_model}**. It estimates life expectancy from living conditions and was tested on "
        f"{test['countries']} countries that were kept aside and never used to build or tune it.",
        f"Ana model bir **{main_model}** modelidir. Yaşam beklentisini yaşam koşullarından tahmin eder. Önceden ayrılan "
        f"ve modelin kurulmasında veya ayarlanmasında hiç kullanılmayan {test['countries']} ülkede test edilmiştir.",
    )
)
tiles = st.columns(3)
tiles[0].metric(t("Average error", "Ortalama hata"), years(test["mae"], 2))
tiles[1].metric(
    "R²", num(test["r2"], 3),
    help=t(
        "1 is perfect. 0 is no better than always guessing the average.",
        "1 kusursuzdur. 0 ise her zaman ortalamayı tahmin etmekten daha iyi değildir.",
    ),
)
per_country = test["rows"] // test["countries"]
tiles[2].metric(
    t("Test data", "Test verisi"), t(f"{test['rows']} rows", f"{test['rows']} satır"),
    help=t(f"{test['countries']} countries, {per_country} years each.", f"{test['countries']} ülke, her biri {per_country} yıl."),
)

st.subheader(t("Seen countries are easier than new ones", "Görülen ülkeler yeni ülkelerden daha kolaydır"))
st.write(
    t(
        "With a random split, the model has often seen other years of the same country, so the error looks smaller. "
        "Keeping whole countries apart is a fairer test.",
        "Satırlar rastgele bölündüğünde model çoğu zaman aynı ülkenin diğer yıllarını görmüştür. Bu nedenle hata daha "
        "küçük görünür. Ülkeleri bütün olarak ayırmak daha adil bir testtir.",
    )
)
names = sorted(models, key=lambda name: models[name]["unseen_countries"]["mae"])
bars = go.Figure()
for color, key, title in [
    (SERIES[0], "unseen_countries", t("Unseen countries", "Görülmemiş ülkeler")),
    (SERIES[1], "random_rows", t("Random rows", "Rastgele satırlar")),
]:
    errors = [models[name][key]["mae"] for name in names]
    bars.add_bar(
        x=[label(name) for name in names], y=errors, name=title, marker_color=color, width=0.2, text=[num(e, 2) for e in errors],
        textposition="outside", textfont=dict(color=INK), hovertemplate="%{x}<br>%{y:.2f}" + t(" years", " yıl") + "<extra>" + title + "</extra>",
    )
bars.update_layout(barmode="group", bargap=0.5)
bars.update_yaxes(title=t("Average error (years), lower is better", "Ortalama hata (yıl), düşük olan daha iyi"), range=[0, 9])
show(bars, height=380, legend=True)
columns = {
    ("unseen_countries", "r2"): t("R², unseen countries", "R², görülmemiş ülkeler"),
    ("unseen_countries", "mae"): t("Error, unseen countries", "Hata, görülmemiş ülkeler"),
    ("random_rows", "r2"): t("R², random rows", "R², rastgele satırlar"),
    ("random_rows", "mae"): t("Error, random rows", "Hata, rastgele satırlar"),
}
comparison = pd.DataFrame(
    [
        {"Model": label(name), **{title: models[name][split][score] for (split, score), title in columns.items()}}
        for name in names
    ]
)
decimals = {"r2": 3, "mae": 2}
st.dataframe(
    style(comparison, {title: partial(num, decimals=decimals[score]) for (_, score), title in columns.items()}),
    hide_index=True,
)
gap = models[names[2]]["unseen_countries"]["mae"] - models[names[0]]["unseen_countries"]["mae"]
st.caption(
    t(
        f"Averages over five folds of the {metrics['training']['countries']} training countries. "
        f"The top three models are only {num(gap, 2)} years apart, so there is no clear winner. "
        f"The app uses {main_model} because it is the method this project studies.",
        f"{metrics['training']['countries']} eğitim ülkesinin beş parçalı testinin ortalamaları. İlk üç model arasında "
        f"yalnızca {num(gap, 2)} yıl fark vardır, yani açık bir kazanan yoktur. Uygulama {main_model} modelini kullanır, "
        "çünkü bu projenin incelediği yöntem budur.",
    )
)

st.subheader(t("Why death rates are left out", "Ölüm oranları neden kullanılmıyor?"))
best = models[metrics["main_model"]]
st.write(
    t(
        "Life expectancy is calculated from death rates. Adding adult and under-five mortality makes the estimates look "
        "much better, but says little about why countries differ.",
        "Yaşam beklentisi, ölüm oranlarından hesaplanır. Yetişkin ve beş yaş altı ölümlerini eklemek tahminleri çok daha "
        "iyi gösterir, ancak ülkelerin neden farklı olduğu hakkında az şey söyler.",
    )
)
compare = st.columns(3)
compare[0].metric(
    t("Error, living conditions only", "Hata, yalnızca yaşam koşulları"), years(best["unseen_countries"]["mae"], 2)
)
compare[1].metric(
    t("Error with death rates added", "Hata, ölüm oranları eklenince"), years(best["with_death_rates"]["mae"], 2)
)
compare[2].metric(
    t("R² with death rates added", "R², ölüm oranları eklenince"), num(best["with_death_rates"]["r2"], 3)
)

left, right = st.columns(2, gap="large")
with left:
    st.subheader(t("Which factors matter most", "En önemli etkenler"))
    top = list(metrics["importance"].items())[:8][::-1]
    rank = go.Figure(
        go.Bar(
            x=[value for _, value in top], y=[short(name) for name, _ in top], orientation="h",
            marker_color=SERIES[0], width=0.6, text=[num(value, 2) for _, value in top], textposition="outside",
            textfont=dict(color=INK), cliponaxis=False, hovertemplate="%{y}<br>+%{x:.2f}" + t(" years", " yıl") + "<extra></extra>",
        )
    )
    rank.update_xaxes(title=t("Extra error (years)", "Ek hata (yıl)"), range=[0, 1.2 * top[-1][1]])
    show(rank, height=420)
    st.caption(
        t(
            "Shows how much the error grows when one factor's values are shuffled. "
            "Related factors share importance, which can make each one look weaker.",
            "Bir etkenin değerleri karıştırıldığında hatanın ne kadar arttığını gösterir. Birbiriyle ilişkili etkenler "
            "önemi paylaşır. Bu nedenle her biri olduğundan zayıf görünebilir.",
        )
    )
with right:
    st.subheader(t("Estimated and recorded values", "Tahmin edilen ve kayıtlı değerler"))
    points = go.Figure()
    points.add_scatter(
        x=predictions[TARGET], y=predictions["Predicted"], mode="markers",
        text=predictions["Country"] + ", " + predictions["Year"].astype(str),
        marker=dict(color=SERIES[0], size=8, opacity=0.35),
        hovertemplate="<b>%{text}</b><br>"
        + t("Recorded %{x:.1f}<br>Estimated %{y:.1f}", "Kayıtlı %{x:.1f}<br>Tahmin %{y:.1f}") + "<extra></extra>",
    )
    points.add_scatter(x=[25, 88], y=[25, 88], mode="lines", line=dict(color=MUTED, width=1.5, dash="dash"), hoverinfo="skip")
    points.add_annotation(x=82, y=86, text=t("Perfect estimate", "Kusursuz tahmin"), showarrow=False, xanchor="right", font=dict(color=MUTED))
    points.update_xaxes(title=t("Recorded life expectancy (years)", "Kayıtlı yaşam beklentisi (yıl)"), range=[24, 90])
    points.update_yaxes(title=t("Estimated (years)", "Tahmin (yıl)"), range=[24, 90])
    show(points, height=420)
    st.caption(
        t(
            "Each estimate comes from a model that had not seen that country.",
            "Her tahmin, o ülkeyi görmemiş bir modelden gelir.",
        )
    )

st.subheader(t("Largest errors", "En büyük hatalar"))
worst = predictions.assign(Error=predictions["Predicted"] - predictions[TARGET])
worst = worst.reindex(worst["Error"].abs().sort_values(ascending=False).index).head(10)
worst = worst[["Country", "Year", TARGET, "Predicted", "Error"]]
worst.columns = [
    t("Country", "Ülke"), t("Year", "Yıl"), t("Life expectancy", "Yaşam beklentisi"),
    t("Predicted", "Tahmin"), t("Error", "Hata"),
]
real, estimate, difference = worst.columns[2:]
st.dataframe(
    style(worst, {real: num, estimate: num, difference: partial(num, sign=True)}), hide_index=True
)
st.caption(
    t(
        "Many are sudden losses of life that living conditions cannot show, such as conflicts and Haiti's 2010 "
        "earthquake. Eswatini has the highest HIV rate in the data, and the model underestimates its effect there.",
        "Birçoğu, çatışmalar ve 2010 Haiti depremi gibi yaşam koşullarının gösteremediği ani can kayıplarıdır. Verideki "
        "en yüksek HIV oranı Esvatini'dedir (Eswatini) ve model bunun etkisini olduğundan düşük tahmin eder.",
    )
)
