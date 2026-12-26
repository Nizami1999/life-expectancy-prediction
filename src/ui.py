"""Shared data loading, labels and chart style for the app pages."""

import json

import joblib
import pandas as pd
import streamlit as st

from src.i18n import t
from src.model import MODEL_DIR, TARGET, load_data

# Color-blind-safe series colors, used in this order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

# World Bank income groups, from light to dark blue.
INCOME_COLORS = {
    "Low income": "#84b9f3",
    "Lower middle income": "#338ced",
    "Upper middle income": "#1b64be",
    "High income": "#0e3d7e",
}

# Every label as (English, Turkish).
LABELS = {
    TARGET: ("Life expectancy (years)", "Yaşam beklentisi (yıl)"),
    "Adult mortality": ("Adult mortality (deaths per 1,000 people aged 15-60)", "Yetişkin ölümleri (15-60 yaş, 1.000 kişide)"),
    "Under-five mortality": ("Under-five mortality (deaths per 1,000 births)", "Beş yaş altı ölümleri (1.000 doğumda)"),
    "GDP": ("GDP per person (US$, adjusted for prices)", "Kişi başına GSYH (ABD doları, fiyat farklarına göre düzeltilmiş)"),
    "Health spending": ("Health spending (% of GDP)", "Sağlık harcamaları (GSYH'nin %'si)"),
    "Government health spending": ("Government health spending (% of its budget)", "Devletin sağlık harcamaları (bütçesinin %'si)"),
    "Expected schooling": ("Expected schooling of children (years)", "Çocukların beklenen eğitim süresi (yıl)"),
    "Average schooling": ("Average schooling of adults (years)", "Yetişkinlerin ortalama eğitim süresi (yıl)"),
    "Drinking water": ("Basic drinking water (% of people)", "Temel içme suyu (nüfusun %'si)"),
    "Sanitation": ("Basic sanitation (% of people)", "Temel sanitasyon (nüfusun %'si)"),
    "Tuberculosis": ("Tuberculosis (new cases per 100,000 people)", "Tüberküloz (100.000 kişide yeni vaka)"),
    "Anaemia": ("Anaemia (% of women aged 15-49)", "Kansızlık (15-49 yaş kadınların %'si)"),
    "Fertility": ("Fertility (births per woman)", "Doğurganlık (kadın başına doğum)"),
    "Teenage births": ("Teenage births (per 1,000 women aged 15-19)", "Ergen doğumları (15-19 yaş, 1.000 kadında)"),
    "Internet": ("Internet use (% of people)", "İnternet kullanımı (nüfusun %'si)"),
    "Hepatitis B": ("Hepatitis B vaccination (%)", "Hepatit B aşısı (%)"),
    "Measles": ("Measles vaccination (%)", "Kızamık aşısı (%)"),
    "Diphtheria": ("Diphtheria, tetanus, pertussis vaccination (%)", "Difteri, tetanos, boğmaca aşısı (%)"),
    "HIV": ("HIV (% of people aged 15-49)", "HIV (15-49 yaş nüfusun %'si)"),
    "Obesity": ("Obesity (% of adults)", "Obezite (yetişkinlerin %'si)"),
    "Thinness": ("Thinness, ages 5-19 (%)", "Zayıflık, 5-19 yaş (%)"),
    "Alcohol": ("Alcohol (litres per person)", "Alkol (kişi başına litre)"),
    "Population": ("Population", "Nüfus"),
    "Low income": ("Low income", "Düşük gelir"),
    "Lower middle income": ("Lower middle income", "Alt orta gelir"),
    "Upper middle income": ("Upper middle income", "Üst orta gelir"),
    "High income": ("High income", "Yüksek gelir"),
    "Average (reference)": ("Average (reference)", "Ortalama (referans)"),
    "Linear regression": ("Linear regression", "Doğrusal regresyon"),
    "Random forest": ("Random forest", "Rastgele orman"),
    "Gradient boosting": ("Gradient boosting", "Gradyan artırma"),
}


@st.cache_data
def get_data():
    return load_data()


@st.cache_data
def get_metrics():
    return json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def get_predictions():
    return pd.read_csv(MODEL_DIR / "predictions.csv")


@st.cache_resource
def get_model():
    return joblib.load(MODEL_DIR / "model.joblib")


def label(name):
    """Return a factor, income group or model name in the chosen language."""
    return t(*LABELS[name]) if name in LABELS else name


def short(name):
    """Return the label without its unit."""
    return label(name).split(" (")[0]


def style(table, formats):
    """Format table columns, so that Turkish numbers get a decimal comma."""
    return table.style.format(formats)


def show(figure, height=420, legend=False):
    """Apply the shared style and draw a chart."""
    figure.update_layout(
        height=height,
        margin=dict(l=10, r=20, t=30 if legend else 10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        showlegend=legend,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
        hoverlabel=dict(bgcolor="white", font=dict(color=INK)),
        barcornerradius=4,
        separators=t(".,", ",."),
    )
    axis = dict(
        gridcolor=GRID, linecolor=GRID, zeroline=False, automargin=True,
        tickfont=dict(color=MUTED), title_font=dict(color=MUTED),
    )
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    st.plotly_chart(figure, theme=None, config={"displayModeBar": False})
