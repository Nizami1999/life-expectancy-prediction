"""Shared data loading, labels and chart style for the app pages."""

import json

import joblib
import pandas as pd
import streamlit as st

from src.model import MODEL_DIR, ROOT, TARGET, load_data

# Color-blind-safe series colors, used in this order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

LABELS = {
    "Adult Mortality": "Adult mortality (deaths per 1,000 adults)",
    "infant deaths": "Infant deaths",
    "Alcohol": "Alcohol (litres per person)",
    "percentage expenditure": "Health expenditure indicator",
    "Hepatitis B": "Hepatitis B vaccination (%)",
    "Measles": "Measles (reported cases)",
    "BMI": "Average BMI",
    "under-five deaths": "Under-five deaths",
    "Polio": "Polio vaccination (%)",
    "Total expenditure": "Government health spending (% of its budget)",
    "Diphtheria": "Diphtheria vaccination (%)",
    "HIV/AIDS": "HIV/AIDS (child deaths per 1,000 births)",
    "GDP": "GDP per person (US$)",
    "Population": "Population",
    "thinness 1-19 years": "Thinness, older children (%)",
    "thinness 5-9 years": "Thinness, ages 5-9 (%)",
    "Income composition of resources": "Income composition of resources (0-1)",
    "Schooling": "Schooling (years)",
    TARGET: "Life expectancy (years)",
}


@st.cache_data
def get_data():
    codes = pd.read_csv(ROOT / "data" / "country_codes.csv")
    return load_data().merge(codes, on="Country", how="left")


@st.cache_data
def get_metrics():
    return json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def get_predictions():
    return pd.read_csv(MODEL_DIR / "predictions.csv")


@st.cache_resource
def get_model():
    return joblib.load(MODEL_DIR / "model.joblib")


def label(column):
    return LABELS.get(column, column)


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
    )
    axis = dict(
        gridcolor=GRID, linecolor=GRID, zeroline=False, automargin=True,
        tickfont=dict(color=MUTED), title_font=dict(color=MUTED),
    )
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    st.plotly_chart(figure, theme=None, config={"displayModeBar": False})
