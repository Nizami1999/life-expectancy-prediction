"""Shared data loading, labels and chart style for the app pages."""

import json

import joblib
import pandas as pd
import streamlit as st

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

LABELS = {
    TARGET: "Life expectancy (years)",
    "Adult mortality": "Adult mortality (deaths per 1,000 people aged 15-60)",
    "Under-five mortality": "Under-five mortality (deaths per 1,000 births)",
    "GDP": "GDP per person (US$, adjusted for prices)",
    "Health spending": "Health spending (% of GDP)",
    "Government health spending": "Government health spending (% of its budget)",
    "Expected schooling": "Expected schooling of children (years)",
    "Average schooling": "Average schooling of adults (years)",
    "Drinking water": "Basic drinking water (% of people)",
    "Sanitation": "Basic sanitation (% of people)",
    "Tuberculosis": "Tuberculosis (new cases per 100,000 people)",
    "Anaemia": "Anaemia (% of women aged 15-49)",
    "Fertility": "Fertility (births per woman)",
    "Teenage births": "Teenage births (per 1,000 women aged 15-19)",
    "Internet": "Internet use (% of people)",
    "Hepatitis B": "Hepatitis B vaccination (%)",
    "Measles": "Measles vaccination (%)",
    "Diphtheria": "Diphtheria, tetanus, pertussis vaccination (%)",
    "HIV": "HIV (% of people aged 15-49)",
    "Obesity": "Obesity (% of adults)",
    "Thinness": "Thinness, ages 5-19 (%)",
    "Alcohol": "Alcohol (litres per person)",
    "Population": "Population",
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
