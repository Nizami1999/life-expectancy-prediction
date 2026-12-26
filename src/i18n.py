"""English and Turkish text for the app. English is the default."""

import pandas as pd
import streamlit as st

LANGUAGES = {"en": "English", "tr": "Türkçe"}


def is_turkish():
    return st.session_state.get("language") == LANGUAGES["tr"]


def t(english, turkish):
    """Return the text in the chosen language."""
    return turkish if is_turkish() else english


def num(value, decimals=1, sign=False):
    """Format a number, with a decimal comma in Turkish."""
    text = f"{value:{'+' if sign else ''},.{decimals}f}"
    return text.translate(str.maketrans(",.", ".,")) if is_turkish() else text


def years(value, decimals=1, sign=False):
    return num(value, decimals, sign) + t(" years", " yıl")


def compact(value):
    """Format a data value: whole numbers when large, two decimals when small."""
    return "" if pd.isna(value) else num(value, 0 if abs(value) >= 1000 else 2)


def _keep_choices():
    """Keep the page's settings when the language, and so every label, changes."""
    for key in list(st.session_state):
        if key != "language":
            st.session_state[key] = st.session_state[key]


def language_switch():
    """Draw the switch in the sidebar. A link ending in ?lang=tr opens in Turkish."""
    if "language" not in st.session_state:
        st.session_state["language"] = LANGUAGES.get(st.query_params.get("lang"), LANGUAGES["en"])
    st.sidebar.radio("Language / Dil", list(LANGUAGES.values()), key="language", horizontal=True, on_change=_keep_choices)


def remember_in_link():
    """Keep the language in the address. Call after st.navigation, which clears it."""
    if is_turkish():
        st.query_params["lang"] = "tr"
    else:
        st.query_params.pop("lang", None)
