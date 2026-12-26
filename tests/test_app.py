"""Open every page of the app and use its main controls."""

import pytest
from streamlit.testing.v1 import AppTest

from src.model import ROOT
from src.i18n import LANGUAGES
from src.ui import get_data


def open_page(name, language="en"):
    page = AppTest.from_file(str(ROOT / "views" / f"{name}.py"), default_timeout=30)
    page.session_state["language"] = LANGUAGES[language]
    page.run()
    assert not page.exception
    return page


@pytest.mark.parametrize("name", ["overview", "explore", "predict", "model", "about"])
def test_page_opens(name):
    assert open_page(name).title


def test_every_country_has_a_unique_map_code():
    codes = get_data().groupby("Country")["ISO3"].first()
    assert codes.notna().all() and codes.is_unique


def test_overview_works_for_every_year():
    page = open_page("overview")
    for year in range(2000, 2024):
        page.slider[0].set_value(year).run()
        assert not page.exception


def test_explore_works_for_every_factor():
    page = open_page("explore")
    for factor in page.selectbox[1].options:
        page.selectbox[1].select(factor)
        page.run()
        assert not page.exception


def test_explore_without_countries_shows_a_hint():
    page = open_page("explore")
    page.multiselect[0].set_value([]).run()
    assert not page.exception
    assert page.info


def test_changing_a_factor_changes_the_estimate_and_reset_restores_it():
    page = open_page("predict")
    start = page.metric[0].value
    hiv = next(slider for slider in page.slider if slider.label.startswith("HIV"))
    hiv.set_value(20.0).run()
    assert float(page.metric[0].value.split()[0]) < float(start.split()[0])
    page.button[0].click().run()
    assert page.metric[0].value == start


def test_predict_handles_missing_values():
    page = open_page("predict")
    page.selectbox[0].select("South Sudan").run()
    page.select_slider[0].set_value(2000).run()
    assert not page.exception


@pytest.mark.parametrize("name", ["overview", "explore", "predict", "model", "about"])
def test_every_page_is_translated(name):
    english, turkish = open_page(name), open_page(name, "tr")
    assert english.title[0].value != turkish.title[0].value
    for kind in ("markdown", "caption", "subheader", "metric", "info", "warning"):
        field = "label" if kind == "metric" else "value"
        before, after = ([getattr(item, field) for item in page.get(kind)] for page in (english, turkish))
        assert len(before) == len(after)
        assert set(before) & set(after) <= {"R²"}


def test_app_starts_in_english_and_the_switch_keeps_choices():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert app.title[0].value == "Life expectancy around the world"
    app.slider[0].set_value(2010).run()
    app.sidebar.radio[0].set_value("Türkçe").run()
    assert not app.exception
    assert app.title[0].value == "Dünyada yaşam beklentisi"
    assert app.slider[0].value == 2010
    app.sidebar.radio[0].set_value("English").run()
    assert app.title[0].value == "Life expectancy around the world"


def test_a_link_can_open_the_app_in_turkish():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.query_params["lang"] = "tr"
    assert app.run().title[0].value == "Dünyada yaşam beklentisi"
