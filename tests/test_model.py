"""Checks for the data, the country split and the saved model.

Run from the project folder: python -m pytest
"""

import json

import joblib
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error

from src.model import DEATH_RATES, MODEL_DIR, NOT_FEATURES, fill_gaps, load_data, split_features


@pytest.fixture(scope="module")
def dataset():
    return split_features(load_data())


@pytest.fixture(scope="module")
def metrics():
    return json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_DIR / "model.joblib")


def test_every_country_has_every_year(dataset):
    X, y, country = dataset
    assert len(X) == len(y) == len(country) == 183 * 24
    assert y.notna().all()


def test_target_and_labels_are_not_features(dataset, metrics):
    X, _, _ = dataset
    assert not set(NOT_FEATURES + DEATH_RATES) & set(X.columns)
    assert X.columns.tolist() == metrics["features"]


def test_no_country_is_in_both_training_and_test(dataset, metrics):
    _, _, country = dataset
    test = country.isin(metrics["test_countries"])
    assert country[test].nunique() == metrics["test"]["countries"]
    assert country[~test].nunique() == metrics["training"]["countries"]
    assert test.sum() == metrics["test"]["rows"]
    assert (~test).sum() == metrics["training"]["rows"]


def test_random_forest_is_used_and_close_to_the_best(metrics, model):
    errors = {name: m["unseen_countries"]["mae"] for name, m in metrics["models"].items()}
    assert metrics["main_model"] == "Random forest"
    assert "randomforestregressor" in model.named_steps
    assert errors["Random forest"] < min(errors.values()) + 0.2
    assert errors["Random forest"] < errors["Average (reference)"] / 2


def test_saved_model_predicts_with_missing_values(dataset, model):
    X, y, _ = dataset
    assert X.isna().any().any()
    predicted = model.predict(X)
    assert predicted.min() > 40 and predicted.max() < 90
    assert mean_absolute_error(y, predicted) < 3


def test_gaps_are_filled_from_the_same_country_only():
    data = load_data()
    filled = fill_gaps(data)
    factors = split_features(data)[0].columns
    known = data[factors].notna()
    pd.testing.assert_frame_equal(filled[factors].where(known), data[factors])
    reported = known.groupby(data["Country"]).transform("any")
    assert (filled[factors].notna() == reported).all().all()
