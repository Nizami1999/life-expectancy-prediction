"""Checks for the data, the country split and the saved model.

Run from the project folder: python -m pytest
"""

import json

import joblib
import pytest
from sklearn.metrics import mean_absolute_error

from src.model import MODEL_DIR, NOT_FEATURES, load_data, split_features


@pytest.fixture(scope="module")
def dataset():
    return split_features(load_data())


@pytest.fixture(scope="module")
def metrics():
    return json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_DIR / "model.joblib")


def test_rows_without_a_target_are_dropped(dataset):
    X, y, country = dataset
    assert len(X) == len(y) == len(country) == 2928
    assert y.notna().all()


def test_target_and_labels_are_not_features(dataset, metrics):
    X, _, _ = dataset
    assert not set(NOT_FEATURES) & set(X.columns)
    assert X.columns.tolist() == metrics["features"]


def test_no_country_is_in_both_training_and_test(dataset, metrics):
    _, _, country = dataset
    test = country.isin(metrics["test_countries"])
    assert country[test].nunique() == metrics["test"]["countries"]
    assert country[~test].nunique() == metrics["training"]["countries"]
    assert test.sum() == metrics["test"]["rows"]
    assert (~test).sum() == metrics["training"]["rows"]


def test_best_model_has_lowest_error_on_unseen_countries(metrics):
    errors = {name: m["unseen_countries"]["mae"] for name, m in metrics["models"].items()}
    assert metrics["best_model"] == min(errors, key=errors.get)
    assert errors[metrics["best_model"]] < errors["Average (reference)"] / 2


def test_saved_model_predicts_with_missing_values(dataset, model):
    X, y, _ = dataset
    assert X.isna().any().any()
    predicted = model.predict(X)
    assert predicted.min() >= y.min() and predicted.max() <= y.max()
    assert mean_absolute_error(y, predicted) < 2
