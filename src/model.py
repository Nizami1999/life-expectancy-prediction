"""Train and evaluate life expectancy models on countries they have not seen.

The models use living conditions such as income, schooling and vaccination. Death
rates are left out, because life expectancy is itself calculated from them. The
results with death rates are saved too, for comparison.

Run from the project folder:

    python -m src.model

This writes the results to models/metrics.json, the country predictions to
models/predictions.csv, and the final model to models/model.joblib.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RandomizedSearchCV,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "official_data.csv"
MODEL_DIR = ROOT / "models"

SEED = 42
FOLDS = 5
JOBS = 6
TARGET = "Life expectancy"
NOT_FEATURES = ["Country", "ISO3", "Year", "Income group", TARGET]
DEATH_RATES = ["Adult mortality", "Under-five mortality"]
SKEWED = ["GDP", "Population"]

# Random forest is the method this project studies. The others are for comparison.
MAIN_MODEL = "Random forest"


def load_data(path=DATA_PATH):
    """Load the official figures: one row for each country and year."""
    return pd.read_csv(path)


def fill_gaps(data):
    """Fill missing factor values from the same country's other years.

    Values between two known years follow a straight line. Values before the
    first or after the last known year repeat it. Life expectancy is not used.
    """
    data = data.sort_values(["Country", "Year"])
    factors = data.columns.difference(NOT_FEATURES)
    data[factors] = data.groupby("Country")[list(factors)].transform(
        lambda column: column.interpolate(limit_direction="both")
    )
    return data


def split_features(data):
    """Return features, target and country for rows with a known target."""
    known = fill_gaps(data.dropna(subset=[TARGET]))
    return known.drop(columns=NOT_FEATURES + DEATH_RATES), known[TARGET], known["Country"]


def prepare_for_linear():
    """Fill gaps, put skewed columns on a log scale and standardize."""
    log = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log10), StandardScaler())
    plain = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return make_column_transformer((log, SKEWED), remainder=plain)


def candidate_models():
    """Return each model with its parameter search space (None: no search).

    Factors a country never reports are filled inside each pipeline, so the
    fill values are always learned from training data only.
    """
    return {
        "Average (reference)": (make_pipeline(SimpleImputer(), DummyRegressor()), None),
        "Linear regression": (
            make_pipeline(prepare_for_linear(), LinearRegression()),
            None,
        ),
        "Random forest": (
            make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestRegressor(n_estimators=200, random_state=SEED),
            ),
            {
                "randomforestregressor__max_features": [0.2, 0.33, 0.5, 0.75, 1.0],
                "randomforestregressor__max_depth": [None, 8, 12, 20],
                "randomforestregressor__min_samples_leaf": [1, 2, 4, 8],
            },
        ),
        "Gradient boosting": (
            make_pipeline(
                SimpleImputer(strategy="median"),
                HistGradientBoostingRegressor(random_state=SEED),
            ),
            {
                "histgradientboostingregressor__learning_rate": [0.03, 0.05, 0.1],
                "histgradientboostingregressor__max_iter": [100, 200, 400],
                "histgradientboostingregressor__max_leaf_nodes": [7, 15, 31],
                "histgradientboostingregressor__min_samples_leaf": [10, 20, 40],
                "histgradientboostingregressor__l2_regularization": [0.0, 1.0, 10.0],
            },
        ),
    }


def scores(actual, predicted):
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
    }


def cross_validated(model, X, y, cv, groups=None):
    """Return the average score over the folds."""
    result = cross_validate(
        model, X, y, groups=groups, cv=cv, scoring=("r2", "neg_mean_absolute_error"), n_jobs=JOBS
    )
    return {
        "r2": float(result["test_r2"].mean()),
        "r2_std": float(result["test_r2"].std()),
        "mae": float(-result["test_neg_mean_absolute_error"].mean()),
    }


def train(searches=20):
    """Tune, compare and test the models. Return (final model, metrics, predictions)."""
    data = load_data()
    X, y, country = split_features(data)

    # Set aside 20% of the countries. They are only used for the final score, never for tuning.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_rows, test_rows = next(splitter.split(X, y, country))
    X_train, y_train, c_train = X.iloc[train_rows], y.iloc[train_rows], country.iloc[train_rows]
    X_test, y_test, c_test = X.iloc[test_rows], y.iloc[test_rows], country.iloc[test_rows]

    by_country = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    by_row = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    tuned, results = {}, {}
    for name, (model, space) in candidate_models().items():
        params = {}
        if space:
            search = RandomizedSearchCV(
                model, space, n_iter=searches, cv=by_country, random_state=SEED,
                scoring="neg_mean_absolute_error", n_jobs=JOBS, refit=False,
            ).fit(X_train, y_train, groups=c_train)
            params = search.best_params_
            model = clone(model).set_params(**params)
        tuned[name] = model
        results[name] = {
            "unseen_countries": cross_validated(model, X_train, y_train, by_country, c_train),
            "random_rows": cross_validated(model, X_train, y_train, by_row),
            "with_death_rates": cross_validated(
                model, X_train.join(fill_gaps(data)[DEATH_RATES]), y_train, by_country, c_train
            ),
            "parameters": {key.split("__")[1]: value for key, value in params.items()},
        }

    main_model = tuned[MAIN_MODEL]
    chosen = clone(main_model).fit(X_train, y_train)
    test_scores = scores(y_test, chosen.predict(X_test))
    importance = permutation_importance(
        chosen, X_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=SEED, n_jobs=JOBS,
    )

    # Predict each country with a model that never saw it, to measure typical error.
    held_out = cross_val_predict(main_model, X, y, groups=country, cv=by_country, n_jobs=JOBS)
    predictions = data.loc[X.index, ["Country", "Year", TARGET]].copy()
    predictions["Predicted"] = held_out.round(2)
    error = np.abs(y - held_out)

    final_model = clone(main_model).fit(X, y)
    metrics = {
        "main_model": MAIN_MODEL,
        "models": results,
        "test": {
            **test_scores,
            "countries": int(c_test.nunique()),
            "rows": int(len(y_test)),
        },
        "training": {"countries": int(c_train.nunique()), "rows": int(len(y_train))},
        "typical_error": {
            "median": float(error.median()),
            "within_80_percent": float(error.quantile(0.8)),
        },
        "importance": dict(
            sorted(
                zip(X.columns, importance.importances_mean.round(4).tolist()),
                key=lambda item: -item[1],
            )
        ),
        "features": X.columns.tolist(),
        "test_countries": sorted(c_test.unique()),
    }
    return final_model, metrics, predictions


def main():
    model, metrics, predictions = train()
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib", compress=3)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(MODEL_DIR / "predictions.csv", index=False)

    print(f"{'Model':<22}{'Unseen countries':>24}{'Random rows':>24}{'With death rates':>24}")
    for name, result in metrics["models"].items():
        cells = [
            f"R2 {result[key]['r2']:.3f}  MAE {result[key]['mae']:.2f}"
            for key in ("unseen_countries", "random_rows", "with_death_rates")
        ]
        print(f"{name:<22}" + "".join(f"{cell:>24}" for cell in cells))
    test = metrics["test"]
    print(f"\nMain model: {metrics['main_model']}")
    print(f"Test on {test['countries']} unseen countries: R2 {test['r2']:.3f}, MAE {test['mae']:.2f} years")


if __name__ == "__main__":
    main()
