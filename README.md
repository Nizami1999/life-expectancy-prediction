# Life Expectancy Prediction using Random Forest Regression

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white) ![Task](https://img.shields.io/badge/Task-Regression-blue)

An applied machine learning project investigating the prediction of country-level life expectancy from demographic, health and economic indicators using Random Forest Regression.

**Notebook, random split: R² 0.959, average error 1.27 years | New countries: R² 0.925, average error 1.89 years**

![World map of life expectancy in the interactive app](docs/images/overview.png)

[Open the project notebook](Regression%20Random%20Forest%20Tree%20Algorithm%20project.ipynb) | [Original version of the notebook](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects/blob/main/Regression%20Random%20Forest%20Tree%20Algorithm%20project.ipynb) | [What changed in this version](README_UPDATES.md)

## What was done in this version

The notebook was updated so that it runs from start to finish on any computer, using the dataset and library versions included in this repository. A bug in the evaluation function was fixed: it had shown the baseline model's training scores for the tuned model, whose correct training R² is 0.9866 instead of 0.9927. Code that no longer worked with current pandas and scikit-learn versions was replaced, and all warnings were resolved. The full notebook was then run again, and the results and final report were updated. The main conclusion did not change: the baseline model with eight features performs best, with a test R² of 0.9586 and an average error of 1.27 years.

Two parts were then added. A [new model test](#testing-on-unseen-countries) measures how well the model works for countries it has not seen, where the average error is 1.89 years. An [interactive app](#interactive-app) lets anyone explore the data and try the model.

See [README_UPDATES.md](README_UPDATES.md) for the full list of changes.

**Live app:** https://life-expectancy-team.streamlit.app/

**Final guide:** [English](README_FINAL.md) | [Türkçe](README_FINAL_TR.md)

## Table of contents

- [What was done in this version](#what-was-done-in-this-version)
- [Project objectives](#project-objectives)
- [Dataset](#dataset)
- [Technologies](#technologies)
- [Methodology](#methodology)
- [Experimental results](#experimental-results)
- [Running the project](#running-the-project)
- [Testing on unseen countries](#testing-on-unseen-countries)
- [Interactive app](#interactive-app)
- [Limitations](#limitations)
- [Conclusion](#conclusion)

## Project objectives

- Explore relationships between life expectancy and selected socioeconomic and health indicators.
- Prepare the dataset by handling missing values and examining outliers.
- Train and evaluate a Random Forest regression model.
- Investigate hyperparameter tuning and individual predictors' predictive performance.
- Compare the eight-feature model with a reduced two-feature model.

## Dataset

The notebook uses a WHO-associated life expectancy dataset containing 2,938 country-year observations, 22 original columns, 193 countries and records from 2000 to 2015. The prediction target is `Life expectancy `, measured in years.

The original recorded descriptive statistics show a mean life expectancy of 69.22 years, a median of 72.10 years and a range of 36.30–89.00 years before preprocessing.

### Selected predictors

| Feature | Description | Recorded VIF |
| --- | --- | ---: |
| Adult Mortality | Adult mortality indicator | 3.3736 |
| infant deaths | Infant death count indicator | 1.7230 |
| Alcohol | Alcohol consumption indicator | 2.7984 |
| percentage expenditure | Health expenditure indicator | 1.3435 |
| Measles | Reported measles cases | 1.3944 |
| BMI | Body mass index indicator | 3.1241 |
| HIV/AIDS | HIV/AIDS mortality indicator | 1.5434 |
| thinness 1-19 years | Thinness indicator (dataset column label) | 2.6712 |

Column labels are displayed without surrounding whitespace for readability; the original notebook uses exact CSV headers, including spaces.

## Technologies

| Library | Purpose |
| --- | --- |
| NumPy | Numerical operations and outlier clipping |
| pandas | Data loading, inspection and preprocessing |
| Matplotlib & Seaborn | Exploratory boxplots |
| statsmodels | Variance Inflation Factor (VIF) |
| scikit-learn | Data splitting, regression, tuning and evaluation |
| Jupyter Notebook | Interactive implementation and recorded outputs |

## Methodology

```mermaid
flowchart TD
    A[Load CSV] --> B[Descriptive statistics and correlations]
    B --> C[Mean imputation]
    C --> D[VIF analysis and eight-feature selection]
    D --> E[Boxplots and IQR clipping]
    E --> F[75% training / 25% testing]
    F --> G[Random Forest baseline]
    G --> H[RandomizedSearchCV]
    H --> I[Single-feature experiments]
    I --> J[Two-feature Random Forest]
    J --> K[Performance comparison]
```

### 1. Exploratory analysis and preprocessing

The notebook inspects column names, data types, descriptive statistics, Pearson correlations and missing-value counts. Missing values in selected numerical columns, including the target, are filled with their respective column means. VIF is calculated for the eight selected predictors to examine multicollinearity.

Boxplots are generated before and after outlier treatment. The interquartile range (IQR) is calculated as Q3 − Q1, with lower and upper bounds of Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. Values outside these bounds are clipped, not removed. This operation is applied to both predictors and the target. A `pd.get_dummies` call follows, although the retained columns are already numerical.

### 2. Baseline Random Forest

Random Forest combines predictions from multiple decision trees by averaging their outputs. The notebook uses a 75/25 random train-test split and a fixed random seed.

Original model code:

```python
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, random_state = 42)
reg = RandomForestRegressor(n_estimators = 100, random_state = 42)
reg.fit(X_train, y_train)
```

### 3. Hyperparameter search

`RandomizedSearchCV` is configured with three-fold cross-validation, one sampled parameter combination, `random_state=42` and `n_jobs=-1`.

| Parameter | Search space | Recorded selected value |
| --- | --- | --- |
| `n_estimators` | 200 to 2000, step 200 | 1400 |
| `max_features` | `1.0`, `sqrt` | `1.0` |
| `max_depth` | 10 to 110, step 10 | 70 |
| `min_samples_split` | 2, 5, 10 | 5 |
| `min_samples_leaf` | 1, 2, 4 | 2 |

Only one combination was evaluated, so these results do not establish an optimal configuration.

### 4. Individual and reduced-feature experiments

The tuned estimator is refitted separately on each predictor. The notebook ranks the resulting models by test R², then trains a new 100-tree Random Forest using Adult Mortality and HIV/AIDS only.

## Experimental results

The following values come from a full run of the updated notebook with the library versions in `requirements.txt`. [README_UPDATES.md](README_UPDATES.md) compares them with the originally recorded values.

### Test-set comparison

| Model | MAE (years) ↓ | MSE (years²) ↓ | RMSE (years) ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| **Baseline — 8 features** | **1.2658** | **3.7199** | **1.9287** | **0.9586** |
| Tuned — 8 features | 1.2787 | 3.7797 | 1.9442 | 0.9579 |
| Reduced — 2 features | 2.2781 | 9.6893 | 3.1128 | 0.8921 |

MAE measures average absolute error; MSE measures average squared error; RMSE expresses the square root of MSE in target units. R² measures goodness of fit relative to a mean-prediction reference, not classification accuracy.

The baseline, tuned and reduced models recorded training R² values of 0.9927, 0.9866 and 0.9423 respectively.

### Single-feature predictive performance

| Predictor | Train R² | Test R² |
| --- | ---: | ---: |
| Adult Mortality | 0.8334 | 0.8291 |
| HIV/AIDS | 0.6487 | 0.6698 |
| BMI | 0.6532 | 0.4675 |
| thinness 1-19 years | 0.5165 | 0.4129 |
| infant deaths | 0.4156 | 0.3958 |
| percentage expenditure | 0.5468 | 0.1488 |
| Alcohol | 0.4393 | 0.0184 |
| Measles | 0.2829 | 0.0130 |

These are standalone predictive scores, not Random Forest feature-importance values or evidence of causation.

## Running the project

Clone the repository:

```bash
git clone https://github.com/Nizami1999/life-expectancy-prediction.git
cd life-expectancy-prediction
```

Create a virtual environment and install the tested library versions (Python 3.9):

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Start the notebook and choose **Run → Run All Cells**:

```bash
jupyter notebook "Regression Random Forest Tree Algorithm project.ipynb"
```

The dataset, `Life Expectancy Data.csv`, is included in the repository and is loaded by relative path, so no path needs to be edited.

**Compatibility note:** The notebook was updated for current pandas and scikit-learn versions. Exact library versions for the original run were not recorded, so small differences from the original scores are expected.

## Testing on unseen countries

The notebook splits rows at random, so the same country can be in both the training and test data for different years. This makes the task easier than predicting for a new country. `src/model.py` measures the difference:

- 37 of the 183 countries with known life expectancy are set aside as a final test.
- Models are tuned and compared on the other 146 countries with five-fold cross-validation that keeps each country in one fold.
- All 18 numeric indicators are used. Missing values are filled using training data only, rows with no life expectancy are dropped, and outliers are not clipped.

Average cross-validation results on the 146 countries:

| Model | R², unseen countries | MAE, unseen countries | R², random rows | MAE, random rows |
| --- | ---: | ---: | ---: | ---: |
| Average (reference) | -0.052 | 7.75 | -0.002 | 7.66 |
| Linear regression | 0.767 | 3.24 | 0.808 | 3.02 |
| **Random forest** | **0.904** | **2.06** | 0.956 | 1.26 |
| Gradient boosting | 0.904 | 2.09 | 0.958 | 1.24 |

Random forest was chosen because it had the lowest error on unseen countries, although gradient boosting is almost equal. **On the 37 test countries it reached R² = 0.925 and MAE = 1.89 years.** Its error is therefore larger than the notebook's 1.27 years, but it is a fairer estimate for a country the model has not seen.

The model relies most on adult mortality, income composition of resources and HIV/AIDS. Adult mortality is closely tied to how life expectancy is calculated, so its strong effect is expected and does not show a cause.

Run the training (about one minute) and the automated checks from the project folder:

```bash
python -m src.model
python -m pytest
```

## Interactive app

Open the live app at https://life-expectancy-team.streamlit.app/. If it is asleep, click the button on the page to wake it up.

To run it on your own computer, install the libraries and start it from the project folder:

```bash
streamlit run app.py
```

It opens in the browser at http://localhost:8501 and has five pages:

- **Overview:** world map by year, highest and lowest countries, and the main findings
- **Explore:** countries compared over time, and any factor plotted against life expectancy
- **Predict:** the model's estimate for a country, updated as you change the main factors
- **Model:** model comparison, most important factors, and the largest errors
- **About:** data, method, limitations and credits

| Predict | Model |
| --- | --- |
| ![Predict page with factor sliders and an estimate](docs/images/predict.png) | ![Model page comparing four models](docs/images/model.png) |

The map needs an internet connection to load country shapes.

## Limitations

The first five points apply to the notebook. [Testing on unseen countries](#testing-on-unseen-countries) addresses them in a separate script, except that prediction for future years is still untested.

- Mean imputation and IQR clipping are performed before splitting, introducing a risk of information leakage.
- Missing target values are imputed and target outliers are clipped; the reported errors therefore concern the processed target, not untouched observations.
- Random row splitting can place different years of the same country in both training and test sets. Generalization to unseen countries or future years is not established.
- The hyperparameter search evaluates only one combination.
- The test set is reused for feature comparison and reduced-model selection, so it is not an independent final validation set.
- Some source values look unreliable, such as country-average BMI values above 80 and very small population figures. They were not corrected.
- Observational predictive relationships do not establish causal effects.

## Conclusion

Among the recorded experiments, the baseline eight-feature Random Forest achieved the strongest test performance, with R² = 0.9586 and MAE = 1.2658 years. The limited hyperparameter search did not improve the test scores. Adult Mortality and HIV/AIDS were the strongest standalone predictors, but the reduced two-feature model did not retain the full model's performance.

These findings demonstrate predictive potential within the notebook's preprocessing and evaluation setup. They should not be interpreted as independently validated forecasts or causal conclusions.

## Project documentation

The Jupyter notebook contains the implementation, exploratory plots and saved experimental outputs. The accompanying Turkish academic project report and detailed code report provide further methodological and line-by-line explanations.
