# Life Expectancy Prediction using Random Forest Regression

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white) ![Task](https://img.shields.io/badge/Task-Regression-blue)

An applied machine learning project investigating the prediction of country-level life expectancy from demographic, health and economic indicators using Random Forest Regression.

**Best recorded test R²: 0.9582 | Test MAE: 1.2711 years | 2,938 observations**

[Open the project notebook](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects/blob/main/Regression%20Random%20Forest%20Tree%20Algorithm%20project.ipynb)

## Table of contents

- [Project objectives](#project-objectives)
- [Dataset](#dataset)
- [Technologies](#technologies)
- [Methodology](#methodology)
- [Experimental results](#experimental-results)
- [Running the project](#running-the-project)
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
| `max_features` | `auto`, `sqrt` | `auto` |
| `max_depth` | 10 to 110, step 10 | 70 |
| `min_samples_split` | 2, 5, 10 | 5 |
| `min_samples_leaf` | 1, 2, 4 | 2 |

Only one combination was evaluated, so these results do not establish an optimal configuration.

### 4. Individual and reduced-feature experiments

The tuned estimator is refitted separately on each predictor. The notebook ranks the resulting models by test R², then trains a new 100-tree Random Forest using Adult Mortality and HIV/AIDS only.

## Experimental results

The following values are taken from the saved notebook outputs, not from a new execution.

### Test-set comparison

| Model | MAE (years) ↓ | MSE (years²) ↓ | RMSE (years) ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| **Baseline — 8 features** | **1.2711** | **3.7517** | **1.9369** | **0.9582** |
| Tuned — 8 features | 1.2788 | 3.7811 | 1.9445 | 0.9579 |
| Reduced — 2 features | 2.2781 | 9.6905 | 3.1130 | 0.8921 |

MAE measures average absolute error; MSE measures average squared error; RMSE expresses the square root of MSE in target units. R² measures goodness of fit relative to a mean-prediction reference, not classification accuracy.

The baseline and reduced models recorded training R² values of 0.9927 and 0.9423 respectively. The tuned model's reported training metrics are not independently valid because the evaluation function uses the global `reg` object for training predictions instead of the supplied model.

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
git clone https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects.git
cd Machine-Learning-Data-Science-Projects
```

Install the required libraries in a compatible Python environment:

```bash
pip install numpy pandas matplotlib seaborn statsmodels scikit-learn notebook
```

1. Obtain the original `Life Expectancy Data (1).csv` dataset. Its availability in the repository has not been verified.
2. Open `Regression Random Forest Tree Algorithm project.ipynb` in Jupyter Notebook.
3. Replace the machine-specific CSV path in the loading cell with the location of your dataset.
4. Run the notebook cells in order.

**Compatibility note:** The original notebook uses an older scikit-learn API (`max_features='auto'`) and older pandas correlation behavior. On modern versions, `max_features=1.0` and `data.corr(numeric_only=True)` may be needed. These are compatibility suggestions, not changes made to the original experiment. Exact original dependency versions were not established; reproduction of identical scores is not guaranteed.

## Limitations

- Mean imputation and IQR clipping are performed before splitting, introducing a risk of information leakage.
- Missing target values are imputed and target outliers are clipped; the reported errors therefore concern the processed target, not untouched observations.
- Random row splitting can place different years of the same country in both training and test sets. Generalization to unseen countries or future years is not established.
- The hyperparameter search evaluates only one combination.
- The test set is reused for feature comparison and reduced-model selection, so it is not an independent final validation set.
- The evaluation function's training-prediction bug affects the reported tuned training metrics.
- Observational predictive relationships do not establish causal effects.

## Conclusion

Among the recorded experiments, the original eight-feature Random Forest achieved the strongest test performance, with R² = 0.9582 and MAE = 1.2711 years. The limited hyperparameter search did not improve the test scores. Adult Mortality and HIV/AIDS were the strongest standalone predictors, but the reduced two-feature model did not retain the full model's performance.

These findings demonstrate predictive potential within the notebook's preprocessing and evaluation setup. They should not be interpreted as independently validated forecasts or causal conclusions.

## Project documentation

The Jupyter notebook contains the implementation, exploratory plots and saved experimental outputs. The accompanying Turkish academic project report and detailed code report provide further methodological and line-by-line explanations.
