# Updates in this version

This document lists every change made on the `use-life-expectancy-v2-data` branch, compared with the `main` branch. The project itself is described in [README.md](README.md).

## Summary

- The notebook now runs from start to finish on current library versions, using a dataset included in the repository.
- A bug in the evaluation function was fixed. It had reported the wrong training scores for the tuned model.
- All warnings in the notebook output were resolved.
- The main conclusion is unchanged: the baseline model with eight features gives the best test result (R² = 0.9586, MAE = 1.27 years).

The features, data cleaning steps, train/test split, random seed and model types are the same as before.

## Changes to the notebook

Cell numbers count from 1 at the top of the notebook.

### 1. Dataset loaded from the repository (cell 2)

The original path pointed to a folder on one Windows computer, so the notebook could not run anywhere else. The CSV file is now in the repository.

```python
# Before
data=pd.read_csv(r'C:\Users\...\Life Expectancy Data (1).csv')

# After
data=pd.read_csv('Life Expectancy Data.csv')
```

The file has 2,938 rows, 22 columns and 193 countries, covering 2000 to 2015. These figures match the description of the original dataset.

### 2. Correlation limited to numeric columns (cells 5 and 6)

`Country` and `Status` contain text. Older pandas versions skipped text columns with a warning; pandas 2 raises an error.

```python
# Before
data.corr()['Life expectancy ']

# After
data.corr(numeric_only=True)['Life expectancy ']
```

### 3. Explicit copies when selecting columns (cells 8 and 26)

`.copy()` was added to the two cells that select columns. Without it, pandas could not tell whether later cells meant to change the new table or the original, and showed `SettingWithCopyWarning` in 14 cells. The calculated values are the same.

```python
# Before
data=data[['Year', 'Status', ...]]

# After
data=data[['Year', 'Status', ...]].copy()
```

### 4. Evaluation function bug fixed (cell 37)

`evaluate(model, ...)` calculated its training scores with the global variable `reg` (the baseline model) instead of the model passed to it. As a result, the tuned model was shown with the baseline model's training scores. Test scores were not affected.

```python
# Before
y_pred_train = reg.predict(X_train)

# After
y_pred_train = model.predict(X_train)
```

| Tuned model, training data | Before (incorrect) | After (correct) |
| --- | ---: | ---: |
| MAE (years) | 0.5146 | 0.6712 |
| MSE (years²) | 0.6517 | 1.1994 |
| RMSE (years) | 0.8073 | 1.0952 |
| R² | 0.9927 | 0.9866 |

### 5. Removed scikit-learn option replaced (cell 40)

`max_features='auto'` was removed in scikit-learn 1.3. For regression, `1.0` means the same thing: every feature is considered at each split.

```python
# Before
max_features = ['auto', 'sqrt']

# After
max_features = [1.0, 'sqrt']
```

### 6. Final report corrected (cell 50)

The report at the end is typed text, so it still showed the old scores. It now matches the results of the new run, including the corrected training score for the tuned model, and describes the scores as R² instead of accuracy.

## Results before and after

Test set results, rounded to four decimals:

| Model | MAE before | MAE after | R² before | R² after |
| --- | ---: | ---: | ---: | ---: |
| Baseline, 8 features | 1.2711 | 1.2658 | 0.9582 | 0.9586 |
| Tuned, 8 features | 1.2788 | 1.2787 | 0.9579 | 0.9579 |
| Reduced, 2 features | 2.2781 | 2.2781 | 0.8921 | 0.8921 |

The differences are very small and are not an improvement to the model. They most likely come from newer library versions; the versions used for the original run were not recorded. The training scores, apart from the corrected ones above, and the single-feature scores are practically the same as before.

## Other files

| File | Change |
| --- | --- |
| `Life Expectancy Data.csv` | Added, so the notebook can run without a separate download |
| `requirements.txt` | Added, with the library versions used for the new run |
| `.gitignore` | Added, to keep the local Python environment and editor settings out of the repository |
| `README.md` | Updated results, setup steps and links; removed notes about problems that are now fixed |
| `README_UPDATES.md` | Added (this document) |

## How the changes were checked

The full notebook was run from top to bottom with Python 3.9 and the versions in `requirements.txt`. Every code cell finished without errors or warnings, and all 18 plots were produced. The run takes about two minutes or less on a laptop.

To repeat the check, follow [Running the project](README.md#running-the-project).

## Remaining limitations

These come from the original design and were not changed:

- **Data leakage:** missing values are filled and outliers limited before the data is split, so the test data influences the preparation of the training data.
- **Same countries in both sets:** rows are split at random, so a country can appear in training and test data for different years. The scores probably overstate how well the model would do on new countries.
- **Edited target values:** 10 missing life expectancy values are filled with the mean, and extreme values are limited.
- **Very small parameter search:** only one parameter combination is tried, so the result does not show whether tuning could help.

Possible next steps are to split the data by country, move the preparation steps after the split, and try more parameter combinations.
