# 🌍 Life Expectancy Project

🇬🇧 **English** | 🇹🇷 [Türkçe](README_TR.md)

[![Live app](https://img.shields.io/badge/Live_app-Open-FF4B4B?logo=streamlit&logoColor=white)](https://life-expectancy-team.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

This project studies life expectancy in 183 countries from 2000 to 2023, using official data. It has three parts: a notebook with the original analysis, a fairer test of the model, and an interactive app.

> 🏆 **Main result:** the model estimates life expectancy with an average error of **2.53 years** for countries it has never seen (R² = 0.837), using living conditions only.

👉 **Try the live app:** https://life-expectancy-team.streamlit.app/

![World map in the live app](docs/images/overview.png)

## 📑 Contents

1. 🎯 [The project](#-part-1-the-project)
2. 📊 [The data](#-part-2-the-data)
3. 📓 [The notebook](#-part-3-the-notebook)
4. 🧪 [The new model test](#-part-4-the-new-model-test)
5. 💻 [The app](#-part-5-the-app)
6. 🚀 [How to run everything](#-part-6-how-to-run-everything)
7. 🔭 [Limitations and next steps](#-part-7-limitations-and-next-steps)

---

## 🎯 Part 1: The project

The project answers three questions:

1. Can life expectancy be estimated from living conditions such as health, education and income?
2. Which factors matter most to the model?
3. How well does the model work for a country it has not seen before?

| Part | What it does | Where |
| --- | --- | --- |
| 📓 Notebook | Explores the data and trains the first models | `Regression Random Forest Tree Algorithm project.ipynb` |
| 🧪 Model test | Compares four models on unseen countries | `src/model.py` |
| 💻 App | Shows the data and the model in the browser | `app.py`, `views/`, `src/ui.py`, `src/i18n.py` |
| 📥 Data script | Downloads the official figures | `src/data.py` |
| ✅ Automated checks | Test the data, model and app | `tests/` |

The original notebook comes from [Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects). The changes made to it are listed in [Part 3](#-part-3-the-notebook).

---

## 📊 Part 2: The data

The app and the model test use official figures for **183 countries from 2000 to 2023**. The file `data/official_data.csv` has 4,392 rows, one for each country and year. The value to estimate is life expectancy in years.

| Source | What it provides |
| --- | --- |
| 🏥 [World Health Organization](https://www.who.int/data/gho) | Life expectancy, adult mortality, alcohol, obesity and thinness |
| 💰 [World Bank](https://data.worldbank.org) | GDP, population, health spending, vaccination, HIV, tuberculosis, anaemia, water, sanitation, births, internet use, under-five mortality and income groups |
| 🎓 [UN Development Programme](https://hdr.undp.org/data-center) | Schooling |

The script `src/data.py` downloads these figures and builds the file.

🔄 **Why the data was replaced:** the first dataset, `Life Expectancy Data.csv`, ends in 2015 and has clear errors. For example, it lists Italy at 89 years in 2004, while the World Bank gives 80.8. Only the notebook still uses it.

❗ **Things to know:**

- Some values are missing, mostly HIV (22.5%) and hepatitis B vaccination (13.8%). Gaps are filled from the same country's other years. If a country has none, the middle value of the training countries is used.
- Many official figures are estimates and can be revised.

---

## 📓 Part 3: The notebook

The notebook uses the first dataset, `Life Expectancy Data.csv`, so its results cannot be compared directly with Part 4. It works in these steps:

1. Load the data and look at its statistics.
2. Fill missing values with the column average.
3. Choose eight factors and check how strongly they overlap.
4. Limit extreme values.
5. Split the rows at random: 75% for training and 25% for testing.
6. Train a random forest, a tuned version, and a version with only two factors.

| Model | Test R² | Average error |
| --- | ---: | ---: |
| **Random forest, 8 factors** | **0.959** | **1.27 years** |
| Tuned random forest, 8 factors | 0.958 | 1.28 years |
| Random forest, 2 factors | 0.892 | 2.28 years |

### 🔧 What was repaired

| Problem | Fix |
| --- | --- |
| The data was loaded from a folder on one computer | The dataset is in the repository and loads on any computer |
| `evaluate()` used the first model's training scores for the tuned model | It now uses the model passed to it. The tuned model's training R² is 0.987, not 0.993 |
| `corr()` fails on text columns in pandas 2 | Added `numeric_only=True` |
| `max_features='auto'` no longer exists in scikit-learn | Replaced with `1.0`, which means the same |
| 14 cells showed a pandas warning | Added `.copy()` when selecting columns |
| The final report had old scores | Updated to match the new run |

The test scores are almost the same as before (baseline R² 0.958 before, 0.959 after). The small difference most likely comes from newer library versions.

---

## 🧪 Part 4: The new model test

### 🤔 Why it was needed

The notebook splits rows at random. The model may learn from Japan in 2010 and then be tested on Japan in 2011. These rows are very similar, so the test is too easy.

The new test keeps whole countries apart. If a country is used for testing, the model has not seen any of its years.

### ⚖️ Why death rates are left out

Life expectancy is calculated from death rates. A model that sees them mostly repeats the answer. The model therefore uses 20 factors about living conditions and leaves out adult and under-five mortality.

### 🧩 How it works

1. 37 countries are set aside for the final test.
2. Four models are tuned and compared on the other 146 countries.
3. Random forest is the main model, because it is the method this project studies.
4. It is tested on the 37 countries, which are never used to choose factors or settings.

### 🏁 Results

Average error in years on the 146 countries:

| Model | New countries | Random rows | New countries, with death rates |
| --- | ---: | ---: | ---: |
| Always guess the average | 6.70 | 6.66 | 6.70 |
| Linear regression | 2.12 | 1.90 | 0.84 |
| **Random forest (main model)** | **2.13** | 0.71 | 1.14 |
| Gradient boosting | 2.19 | 1.14 | 0.74 |

🏆 **Final test on 37 new countries: R² = 0.837, average error 2.53 years.**

### 💡 What this means

- Linear regression, random forest and gradient boosting are almost equal on new countries.
- With random rows the random forest looks three times better (0.71 years), which shows how misleading the easy test is.
- The most important factors are basic sanitation, basic drinking water and HIV.
- An earlier version had a smaller error (1.89 years), but it used the first dataset and included death rates.
- Adding tuberculosis, anaemia, fertility, teenage births and internet use, and filling gaps from the same country, cut the error on new countries from 2.36 to 2.13 years.

---

## 💻 Part 5: The app

The app shows the data and the model in the browser, with no coding needed. It is built with Streamlit, and the menu on the left opens its five pages.

🌐 **Two languages:** the app opens in English. Use the **English / Türkçe** switch in the menu to change it, or open it directly in Turkish: https://life-expectancy-team.streamlit.app/?lang=tr. Country names stay in English, as in the data.

👉 **Open it here:** https://life-expectancy-team.streamlit.app/

The free hosting puts the app to sleep when nobody uses it for a while. If that happens, click the button on the page and wait a moment for it to start.

### 🌍 Page 1: Overview

![Overview page with a world map](docs/images/overview.png)

**Purpose:** a quick picture of life expectancy around the world.

- **Year slider:** changes the year for the key numbers, the map and the two country lists.
- **Key numbers:** the average across countries, the gap between the highest and lowest country, the number of countries with data, and the model's average error.
- **World map:** darker blue means a longer life expectancy. Point at a country to see its value.
- **Highest and lowest:** the top ten and bottom ten countries for the year.
- **Life expectancy by income group:** four World Bank income groups from 2000 to 2023. The gap between high and low income fell from 22.1 to 15.5 years, and the drop during COVID-19 is visible.
- **Main findings:** the most important results in short sentences.

### 🔍 Page 2: Explore

![Explore page comparing schooling with life expectancy](docs/images/explore.png)

**Purpose:** look for patterns in the data. The page has two tabs.

- **Compare countries:** choose up to five countries and one measure to see how it changed over time.
- **Compare factors:** choose a factor and a year. Each dot is a country. The page also shows the rank correlation, a number from -1 to +1 that describes how strongly two measures move together.

Both tabs can also show the numbers as a table.

### 🔮 Page 3: Predict

![Predict page with sliders and an estimate](docs/images/predict.png)

**Purpose:** try the model.

1. Choose a country and a starting year. The sliders move to that country's real values.
2. Change any of the six main factors: basic sanitation, basic drinking water, HIV, fertility, GDP per person, and tuberculosis.
3. The estimate changes at once.

The page also shows:

- **Likely range:** the estimate plus or minus 3.5 years. For new countries, 8 in 10 estimates were this close.
- **Recorded value:** the real value, for comparison.
- **Effect chart:** how the estimate changes when only one factor changes.
- **Reset button:** returns to the country's real values.

The final model was trained on all countries, so its estimates here are often very close to the recorded values. The fair measure of quality is the 2.53-year error in Part 4.

### 📈 Page 4: Model

![Model page comparing four models](docs/images/model.png)

**Purpose:** show how good the model is and where it fails.

- **Final test:** average error, R² and the size of the test.
- **Model comparison:** the error of all four models for new countries and for random rows.
- **Why death rates are left out:** the error with and without them.
- **Factor importance:** how much the error grows when one factor is mixed up.
- **Estimated and recorded values:** dots close to the dashed line are good estimates.
- **Largest errors:** the ten weakest estimates. Some reflect real events, such as the 2010 earthquake in Haiti.

### 📖 Page 5: About

**Purpose:** explain the project inside the app. It covers the data, the method, the model settings, the limitations and the credits.

---

## 🚀 Part 6: How to run everything

You need Python 3.9 and an internet connection for the installation and the map.

**1. Download and install**

```bash
git clone https://github.com/Nizami1999/life-expectancy-prediction.git
cd life-expectancy-prediction
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\activate` instead of the `source` line.

**2. Choose what to run**

| Goal | Command |
| --- | --- |
| 💻 Open the app | `streamlit run app.py` |
| 📓 Open the notebook | `jupyter notebook "Regression Random Forest Tree Algorithm project.ipynb"` |
| 🧪 Train the models again (about one minute) | `python -m src.model` |
| 📥 Download the official data again | `python -m src.data` |
| ✅ Run the 24 automated checks | `python -m pytest` |

The app opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.

---

## 🔭 Part 7: Limitations and next steps

### 🚧 Limitations

- The results show links between measures, not causes. Changing one factor in real life may not change life expectancy in the same way.
- The model was not tested on future years.
- The model does not know about sudden events such as wars, disasters and pandemics.
- It overestimates life expectancy in countries with very high HIV rates, such as Eswatini.
- Averages count every country equally, whatever its population.

### 🌱 Possible next steps

- Test the model on future years.
- Run the notebook again with the official data.
