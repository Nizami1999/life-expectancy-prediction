# 🌍 Life Expectancy Project

🇬🇧 **English** | 🇹🇷 [Türkçe](README_TR.md)

[![Live app](https://img.shields.io/badge/Live_app-Open-FF4B4B?logo=streamlit&logoColor=white)](https://life-expectancy-team.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

This project studies life expectancy in 193 countries from 2000 to 2015. It has three parts: a notebook with the original analysis, a fairer test of the model, and an interactive app.

> 🏆 **Main result:** the model estimates life expectancy with an average error of **1.89 years** for countries it has never seen (R² = 0.925).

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

1. Can life expectancy be estimated from health, education and economic data?
2. Which factors matter most to the model?
3. How well does the model work for a country it has not seen before?

| Part | What it does | Where |
| --- | --- | --- |
| 📓 Notebook | Explores the data and trains the first models | `Regression Random Forest Tree Algorithm project.ipynb` |
| 🧪 Model test | Compares four models on unseen countries | `src/model.py` |
| 💻 App | Shows the data and the model in the browser | `app.py`, `views/` |
| ✅ Automated checks | Test the data, model and app | `tests/` |

The original notebook comes from [Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects). The changes made to it are listed in [Part 3](#-part-3-the-notebook).

---

## 📊 Part 2: The data

The file `Life Expectancy Data.csv` has 2,938 rows and 22 columns. Each row is one country in one year. The value to estimate is life expectancy in years.

The other columns cover:

- 🏥 **Health:** adult mortality, infant and under-five deaths, HIV/AIDS, measles, vaccination rates, BMI and thinness
- 💰 **Economy:** GDP, health spending and income composition of resources
- 🎓 **Society:** schooling, alcohol use and population

❗ **Known problems in the data:**

- Some values are missing, especially population, hepatitis B vaccination and GDP.
- Ten countries have no recorded life expectancy, so the model test uses the other 183.
- Some values look wrong. For example, Italy is listed at 89 years in 2004, and France and Canada are labelled as developing.

---

## 📓 Part 3: The notebook

The notebook works in these steps:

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

### 🧩 How it works

1. 37 countries are set aside for the final test.
2. Four models are compared on the other 146 countries.
3. The model with the lowest average error is chosen.
4. The chosen model is tested once on the 37 countries.

### 🏁 Results

Average error in years on the 146 countries:

| Model | New countries | Random rows |
| --- | ---: | ---: |
| Always guess the average | 7.75 | 7.66 |
| Linear regression | 3.24 | 3.02 |
| **Random forest (chosen)** | **2.06** | 1.26 |
| Gradient boosting | 2.09 | 1.24 |

🏆 **Final test on 37 new countries: R² = 0.925, average error 1.89 years.**

### 💡 What this means

- The error is larger than the notebook's 1.27 years because the test is harder, not because the model is worse.
- Random forest and gradient boosting are almost equal.
- The most important factors are adult mortality, income composition of resources and HIV/AIDS.
- Adult mortality is closely tied to how life expectancy is calculated, so its strong effect is expected.

---

## 💻 Part 5: The app

The app shows the data and the model in the browser, with no coding needed. It is built with Streamlit, and the menu on the left opens its five pages.

👉 **Open it here:** https://life-expectancy-team.streamlit.app/

The free hosting puts the app to sleep when nobody uses it for a while. If that happens, click the button on the page and wait a moment for it to start.

### 🌍 Page 1: Overview

![Overview page with a world map](docs/images/overview.png)

**Purpose:** a quick picture of life expectancy around the world.

- **Year slider:** changes the year for the key numbers, the map and the two country lists.
- **Key numbers:** the average across countries, the gap between the highest and lowest country, the number of countries with data, and the model's average error.
- **World map:** darker blue means a longer life expectancy. Point at a country to see its value.
- **Highest and lowest:** the top ten and bottom ten countries for the year.
- **Gap between country groups:** developed and developing countries from 2000 to 2015. The gap fell from 12.2 to 11.0 years.
- **Main findings:** the most important results in three sentences.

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
2. Change any of the six main factors: adult mortality, income composition of resources, HIV/AIDS, schooling, thinness at ages 5-9, and under-five deaths.
3. The estimate changes at once.

The page also shows:

- **Likely range:** the estimate plus or minus 3.1 years. For new countries, 8 in 10 estimates were this close.
- **Recorded value:** the real value, for comparison.
- **Effect chart:** how the estimate changes when only one factor changes.
- **Reset button:** returns to the country's real values.

The final model was trained on all countries with a recorded life expectancy, so its estimates here are often very close to the recorded values. The fair measure of quality is the 1.89-year error in Part 4.

### 📈 Page 4: Model

![Model page comparing four models](docs/images/model.png)

**Purpose:** show how good the model is and where it fails.

- **Final test:** average error, R² and the size of the test.
- **Model comparison:** the error of all four models for new countries and for random rows.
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
| ✅ Run the 16 automated checks | `python -m pytest` |

The app opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.

---

## 🔭 Part 7: Limitations and next steps

### 🚧 Limitations

- The results show links between measures, not causes. Changing one factor in real life may not change life expectancy in the same way.
- The model was not tested on future years.
- Suspicious values in the data were not corrected.
- Averages count every country equally, whatever its population.

### 🌱 Possible next steps

- Test the model on future years.
- Compare suspicious values with the original WHO data and correct them.
