import streamlit as st

from src.ui import get_metrics

metrics = get_metrics()
parameters = metrics["models"][metrics["main_model"]]["parameters"]
settings = "Its settings are " + ", ".join(f"`{k} = {v}`" for k, v in parameters.items()) + "." if parameters else ""

st.title("About this project")
st.markdown(
    f"""
This app presents a study of life expectancy with machine learning. It adds a fairer model test and an interactive
view to an earlier notebook.

### Data
The app uses official figures for 183 countries from 2000 to 2023:

- [World Health Organization](https://www.who.int/data/gho): life expectancy, adult mortality, alcohol, obesity and thinness
- [World Bank](https://data.worldbank.org): GDP, population, health spending, vaccination, HIV, tuberculosis, anaemia,
  water, sanitation, births, internet use, under-five mortality and income groups
- [UN Development Programme](https://hdr.undp.org/data-center): schooling

Country averages are not weighted by population. The original notebook uses an older dataset, so its results differ.

### Method
1. Set aside {metrics["test"]["countries"]} countries as a final test.
2. Tune and compare four models on the other {metrics["training"]["countries"]} countries, always testing on countries
   left out of training.
3. Test the main model, {metrics["main_model"].lower()}, on the {metrics["test"]["countries"]} countries.
4. Train it again on all countries for the Predict page.

The final model is a {metrics["main_model"].lower()} using {len(metrics["features"])} numeric factors.
{settings}

### Limitations
- The results show links between measures, not causes.
- The model does not know about sudden events such as wars, disasters and pandemics.
- The model was not tested separately on future years.
- Some values are missing, mostly for HIV and hepatitis B vaccination. Gaps are filled from
  the same country's other years, or with the middle value of all countries if it has none.
- Many official figures are estimates and can be revised.

### Credits
The original notebook comes from
[Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects).
The code for this version is on [GitHub](https://github.com/Nizami1999/life-expectancy-prediction).
"""
)
