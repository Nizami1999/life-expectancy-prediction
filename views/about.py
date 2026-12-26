import streamlit as st

from src.ui import get_metrics

metrics = get_metrics()
parameters = metrics["models"][metrics["best_model"]]["parameters"]

st.title("About this project")
st.markdown(
    f"""
This app presents a study of life expectancy with machine learning. It adds a fairer model test and an interactive
view to an earlier notebook.

### Data
- WHO-associated life expectancy dataset: 2,938 rows, 193 countries, 2000 to 2015.
- Ten countries have only one row and no recorded life expectancy, so the model uses 183 countries.
- Country averages are not weighted by population.

### Method
1. Set aside {metrics["test"]["countries"]} countries as a final test.
2. Tune and compare four models on the other {metrics["training"]["countries"]} countries, always testing on countries
   left out of training.
3. Choose the model with the lowest average error, then test it once on the {metrics["test"]["countries"]} countries.
4. Train the chosen model again on all countries for the Predict page.

The final model is a {metrics["best_model"].lower()} using {len(metrics["features"])} numeric factors. Its settings are
{", ".join(f"`{key} = {value}`" for key, value in parameters.items())}.

### Limitations
- The results show links between measures, not causes.
- The model was not tested on future years.
- Some source values look wrong, including sudden jumps in life expectancy, average BMI values above 80 and very small
  population figures. They were not corrected.
- "Developed" and "Developing" are the dataset's own labels, and some are surprising.

### Credits
The original notebook comes from
[Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects).
The code for this version is on [GitHub](https://github.com/Nizami1999/life-expectancy-prediction).
"""
)
