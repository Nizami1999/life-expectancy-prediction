"""Interactive life expectancy app. Run with: streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="Life expectancy", page_icon=":material/monitor_heart:", layout="wide")

st.navigation(
    [
        st.Page("views/overview.py", title="Overview", icon=":material/public:", default=True),
        st.Page("views/explore.py", title="Explore", icon=":material/query_stats:"),
        st.Page("views/predict.py", title="Predict", icon=":material/tune:"),
        st.Page("views/model.py", title="Model", icon=":material/fact_check:"),
        st.Page("views/about.py", title="About", icon=":material/info:"),
    ]
).run()
