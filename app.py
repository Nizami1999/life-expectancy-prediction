"""Interactive life expectancy app. Run with: streamlit run app.py"""

import streamlit as st

from src.i18n import language_switch, remember_in_link, t

st.set_page_config(page_title="Life expectancy", page_icon=":material/monitor_heart:", layout="wide")
language_switch()

page = st.navigation(
    [
        st.Page("views/overview.py", title=t("Overview", "Genel bakış"), icon=":material/public:", default=True),
        st.Page("views/explore.py", title=t("Explore", "Keşfet"), icon=":material/query_stats:"),
        st.Page("views/predict.py", title=t("Predict", "Tahmin"), icon=":material/tune:"),
        st.Page("views/model.py", title=t("Model", "Model"), icon=":material/fact_check:"),
        st.Page("views/about.py", title=t("About", "Hakkında"), icon=":material/info:"),
    ]
)
remember_in_link()
page.run()
