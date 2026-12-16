"""Titik masuk aplikasi ML Studio.

Jalankan dengan:  streamlit run app.py
"""
import streamlit as st

from utils.ui import inject_css, sidebar_status

st.set_page_config(
    page_title="ML Studio",
    page_icon=":material/insights:",
    layout="wide",
)

for key, default in {
    "original_data": None,
    "processed_data": None,
    "df": None,
    "df_name": None,
    "supervised_results": None,
    "unsupervised_results": None,
    "history": [],
}.items():
    st.session_state.setdefault(key, default)

inject_css()
st.logo("assets/logo.svg", size="large")

pages = {
    "Menu": [
        st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("views/upload.py", title="Upload Data", icon=":material/upload_file:"),
    ],
    "Analisis": [
        st.Page("views/supervised.py", title="Supervised Learning", icon=":material/target:"),
        st.Page("views/clustering.py", title="Unsupervised Learning", icon=":material/bubble_chart:"),
    ],
    "Output": [
        st.Page("views/results.py", title="Results", icon=":material/summarize:"),
    ],
}

nav = st.navigation(pages)

# Status dataset selalu terlihat di sidebar
sidebar_status()

nav.run()
