import streamlit as st

pages = [
    st.Page(
        "pages/overview.py",
        title="Overview",
        default=True
    ),
    st.Page(
        "pages/prediction_explorer.py",
        title="Prediction Explorer"
    ),
    st.Page(
        "pages/model_performance.py",
        title="Model Performance"
    ),
    st.Page(
        "pages/dataset_size_analysis.py",
        title="Dataset Size Analysis"
    )
]

pg = st.navigation(pages)
pg.run()