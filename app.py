import streamlit as st

st.set_page_config(
    page_title="Diabetes Calibration Explorer",
    layout="wide"
)

st.title("Demographic Diabetes Calibration")

st.write("An investigation into how demographic-specific training and probability calibration affect the reliability of diabetes predictions.")

st.caption("Eduardo Murillo Reyes | Raymond Yu | Zaid Khan")

st.divider()

st.header("Research Question")
st.write("Does training or calibrating machine learning models on specific demographic populations improve probability prediction reliability compared "
         "to globally trained and calibrated models?")

st.subheader("Machine Learning Models")
st.markdown("""
- Logistic Regression
- Gradient Boosting
- Naive Bayes
""")

st.subheader("Calibration Methods")
st.markdown("""
- Platt Scaling (Sigmoid)
- Isotonic Regression
""")

st.subheader("Dataset Splitting")

col1, col2, col3 = st.columns(3)

col1.metric("Training", "60%")
col2.metric("Calibration", "20%")
col3.metric("Testing", "20%")

st.divider()

st.header("Experimental Approaches")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Global")
    st.write("Models trained and calibrated using the entire corresponding dataset.")

with col2:
    st.subheader("Demographic")
    st.write("Models trained and calibrated separately for each demographic subgroup.")

with col3:
    st.subheader("Global Group")
    st.write("Globally trained models calibrated separately for each demographic subgroup.")

st.divider()

st.header("Key Findings")

st.markdown("""
- Probability calibration improves some models more than others.
- Demographic-specific training and calibration provide
  marginal and inconsistent improvements.
- Larger training datasets can help demographic-specific
  models overcome their sample-size disadvantage.
- The effectiveness of specialization depends on the
  underlying algorithm, demographic population, and
  calibration method.
""")


st.divider()

st.header("Explore Our Results")

st.page_link(
    "pages/prediction_explorer.py",
    label="Prediction Explorer"
)

st.page_link(
    "pages/model_performance.py",
    label="Model Performance"
)

st.page_link(
    "pages/dataset_size_analysis.py",
    label="Dataset Size Analysis"
)
