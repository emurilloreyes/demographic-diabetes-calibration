import streamlit as st
import pandas as pd

from src.inference import load_models, predict_patient

from src.input_schema import (
    YES_NO,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    MODEL_OPTIONS,
    DEMOGRAPHIC_OPTIONS
)

st.set_page_config(
    page_title="Diabetes Calibration Explorer",
    layout="wide"
)

st.title("Diabetes Calibration Explorer")

st.write("Explore how demographic-specific training and probability calibration affect model predictions.")

st.caption("Educational research project demo using hypothetical profiles. Not a medical diagnosis or prediction of future diabetes risk.")

@st.cache_resource
def get_models():
    return load_models()

artifacts = get_models()

with st.form("prediction_form"):
    st.subheader("Model Configuration")

    col1, col2 = st.columns(2)

    with col1:
        model_type = st.selectbox(
            "Machine Learning Model",
            options=list(MODEL_OPTIONS),
            format_func=MODEL_OPTIONS.get
        )

    with col2:
        category = st.selectbox(
            "Demographic Category",
            options=list(DEMOGRAPHIC_OPTIONS),
            format_func=DEMOGRAPHIC_OPTIONS.get
        )
    
    patient_features = {}

    st.subheader("Demographics and General Health")

    for feature, config in CATEGORICAL_FEATURES.items():
        
        options = config["options"]

        patient_features[feature] = st.selectbox(
            config["label"],
            options=list(options),
            format_func=options.get,
            key=feature
        )

    st.subheader("Physical and Mental Health")

    for feature, config in NUMERICAL_FEATURES.items():

        patient_features[feature] = st.number_input(
            config["label"],
            min_value=config["min"],
            max_value=config["max"],
            step=config["step"],
            value=25 if feature == "BMI" else 0,
            key=feature
        )

    st.subheader("Health History and Lifestyle")

    for feature, question in BINARY_FEATURES.items():

        patient_features[feature] = st.radio(
            question,
            options=list(YES_NO),
            format_func=YES_NO.get,
            horizontal=True,
            key=feature
        )

    submitted = st.form_submit_button(
        "Generate Predictions"
    )

if submitted:

    results = predict_patient(
        patient_features,
        artifacts,
        model_type=model_type,
        category=category
    )

    st.subheader("Prediction Results")

    group = results["group"]

    st.write(
        f"Demographic subgroup: "
        f"{group.replace('_', ' ').title()}"
    )

    predictions_df = pd.DataFrame.from_dict(
        results["predictions"],
        orient="index"
    )

    predictions_df = predictions_df[
        ["uncalibrated", "sigmoid", "isotonic"]
    ]

    predictions_df.columns = [
        "Uncalibrated",
        "Sigmoid",
        "Isotonic"
    ]

    st.table(
        predictions_df.style.format("{:.2%}")
    )