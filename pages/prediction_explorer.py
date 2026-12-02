import pandas as pd
import plotly.express as px
import streamlit as st

from src.inference import load_models, predict_patient
from src.input_schema import (
    YES_NO, BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    MODEL_OPTIONS, DEMOGRAPHIC_OPTIONS,
)
from src.demo_ui import (
    CALIBRATION_COLORS, APPROACH_DESCRIPTIONS, configure_page,
    page_header, section_header, short_approach, format_group, style_chart, footer,
)

configure_page("Prediction Explorer")
page_header("01 / Interactive inference", "Prediction Explorer",
            "Explore how demographic-specific training and calibration change model outputs for a hypothetical profile.")



@st.cache_resource
def get_models():
    return load_models()


def render_categorical_inputs(features, patient_features, columns=3):
    slots = st.columns(columns)
    for i, (feature, config) in enumerate(features.items()):
        with slots[i % columns]:
            options = config["options"]
            patient_features[feature] = st.selectbox(
                config["label"], options=list(options), format_func=options.get, key=feature,
            )


def render_numerical_inputs(features, patient_features):
    slots = st.columns(3)
    for i, (feature, config) in enumerate(features.items()):
        with slots[i % 3]:
            patient_features[feature] = st.number_input(
                config["label"], min_value=config["min"], max_value=config["max"],
                step=config["step"], value=25 if feature == "BMI" else 0, key=feature,
            )


def render_binary_inputs(features, patient_features):
    slots = st.columns(3)
    for i, (feature, question) in enumerate(features.items()):
        with slots[i % 3]:
            patient_features[feature] = st.radio(
                question, options=list(YES_NO), format_func=YES_NO.get,
                horizontal=True, key=feature,
            )


# Group by known CDC feature names for display only. Any extra schema keys
# automatically appear in the remaining section, so no inputs are dropped.
def split_binary_features():
    groups = [
        ("Health history", {"HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk"}),
        ("Lifestyle and access to care", {"Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost"}),
    ]
    remaining = dict(BINARY_FEATURES)
    sections = []
    for label, names in groups:
        selected = {key: remaining.pop(key) for key in list(remaining) if key in names}
        if selected:
            sections.append((label, selected))
    if remaining:
        sections.append(("Additional health indicators", remaining))
    return sections


def show_results(results, model_label, category_label):
    section_header("Prediction results", "All nine outputs are for the same submitted profile.")
    cols = st.columns(3)
    for col, label, value in zip(cols, ["Algorithm", "Category", "Matched subgroup"],
                                 [model_label, category_label, format_group(results["group"])]):
        with col:
            with st.container(border=True):
                st.caption(label)
                st.markdown(f"**{value}**")

    methods = list(CALIBRATION_COLORS)
    predictions = pd.DataFrame.from_dict(results["predictions"], orient="index")[methods]
    predictions.index = predictions.index.map(short_approach)
    predictions.index.name = "Approach"

    chart_data = predictions.reset_index().melt(id_vars="Approach", var_name="Calibration", value_name="Probability")
    fig = px.bar(
        chart_data, x="Approach", y="Probability", color="Calibration", barmode="group",
        color_discrete_map=CALIBRATION_COLORS,
        category_orders={"Approach": list(predictions.index), "Calibration": methods},
        labels={"Probability": "Predicted P(Diabetes_binary = 1)"},
        hover_data={"Probability": ":.2%"},
    )
    fig.update_traces(texttemplate="%{y:.1%}", textposition="auto")
    for trace in fig.data:
        trace.name = trace.name.capitalize()
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(style_chart(fig, height=420), width="stretch")
    st.caption("Fixed 0–100% scale. Higher or lower individual predictions do not establish that a model is better calibrated.")

    display = predictions.rename(columns=str.capitalize).reset_index()
    st.dataframe(display, hide_index=True, width="stretch", column_config={
        method.capitalize(): st.column_config.NumberColumn(method.capitalize(), format="percent")
        for method in methods
    })
    with st.expander("How to interpret the predictions"):
        for approach, description in APPROACH_DESCRIPTIONS.items():
            st.markdown(f"**{approach}:** {description}.")
        st.write("These values estimate the dataset's diabetes-positive class for the entered feature profile.")


with st.form("prediction_form"):
    section_header("1 · Model configuration", "Choose the algorithm and demographic category to compare.")
    left, right = st.columns(2)
    with left:
        model_type = st.selectbox("Machine Learning Model", options=list(MODEL_OPTIONS), format_func=MODEL_OPTIONS.get)
    with right:
        category = st.selectbox("Demographic Category", options=list(DEMOGRAPHIC_OPTIONS), format_func=DEMOGRAPHIC_OPTIONS.get)

    patient_features = {}
    st.divider()
    section_header("2 · Hypothetical profile", "All feature values retain the dataset's original encoding.")
    with st.expander("Demographics and general health", expanded=True):
        render_categorical_inputs(CATEGORICAL_FEATURES, patient_features)
    with st.expander("Physical and mental health", expanded=True):
        render_numerical_inputs(NUMERICAL_FEATURES, patient_features)
    for label, features in split_binary_features():
        with st.expander(label, expanded=True):
            render_binary_inputs(features, patient_features)
    st.caption("Review the default values or edit the hypothetical profile before submitting.")
    submitted = st.form_submit_button("Generate Predictions", type="primary", width="stretch")

if submitted:
    st.session_state.pop("demo_prediction_result", None)
    try:
        with st.spinner("Generating predictions from saved models..."):
            results = predict_patient(patient_features, get_models(), model_type=model_type, category=category)
        st.session_state["demo_prediction_result"] = (results, MODEL_OPTIONS[model_type], DEMOGRAPHIC_OPTIONS[category])
    except (FileNotFoundError, KeyError, ValueError) as error:
        st.error(f"Predictions are unavailable for this selection: {error}")

st.divider()
if "demo_prediction_result" in st.session_state:
    st.caption("Results reflect the most recently submitted profile. Submit again after editing inputs.")
    show_results(*st.session_state["demo_prediction_result"])
else:
    st.info("Complete the profile and select Generate Predictions to see all nine model outputs.")
