import streamlit as st

from src.demo_ui import configure_page, page_header, section_header, footer

configure_page("Overview")
page_header(
    "Eduardo Murillo Reyes · Raymond Yu · Zaid Khan",
    "Demographic Diabetes Calibration",
    "An investigation into how demographic-specific training and probability calibration "
    "affect the reliability of diabetes predictions.",
)


with st.container(border=True):
    section_header("Research question")
    st.write(
        "Does training or calibrating machine learning models on specific demographic "
        "populations improve probability prediction reliability compared to globally "
        "trained and calibrated models?"
    )
    st.caption("Extending Niculescu-Mizil & Caruana (2005), Predicting Good Probabilities with Supervised Learning.")

section_header("Study at a glance")
for col, (label, value, detail) in zip(st.columns(4), [
    ("Input features", "21", "CDC Diabetes Health Indicators"),
    ("Algorithms", "3", "Logistic regression, boosting, Naive Bayes"),
    ("Approaches", "3", "Global, Demographic, Global Group"),
    ("Demographic categories", "4", "Sex, age, income, education"),
]):
    with col:
        with st.container(border=True):
            st.metric(label, value)
            st.caption(detail)

st.divider()
section_header("Explore the research", "Choose a page to investigate the experimental results.")
for col, (title, detail, path, number) in zip(st.columns(3), [
    ("Prediction Explorer", "Build a hypothetical profile and compare nine model outputs.", "pages/prediction_explorer.py", "01"),
    ("Model Performance", "Inspect calibration curves, evaluation metrics and relative improvements.", "pages/model_performance.py", "02"),
    ("Dataset Size Analysis", "Explore training and calibration learning curves across age groups.", "pages/dataset_size_analysis.py", "03"),
]):
    with col:
        with st.container(border=True):
            st.caption(f"RESEARCH VIEW {number}")
            st.subheader(title)
            st.write(detail)
            st.page_link(path, label=f"Open {title}")

st.divider()
section_header("Experimental design")
left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("**Dataset and models**")
        st.write("CDC Diabetes Health Indicators · UCI dataset 891 · Target: Diabetes_binary")
        st.markdown("- Logistic Regression (StandardScaler)\n- Gradient Boosting\n- Gaussian Naive Bayes")
        st.markdown("**Calibration methods**")
        st.write("Uncalibrated baseline, Platt scaling (sigmoid), and isotonic regression.")
with right:
    with st.container(border=True):
        st.markdown("**Stratified dataset split**")
        st.caption("Training 60% · Calibration 20% · Testing 20%")
        st.markdown("""
        <div style="display:flex; height:16px; border-radius:6px; overflow:hidden; margin:12px 0;">
          <div style="width:60%; background:#3B82F6;"></div><div style="width:20%; background:#14B8A6;"></div><div style="width:20%; background:#64748B;"></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("- **Training:** Fit the base models.\n- **Calibration:** Fit probability transformations.\n- **Testing:** Evaluate on held-out observations.")
        st.caption("Random state: 42")

section_header("Three experimental approaches")
for col, (title, train, cal) in zip(st.columns(3), [
    ("Global", "Entire training set", "Entire calibration set"),
    ("Demographic", "Demographic subgroup", "Demographic subgroup"),
    ("Global Group", "Entire training set", "Demographic subgroup"),
]):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption("TRAINING")
            st.write(train)
            st.caption("CALIBRATION")
            st.write(cal)

st.divider()
section_header("Key findings")
st.markdown("""
- Probability calibration improves some models more than others.
- Demographic-specific training and calibration generally provide marginal and inconsistent improvements.
- Larger training datasets can help demographic-specific models overcome their sample-size disadvantage.
- The effectiveness of specialization depends on the algorithm, demographic population, dataset size, and calibration method.
""")
st.info("Demographic specialization is not universally beneficial. Its effectiveness should be evaluated for each experimental condition.")

