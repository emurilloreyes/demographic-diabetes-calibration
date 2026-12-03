from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation import (
    ALGORITHMS,
    CALIBRATION_METHODS,
    DEMOGRAPHIC_GROUPS,
    APPROACH_FILES
)

from src.demo_ui import (
    CALIBRATION_COLORS, APPROACH_COLORS, METRIC_DESCRIPTIONS,
    configure_page, page_header, section_header, format_group, short_approach,
    style_chart, footer,
)

configure_page("Dataset Size Analysis")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "results" / "learning_curves"

# Display constants
ALGORITHM_OPTIONS = list(ALGORITHMS.values())

AGE_GROUPS = DEMOGRAPHIC_GROUPS["age"]

APPROACHES = list(APPROACH_FILES.keys())

# Load saved experiment results
@st.cache_data
def load_learning_curve_results():

    training_results = pd.read_csv(
        RESULTS_PATH / "training_results.csv"
    )

    calibration_results = pd.read_csv(
        RESULTS_PATH / "calibration_results.csv"
    )

    subgroup_bss = pd.read_csv(
        RESULTS_PATH / "subgroup_bss.csv"
    )

    return training_results, calibration_results, subgroup_bss


# Aggregate results across sampling seeds
def aggregate_results(data, group_columns, metric):

    summary = (
        data.groupby(group_columns)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    return summary.sort_values("Fraction")

def aggregate_sample_counts(data):

    summary = (
        data.groupby(["Fraction", "Approach"])[
            ["Train N", "Calibration N", "Calibration positives"]
        ]
        .mean()
        .reset_index()
    )

    return summary


# Generate absolute and relative performance learning curves
def plot_performance_curves(
    summary,
    experiment,
    metric,
    relative=False
):

    value_format = ":.2%" if relative else ":.6f"

    fig = px.line(
        summary,
        x="Fraction",
        y="mean",
        color="Approach",
        facet_col="Calibration",
        error_y="std",
        markers=True,
        log_x=True,
        color_discrete_map=APPROACH_COLORS,
        category_orders={
            "Calibration": CALIBRATION_METHODS,
            "Approach": APPROACHES
        },
        labels={
            "Fraction": f"{experiment} Dataset Retained",
            "mean": metric,
            "std": "Standard Deviation",
            "count": "Number of Runs",
            "Train N": "Mean training samples",
            "Calibration N": "Mean calibration samples",
            "Calibration positives": "Mean positive calibration samples",
        },
        hover_data={
            "Fraction": ":.1%",
            "mean": value_format,
            "std": value_format,
            "count": True,
            "Train N": ":,.0f",
            "Calibration N": ":,.0f",
            "Calibration positives": ":,.0f",
        }
    )

    fractions = sorted(summary["Fraction"].unique())

    fig.update_xaxes(
        tickvals=fractions,
        ticktext=[
            f"{fraction * 100:g}%"
            for fraction in fractions
        ]
    )

    # Simplify subplot titles
    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.split("=")[-1].capitalize()
        )
    )

    fig.update_traces(
        line=dict(width=2),
        marker=dict(size=7)
    )

    fig.update_layout(
        height=450,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.12,
            xanchor="center",
            x=0.5
        ),
        legend_title_text="",
        margin=dict(l=20, r=20, t=80, b=20)
    )

    for trace in fig.data:
        trace.name = short_approach(trace.name)

    # Format relative improvement curves as percentages
    if relative:
        fig.update_yaxes(
            tickformat=".1%"
        )

        # Zero represents the matching global baseline
        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#94A3B8",
            line_width=1.5
        )

    return style_chart(fig, height=450, top=90)

def plot_calibration_method_curves(summary):

    fig = px.line(
        summary,
        x="Fraction",
        y="mean",
        color="Calibration",
        facet_col="Approach",
        error_y="std",
        markers=True,
        log_x=True,
        color_discrete_map=CALIBRATION_COLORS,
        category_orders={
            "Calibration": CALIBRATION_METHODS,
            "Approach": APPROACHES
        },
        labels={
            "Fraction": "Calibration Dataset Retained",
            "mean": "Brier Score",
            "std": "Standard Deviation",
            "count": "Number of Runs",
            "Train N": "Mean training samples",
            "Calibration N": "Mean calibration samples",
            "Calibration positives": "Mean positive calibration samples",
        },
        hover_data={
            "Fraction": ":.1%",
            "mean": ":.6f",
            "std": ":.6f",
            "count": True,
            "Train N": ":,.0f",
            "Calibration N": ":,.0f",
            "Calibration positives": ":,.0f",
        }
    )

    fractions = sorted(summary["Fraction"].unique())

    fig.update_xaxes(
        tickvals=fractions,
        ticktext=[
            f"{fraction * 100:g}%"
            for fraction in fractions
        ]
    )

    approach_titles = {approach: short_approach(approach) for approach in APPROACHES}

    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=approach_titles[
                annotation.text.split("=")[-1]
            ]
        )
    )

    fig.update_traces(
        line=dict(width=2),
        marker=dict(size=7)
    )

    fig.update_layout(
        height=450,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.12,
            xanchor="center",
            x=0.5
        ),
        legend_title_text="",
        margin=dict(l=20, r=20, t=80, b=20)
    )

    for trace in fig.data:
        trace.name = trace.name.capitalize()
    return style_chart(fig, height=450, top=90)

# Page introduction
page_header("03 / Learning curve experiments", "Dataset Size Analysis",
            "Explore how training and calibration sample sizes affect probability prediction performance and demographic specialization.")

# Load experiment data
try:
    training_results, calibration_results, subgroup_bss = (
        load_learning_curve_results()
    )

except FileNotFoundError as error:
    st.error(
        f"Could not locate experiment results: {error.filename}"
    )
    st.stop()


# Experiment configuration
section_header("Experiment configuration", "Learning curve experiments use age subgroups only.")

with st.container(border=True):
    experiment = st.radio(
        "Dataset Size Experiment",
        options=["Training", "Calibration"],
        format_func=lambda x: f"{x} Dataset Size",
        horizontal=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        algorithm = st.selectbox(
            "Algorithm",
            ALGORITHM_OPTIONS
        )

    with col2:
        group = st.selectbox(
            "Age Subgroup",
            AGE_GROUPS,
            format_func=format_group
        )

    with col3:
        metric = st.selectbox(
            "Performance Metric",
            ["Brier Score", "ROC-AUC", "PR-AUC"]
        )


# Select the corresponding experiment results
if experiment == "Training":
    st.info(
        "Training dataset size varies while the calibration "
        "and test datasets remain fixed."
    )

    results = training_results

else:
    st.info(
        "Calibration dataset size varies while the fitted "
        "base models and test datasets remain fixed."
    )

    results = calibration_results


# Filter results by algorithm and age subgroup
filtered_results = results[
    (results["Algorithm"] == algorithm) &
    (results["Group"] == group)
].copy()

filtered_bss = subgroup_bss[
    (subgroup_bss["Experiment"] == experiment) &
    (subgroup_bss["Algorithm"] == algorithm) &
    (subgroup_bss["Group"] == group)
].copy()

if filtered_results.empty or filtered_bss.empty:
    st.warning(
        "No experiment results are available for this selection."
    )
    st.stop()


# Aggregate absolute performance across seeds
performance_summary = aggregate_results(
    filtered_results,
    ["Fraction", "Approach", "Calibration"],
    metric
)

sample_counts = aggregate_sample_counts(filtered_results)

performance_summary = performance_summary.merge(
    sample_counts,
    on=["Fraction", "Approach"],
    how="left"
)

# Aggregate relative Brier Score improvements across seeds
demographic_bss_summary = aggregate_results(
    filtered_bss,
    ["Fraction", "Calibration"],
    "Demographic BSS"
)

global_group_bss_summary = aggregate_results(
    filtered_bss,
    ["Fraction", "Calibration"],
    "Demographic Calibration BSS"
)


# Combine relative improvements into a single DataFrame
bss_summary = pd.concat([
    demographic_bss_summary.assign(
        Approach="Demographic"
    ),
    global_group_bss_summary.assign(
        Approach="Global w/ Demographic Calibration"
    )
], ignore_index=True)

bss_summary = bss_summary.merge(
    sample_counts,
    on=["Fraction", "Approach"],
    how="left"
)

st.divider()

st.subheader(f"{experiment} Dataset Size Learning Curves")

st.markdown(
    "Compare the performance of global and demographic-specific "
    "approaches as the amount of available data increases."
)

fig = plot_performance_curves(
    performance_summary,
    experiment,
    metric
)

st.plotly_chart(fig, width="stretch")

st.caption(
    "Each point represents the mean across sampling runs. "
    "Error bars represent one standard deviation. "
    "The 100% dataset endpoint was evaluated once."
)

st.caption(METRIC_DESCRIPTIONS[metric])
st.caption("Hover over points to see the mean sample counts across runs. Equal fractions can represent different absolute sample sizes.")



st.divider()

st.subheader("Relative Brier Score Improvement")

st.markdown(
    "Explore how the advantage of demographic-specific "
    "training and calibration changes as more data "
    "becomes available."
)

bss_fig = plot_performance_curves(
    bss_summary,
    experiment,
    "Relative Brier Score Improvement",
    relative=True
)

st.plotly_chart(bss_fig, width="stretch")

st.caption(
    "Positive values indicate better probability prediction "
    "accuracy than the corresponding global model. Negative "
    "values indicate worse performance. Error bars represent "
    "one standard deviation across sampling runs."
)



if experiment == "Calibration":

    st.divider()

    st.subheader("Calibration Method Comparison")

    st.markdown(
        "Explore how the effectiveness of sigmoid and "
        "isotonic calibration changes as more calibration "
        "data becomes available."
    )

    calibration_summary = aggregate_results(
        filtered_results,
        ["Fraction", "Approach", "Calibration"],
        "Brier Score"
    )

    calibration_summary = calibration_summary.merge(
        sample_counts,
        on=["Fraction", "Approach"],
        how="left"
    )

    calibration_fig = plot_calibration_method_curves(
        calibration_summary
    )

    st.plotly_chart(
        calibration_fig,
        width="stretch"
    )

    st.caption(
        "Base models and test datasets remain fixed. "
        "Only the amount of calibration data changes. "
        "Error bars represent one standard deviation "
        "across sampling runs."
    )


st.divider()

st.subheader("Detailed experiment results")

st.markdown(
    "Here you can view the actual sample sizes and performance metrics "
    "used in each experimental condition."
)

with st.expander("Dataset Sample Sizes"):

    sample_table = sample_counts.copy()
    sample_table["Approach"] = sample_table["Approach"].map(short_approach)

    sample_table["Fraction"] = sample_table["Fraction"].apply(
        lambda x: f"{x:.1%}"
    )

    st.dataframe(
        sample_table,
        hide_index=True,
        width="stretch",
        column_config={
            "Fraction": "Dataset Retained",
            "Approach": "Experimental Approach",
            "Train N": st.column_config.NumberColumn(
                "Training Samples",
                format="%.0f"
            ),
            "Calibration N": st.column_config.NumberColumn(
                "Calibration Samples",
                format="%.0f"
            ),
            "Calibration positives": st.column_config.NumberColumn(
                "Positive Calibration Samples",
                format="%.0f"
            )
        }
    )

    st.caption(
        "Sample counts are averaged across sampling runs. "
        "Equal dataset fractions do not necessarily represent "
        "equal absolute sample sizes across approaches."
    )


with st.expander("Performance Results by Sampling Run"):

    detailed_results = filtered_results[
        [
            "Fraction",
            "Seed",
            "Approach",
            "Calibration",
            "Train N",
            "Calibration N",
            "Calibration positives",
            "Brier Score",
            "ROC-AUC",
            "PR-AUC"
        ]
    ].sort_values(
        ["Fraction", "Approach", "Calibration", "Seed"]
    )

    display_results = detailed_results.copy()
    display_results["Approach"] = display_results["Approach"].map(short_approach)
    display_results["Calibration"] = display_results["Calibration"].str.capitalize()

    st.dataframe(
        display_results,
        hide_index=True,
        width="stretch",
        column_config={
            "Fraction": st.column_config.NumberColumn(
                "Dataset Retained",
                format="percent"
            ),
            "Brier Score": st.column_config.NumberColumn(
                "Brier Score",
                format="%.6f"
            ),
            "ROC-AUC": st.column_config.NumberColumn(
                "ROC-AUC",
                format="%.6f"
            ),
            "PR-AUC": st.column_config.NumberColumn(
                "PR-AUC",
                format="%.6f"
            )
        }
    )

    st.download_button(
        label="Download Experiment Results",
        data=detailed_results.to_csv(index=False),
        file_name=f"{experiment.lower()}_{algorithm.replace(' ', '_')}_{group}.csv",
        mime="text/csv"
    )

st.divider()

st.subheader("Research Findings")

st.markdown("""
Our experiments investigate whether the benefits of
demographic-specific training and calibration diminish
as more data becomes available.

The results only partially support our original hypothesis:

- Calibration improves probability prediction accuracy
  for some models more than others.

- Demographic-specific training and calibration generally
  provide marginal and inconsistent improvements.

- Larger training datasets can help demographic-specific
  models overcome their sample-size disadvantage.

- The effectiveness of demographic specialization depends
  on the algorithm, demographic population, dataset size,
  and calibration method.

Overall, demographic specialization is not universally
beneficial and should be evaluated individually rather
than assumed to improve model performance.
""")

with st.expander("Experimental Limitations"):

    st.markdown("""
    - **Unequal sample sizes:** Global and demographic-specific
      approaches use equal dataset fractions, but different
      absolute numbers of observations.

    - **Limited demographic scope:** Dataset size experiments
      focus exclusively on age subgroups. Findings may not
      generalize to sex, income, or education.

    - **Sampling variability:** Each partial dataset fraction
      was evaluated using three sampling seeds. Standard
      deviations describe variability across these runs,
      not statistical confidence intervals.

    - **Fixed test dataset:** All dataset size experiments
      reuse the same test observations.

    - **Evaluation metric:** Brier Score measures overall
      probability prediction accuracy, not calibration alone.
    """)

