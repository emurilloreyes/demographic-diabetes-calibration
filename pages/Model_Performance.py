import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from sklearn.calibration import calibration_curve

from src.evaluation import (
    PREDICTIONS_PATH,
    DEMOGRAPHIC_GROUPS,
    APPROACH_FILES,
    ALGORITHMS,
    CALIBRATION_METHODS,
    evaluate_predictions,
    combine_results,
    compare_approaches
)

from src.demo_ui import configure_page, page_header



COLORS = {
    "uncalibrated": "#F59E0B",
    "sigmoid": "#3B82F6",
    "isotonic": "#14B8A6"
}

APPROACH_LABELS = {
    "Global": "Global",
    "Demographic": "Demographic",
    "Global w/ Demographic Calibration": "Global Group"
}

configure_page("Model Performance")
page_header("02 / Model Performance", "Model Performance",
            "Compare probability calibration and predictive performance across demographic populations.")


col1, col2, col3, col4 = st.columns(4)

with col1:
    algorithm = st.selectbox(
        "Algorithm",
        options=list(ALGORITHMS),
        format_func=ALGORITHMS.get
    )

with col2:
    category = st.selectbox(
        "Demographic Category",
        options=list(DEMOGRAPHIC_GROUPS),
        format_func=str.capitalize
    )

with col3:
    group = st.selectbox(
        "Demographic Subgroup",
        options=DEMOGRAPHIC_GROUPS[category],
        format_func=lambda x: x.replace("_", " ").title()
    )

with col4:
    strategy = st.selectbox(
        "Binning Strategy",
        options=["uniform", "quantile"],
        format_func=str.capitalize
    )


@st.cache_data
def load_group_predictions(category, group):

    predictions = {}

    for approach, pattern in APPROACH_FILES.items():

        filename = pattern.format(
            category=category,
            group=group
        )

        predictions[approach] = pd.read_csv(
            PREDICTIONS_PATH / filename
        )

    return predictions


predictions = load_group_predictions(category, group)

y_true = predictions["Global"]["y_true"]

col1, col2, col3 = st.columns(3)

st.subheader("Population Statistics")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Test Observations",
    f"{len(y_true):,}",
    border=True
)

col2.metric(
    "Positive Cases",
    f"{int(y_true.sum()):,}",
    border=True
)

col3.metric(
    "Positive Class Rate",
    f"{y_true.mean():.2%}",
    border=True
)

st.divider()


def calculate_axis_limit(predictions, algorithm, strategy):

    max_value = 0

    for df in predictions.values():

        for method in CALIBRATION_METHODS:

            column = f"{algorithm}_{method}"

            prob_true, prob_pred = calibration_curve(
                df["y_true"],
                df[column],
                n_bins=10,
                strategy=strategy
            )

            max_value = max(
                max_value,
                prob_true.max(),
                prob_pred.max()
            )

    # Add 10% padding and keep within valid probability bounds
    return min(1.0, max(0.1, max_value * 1.1))


def create_calibration_plot(df, algorithm, approach, strategy, axis_limit):

    fig = go.Figure()

    # Perfect calibration reference line
    fig.add_trace(
        go.Scatter(
            x=[0, axis_limit],
            y=[0, axis_limit],
            mode="lines",
            name="Perfect Calibration",
            showlegend=False,
            line=dict(color="gray", dash="dash", width=2)
        )
    )

    for method in CALIBRATION_METHODS:

        column = f"{algorithm}_{method}"

        prob_true, prob_pred = calibration_curve(
            df["y_true"],
            df[column],
            n_bins=10,
            strategy=strategy
        )

        fig.add_trace(
            go.Scatter(
                x=prob_pred,
                y=prob_true,
                mode="lines+markers",
                name=method.capitalize(),
                line=dict(color=COLORS[method], width=3),
                marker=dict(size=7)
            )
        )

    fig.update_layout(
        title=dict(
            text=APPROACH_LABELS.get(approach, approach),
            x=0.5,
            y=0.85
        ),
        xaxis=dict(
            title="Predicted Probability",
            range=[0, axis_limit],
            constrain="domain",
            tickformat=".0%"
        ),
        yaxis=dict(
            title="Fraction of Positives",
            range=[0, axis_limit],
            tickformat=".0%"
        ),
        height=460,
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.22,
            yanchor="bottom"
        ),
        margin=dict(l=55, r=20, t=95, b=55)
    )

    return fig


st.header("Calibration Curves")
st.caption("Ten bins per curve • shared probability axes across the three approaches.")

axis_limit = calculate_axis_limit(
    predictions,
    algorithm,
    strategy
)

columns = st.columns(3)

for col, (approach, df) in zip(columns, predictions.items()):

    with col:

        fig = create_calibration_plot(
            df,
            algorithm,
            approach,
            strategy,
            axis_limit
        )

        st.plotly_chart(fig, width="stretch")

st.caption(
    "Curves closer to the diagonal reference line indicate better probability calibration. "
    "Points above the line indicate underestimation, while points below indicate overestimation."
)

st.divider()


@st.cache_data
def get_evaluation_results(category, group):

    predictions = load_group_predictions(category, group)

    results = {}

    for approach, df in predictions.items():

        results[approach] = evaluate_predictions({
            category: {
                group: df
            }
        })

    return combine_results(results)


comparison = get_evaluation_results(category, group)

selected_results = comparison[
    comparison["Algorithm"] == ALGORITHMS[algorithm]
].copy()

st.header("Evaluation Metrics")

metrics_df = selected_results[
    [
        "Approach",
        "Calibration",
        "Brier Score",
        "ROC-AUC",
        "PR-AUC"
    ]
].copy()

metrics_df["Approach"] = metrics_df["Approach"].replace(APPROACH_LABELS)
metrics_df["Calibration"] = metrics_df["Calibration"].str.capitalize()

st.dataframe(
    metrics_df.style.format({
        "Brier Score": "{:.6f}",
        "ROC-AUC": "{:.4f}",
        "PR-AUC": "{:.4f}"
    }),
    hide_index=True,
    width="stretch"
)

st.markdown("""
- **Brier Score:** Measures probability prediction error. Lower values are better.
- **ROC-AUC:** Measures the model's ability to distinguish between positive and negative cases. Higher is better.
- **PR-AUC:** Measures precision-recall performance using Average Precision in our experiments. Higher is better.
""")

st.subheader("Metric Comparison")

metric = st.selectbox(
    "Evaluation Metric",
    options=["Brier Score", "ROC-AUC", "PR-AUC"]
)

fig = go.Figure()

for method in CALIBRATION_METHODS:

    subset = selected_results[
        selected_results["Calibration"] == method
    ].copy()

    subset["Approach"] = subset["Approach"].replace(APPROACH_LABELS)

    fig.add_trace(
        go.Bar(
            x=subset["Approach"],
            y=subset[metric],
            name=method.capitalize(),
            marker_color=COLORS[method],
            text=subset[metric].round(6),
            textposition="auto"
        )
    )

fig.update_layout(
    barmode="group",
    xaxis_title="Experimental Approach",
    yaxis_title=metric,
    height=450,
    legend=dict(
        orientation="h",
        x=0.5,
        xanchor="center",
        y=1.08,
        yanchor="bottom"
    ),
    margin=dict(l=50, r=20, t=60, b=50)
)

min_value = selected_results[metric].min()
max_value = selected_results[metric].max()

padding = max((max_value - min_value) * 0.15, 0.0001)

fig.update_yaxes(
    range=[
        max(0, min_value - padding),
        min(1, max_value + padding)
    ],
    tickformat=".4f"
)

st.plotly_chart(fig, width="stretch")

st.divider()

st.header("Improvement Over Global Models")

improvements = compare_approaches(selected_results)
improvements["Calibration"] = improvements["Calibration"].str.capitalize()

fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=improvements["Calibration"],
        y=improvements["Demographic BSS"],
        name="Demographic",
        marker_color="#8B5CF6"
    )
)

fig.add_trace(
    go.Bar(
        x=improvements["Calibration"],
        y=improvements["Demographic Calibration BSS"],
        name="Global Group",
        marker_color="#EC4899"
    )
)

fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="gray"
)

fig.update_layout(
    barmode="group",
    xaxis_title="Calibration Method",
    yaxis_title="Relative Brier Score Improvement",
    yaxis_tickformat=".2%",
    height=450,
    legend=dict(
        orientation="h",
        x=0.5,
        xanchor="center",
        y=1.08,
        yanchor="bottom"
    ),
    margin=dict(l=50, r=20, t=60, b=50)
)

st.caption(
    "Positive values indicate an improvement over the global model using the same calibration method. "
    "Negative values indicate worse performance, while zero indicates no change."
)

st.plotly_chart(fig, width="stretch")