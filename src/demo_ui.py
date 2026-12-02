import streamlit as st

CALIBRATION_COLORS = {
    "uncalibrated": "#F59E0B",
    "sigmoid": "#3B82F6",
    "isotonic": "#14B8A6",
}
APPROACH_COLORS = {
    "Global": "#64748B",
    "Demographic": "#8B5CF6",
    "Global w/ Demographic Calibration": "#EC4899",
}
APPROACH_LABELS = {
    "Global": "Global",
    "Demographic": "Demographic",
    "Global w/ Demographic Calibration": "Global Group",
    "Global Group": "Global Group",
}
APPROACH_DESCRIPTIONS = {
    "Global": "Global training · Global calibration",
    "Demographic": "Subgroup training · Subgroup calibration",
    "Global Group": "Global training · Subgroup calibration",
}
METRIC_DESCRIPTIONS = {
    "Brier Score": "Lower is better. Measures overall probability prediction error, not calibration alone.",
    "ROC-AUC": "Higher is better. Measures how well the model ranks positive cases above negative cases.",
    "PR-AUC": "Higher is better. We report Average Precision, a summary of precision-recall performance.",
}


def configure_page(title):
    st.set_page_config(page_title=f"{title} | Diabetes Calibration", layout="wide", initial_sidebar_state="auto")
    st.markdown("""
    <style>
      .block-container {max-width: 1440px; padding-top: 4.5rem; padding-bottom: 2.5rem;}
      .research-eyebrow {font-size: .75rem; font-weight: 700; letter-spacing: .12em;
        text-transform: uppercase; color: #0d9488; margin-bottom: .35rem;}
      [data-testid="stMetric"] {padding: .65rem .8rem;}
      [data-testid="stCaptionContainer"] {line-height: 1.5;}
    </style>
    """, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("**Machine Learning Research Project**")
        st.caption("Demographic Diabetes Calibration")
        st.divider()
        st.caption("Research demo · CDC Diabetes Health Indicators")


def page_header(section, title, description):
    # Section names are fixed by the page, never supplied by a visitor.
    st.markdown(f'<div class="research-eyebrow">{section}</div>', unsafe_allow_html=True)
    st.title(title)
    st.write(description)


def section_header(title, description=None):
    st.subheader(title)
    if description:
        st.caption(description)


def format_group(value):
    return value.replace("_", " ").title()


def short_approach(value):
    return APPROACH_LABELS.get(value, value)


def style_chart(fig, height=420, legend_y=1.08, top=75, bottom=55):
    """Apply layout defaults without changing data or axis ranges."""
    fig.update_layout(
        height=height,
        margin=dict(l=45, r=24, t=top, b=bottom),
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(orientation="h", x=0.5, xanchor="center",
                    y=legend_y, yanchor="bottom", title_text=""),
        hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(automargin=True, showgrid=False)
    fig.update_yaxes(automargin=True, showgrid=True, gridcolor="rgba(148,163,184,0.22)", zeroline=False)
    return fig


def footer():
    st.divider()
    st.caption(DISCLAIMER)
