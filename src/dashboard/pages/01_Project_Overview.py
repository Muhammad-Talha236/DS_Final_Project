"""Page 1: Project Overview."""

import sys
from pathlib import Path
import plotly.express as px
import pandas as pd
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from utils.data_loader import load_feature_config, load_reports  # noqa: E402

st.set_page_config(page_title="Project Overview", page_icon="🏠", layout="wide")
st.title("Project Overview — Home Credit Default Risk Prediction")

st.markdown(
    """
**Course:** Data Science — Fall 2026 (FAST-NUCES, Department of Computer Science)  
**Instructors:** Dr. Rabia Maqsood, Mrs. Faryal Saud  
**Team Members:** Faiza Ali (`F230739`) & Muhammad Talha (`F230615`)

Financial institutions routinely evaluate loan applicants who lack traditional credit bureau histories.
This project builds a leak-free, end-to-end binary classification pipeline to predict whether an applicant
will face payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`).
"""
)

st.subheader("Key Dataset & Split Metrics")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Raw Train Records", "307,511", "122 raw columns")
k2.metric("Train Split (70%)", "215,257", "17,377 defaults (8.07%)")
k3.metric("Validation Split (15%)", "46,127", "3,724 defaults (8.07%)")
k4.metric("Held-Out Test (15%)", "46,127", "3,724 defaults (8.07%)")
k5.metric("Kaggle Inference", "48,744", "Unlabelled (separate)")

cfg = load_feature_config()
col_l, col_r = st.columns(2)

with col_l:
    st.subheader("TARGET Class Distribution (application_train.csv)")
    class_df = pd.DataFrame({
        "Class": ["0 — Repaid on Time", "1 — Payment Difficulties"],
        "Applications": [282686, 24825],
        "Percentage": [91.93, 8.07],
    })
    fig_cls = px.bar(
        class_df,
        x="Class",
        y="Applications",
        text="Percentage",
        color="Class",
        color_discrete_sequence=["#2B7BBA", "#D95F02"],
    )
    fig_cls.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_cls.update_layout(showlegend=False, height=360, yaxis_title="Number of Applications")
    st.plotly_chart(fig_cls, use_container_width=True)

with col_r:
    st.subheader("Feature Partitioning (Phase 3)")
    feat_df = pd.DataFrame({
        "Group": [
            "Skewed Numeric (log1p + RobustScaler)",
            "Standard Numeric (RobustScaler)",
            "Low-Card Categorical (OneHotEncoder)",
            "High-Card Categorical (TargetEncoder cv=5)",
        ],
        "Count": [
            len(cfg["skewed_num_cols"]),
            len(cfg["standard_num_cols"]),
            len(cfg["low_card_cat_cols"]),
            len(cfg["high_card_cat_cols"]),
        ],
    })
    fig_ft = px.bar(
        feat_df,
        y="Group",
        x="Count",
        orientation="h",
        text="Count",
        color="Group",
        color_discrete_sequence=["#1B365D", "#2B7BBA", "#1B9E77", "#D95F02"],
    )
    fig_ft.update_traces(textposition="outside")
    fig_ft.update_layout(showlegend=False, height=360, xaxis_title="Input Predictors (Total = 140)", yaxis_title="")
    st.plotly_chart(fig_ft, use_container_width=True)

st.subheader("Project Lifecycle Progress")
phases_df = pd.DataFrame([
    {"Phase": "Phase 1 — Data Cleaning", "Notebook": "01_data_cleaning.ipynb", "Status": "Completed", "Key Output": "70/15/15 stratified splits, DAYS_EMPLOYED_ANOM, positive *_YEARS"},
    {"Phase": "Phase 2 — EDA & Statistical Testing", "Notebook": "02_eda.ipynb", "Status": "Completed", "Key Output": "Univariate/bivariate risk profiles, Chi-Square & Mann-Whitney U tests"},
    {"Phase": "Phase 3 — Feature Engineering", "Notebook": "03_feature_engineering.ipynb", "Status": "Completed", "Key Output": "8 domain ratios, 5 missing indicators, unfitted ColumnTransformers"},
    {"Phase": "Phase 4 — Classification Modeling", "Notebook": "04_modeling.ipynb", "Status": "Completed", "Key Output": "OLS diagnostic + 5 models tuned via 5-fold Stratified CV"},
    {"Phase": "Phase 5 — Model Evaluation", "Notebook": "05_model_evaluation.ipynb", "Status": "Completed", "Key Output": "L1 Lasso (C=0.1) @ 0.67 locked & verified on held-out test"},
    {"Phase": "Phase 6 — Reporting & Viva", "Notebook": "reports/ & slides/", "Status": "Completed", "Key Output": "Consolidated report, viva presentation, and interactive dashboard"},
])
st.dataframe(phases_df, use_container_width=True, hide_index=True)
