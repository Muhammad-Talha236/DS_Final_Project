"""Main entry point for the Home Credit Default Risk Prediction Streamlit Dashboard."""

import sys
from pathlib import Path
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from utils.data_loader import load_reports  # noqa: E402

st.set_page_config(
    page_title="Home Credit Default Risk Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Home Credit Default Risk Prediction")
st.caption("FAST-NUCES Data Science Final Project (Fall 2026)  |  Faiza Ali (F230739) & Muhammad Talha (F230615)")

st.markdown(
    """
Welcome to the interactive **Loan Default Prediction Dashboard**. This application integrates directly with the
completed Phases 1–5 machine learning pipeline without retraining models or introducing data leakage.

Use the **sidebar navigation** to explore each module:
- **01 Project Overview:** Dataset summary, 70/15/15 split breakdown, class imbalance, and lifecycle status.
- **02 Notebook Viewer:** Upload any `.ipynb` file (or inspect project notebooks `01`–`05`) with **read-only, zero-execution security**—rendering Markdown, syntax-highlighted code, tables, and saved plots.
- **03 Dataset Explorer:** Inspect `data/raw/` and `data/processed/` files, dimensions, dtypes, missingness, descriptive stats, filtering, and CSV downloads.
- **04 Model Performance:** Compare all 5 trained models across 5-fold CV, validation, and post-lock held-out test metrics, ROC/PR curves, confusion matrices, and threshold analysis.
- **05 Prediction:** Run educational default-risk predictions using the existing saved `ColumnTransformer` + classifier pipelines.
"""
)

try:
    reports = load_reports()
    mc = reports["model_comparison"]
    best = mc.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Applications", "307,511", "8.07% Default Rate")
    c2.metric("Engineered Features", "140", "195 After Encoding")
    c3.metric("Selected Model", "L1 Lasso (C=0.1)", f"CV AUC {best['CV_ROC_AUC_Mean']:.4f}")
    c4.metric("Locked Test ROC-AUC", f"{best['Test_ROC_AUC']:.4f}", f"Threshold {best['Val_Tuned_Threshold']:.2f} | F1 {best['Test_F1_Tuned']:.4f}")
except Exception as exc:
    st.warning(f"Could not load summary metrics: {exc}")

st.info("Tip: Start with **02 Notebook Viewer** in the left sidebar to upload and inspect any `.ipynb` notebook safely without executing its code.")
