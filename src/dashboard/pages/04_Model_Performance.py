"""Page 4: Model Performance & Evaluation Dashboard."""

import sys
from pathlib import Path
import plotly.express as px
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from utils.data_loader import OUTPUTS_DIR, load_reports  # noqa: E402

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")
st.title("Model Performance & Evaluation Dashboard")
st.caption("Verified results from reports/model_comparison.csv, reports/test_model_comparison.csv, and reports/threshold_analysis.csv.")

reports = load_reports()
mc = reports["model_comparison"]
tc = reports["test_model_comparison"]
th = reports["threshold_analysis"]

st.success(
    "**Selected Best Model:** `L1 Lasso LogReg (C=0.1)`  |  **Validation-Selected Threshold:** `0.67`  |  "
    "**CV ROC-AUC:** `0.7507 ± 0.0066`  |  **Validation ROC-AUC:** `0.7516`  |  **Held-Out Test ROC-AUC:** `0.7538` (`F1 = 0.2971`)"
)

tab1, tab2, tab3 = st.tabs(["Model Comparison & Curves", "Threshold Optimization", "Confusion Matrices & Explainability"])

with tab1:
    st.subheader("Validation vs. Post-Lock Held-Out Test Comparison (All 5 Models)")
    display_cols = [
        "Model", "CV_ROC_AUC_Mean", "Val_ROC_AUC", "Test_ROC_AUC",
        "Val_Log_Loss", "Test_Log_Loss", "Val_Brier_Score", "Test_Brier_Score",
        "Test_Precision_050", "Test_Recall_050", "Test_F1_050",
        "Val_Tuned_Threshold", "Test_Precision_Tuned", "Test_Recall_Tuned", "Test_F1_Tuned",
    ]
    st.dataframe(mc[display_cols], use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        auc_melt = mc.melt(id_vars="Model", value_vars=["CV_ROC_AUC_Mean", "Val_ROC_AUC", "Test_ROC_AUC"], var_name="Split", value_name="ROC_AUC")
        fig_auc = px.bar(auc_melt, x="Model", y="ROC_AUC", color="Split", barmode="group", title="ROC-AUC Across CV, Validation & Held-Out Test")
        fig_auc.update_yaxes(range=[0.70, 0.77])
        st.plotly_chart(fig_auc, use_container_width=True)
    with c2:
        cal_melt = mc.melt(id_vars="Model", value_vars=["Test_Log_Loss", "Test_Brier_Score"], var_name="Metric", value_name="Score")
        fig_cal = px.bar(cal_melt, x="Model", y="Score", color="Metric", barmode="group", title="Held-Out Test Calibration (Log-Loss & Brier Score)")
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader("Saved Validation ROC & Precision–Recall Curves")
    p1, p2 = st.columns(2)
    roc_img = OUTPUTS_DIR / "evaluation_curves" / "roc_curves_validation.png"
    pr_img = OUTPUTS_DIR / "evaluation_curves" / "pr_curves_validation.png"
    if roc_img.exists():
        p1.image(str(roc_img), caption="Validation ROC Curves (All 5 Models)", use_container_width=True)
    if pr_img.exists():
        p2.image(str(pr_img), caption="Validation Precision–Recall Curves (All 5 Models)", use_container_width=True)

with tab2:
    st.subheader("Validation Threshold Sweep (X_val_fe Only)")
    sel_model = st.selectbox("Select Model for Threshold Curve", th["Model"].unique().tolist(), index=2)
    sub_th = th[th["Model"] == sel_model]
    th_melt = sub_th.melt(id_vars="Threshold", value_vars=["Precision", "Recall", "F1_Score"], var_name="Metric", value_name="Value")
    fig_th = px.line(th_th := th_melt, x="Threshold", y="Value", color="Metric", markers=True, title=f"Precision / Recall / F1 vs. Threshold — {sel_model}")
    if "Lasso" in sel_model:
        fig_th.add_vline(x=0.67, line_dash="dash", line_color="red", annotation_text="Selected (0.67)")
    st.plotly_chart(fig_th, use_container_width=True)
    st.dataframe(sub_th, use_container_width=True, hide_index=True)

    th_img = OUTPUTS_DIR / "evaluation_curves" / "threshold_optimization.png"
    if th_img.exists():
        st.image(str(th_img), caption="Validation Threshold Optimization Summary", use_container_width=True)

with tab3:
    st.subheader("Confusion Matrices & Feature Explainability")
    cm1, cm2 = st.columns(2)
    val_cm = OUTPUTS_DIR / "confusion_matrices" / "validation_confusion_matrices.png"
    test_cm = OUTPUTS_DIR / "confusion_matrices" / "final_test_confusion_matrix.png"
    if val_cm.exists():
        cm1.image(str(val_cm), caption="Validation Confusion Matrices (@ 0.50)", use_container_width=True)
    if test_cm.exists():
        cm2.image(str(test_cm), caption="Final Locked Held-Out Test Confusion Matrix (L1 Lasso @ 0.67)", use_container_width=True)

    fi1, fi2 = st.columns(2)
    lasso_fi = OUTPUTS_DIR / "feature_importance" / "logreg_lasso_coefficients.png"
    rf_fi = OUTPUTS_DIR / "feature_importance" / "random_forest_importance.png"
    if lasso_fi.exists():
        fi1.image(str(lasso_fi), caption="L1 Lasso Log-Odds Coefficients (126 Active / 69 Zeroed)", use_container_width=True)
    if rf_fi.exists():
        fi2.image(str(rf_fi), caption="Random Forest Top 15 Feature Importances", use_container_width=True)
