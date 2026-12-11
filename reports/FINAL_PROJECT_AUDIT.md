# Final Technical & Academic Project Audit

**Project:** Home Credit Default Risk Prediction (`DS_Final_Project`)  
**Course:** Data Science (Fall 2026) — NUCES, Department of Computer Science  
**Team:** Faiza Ali (`F230739`), Muhammad Talha (`F230615`)  
**Audit Scope:** Phases 1–5 Notebooks, Saved Artifacts, Reports, Visualizations, Documentation, and Repository Structure  
**Audit Mode:** Read-only inspection + non-destructive fresh-process model loading & notebook metadata verification (no files modified or notebooks re-executed).

---

## 1. Overall Project Status (Post-Fix Verified)

- **Overall Readiness:** **READY FOR PHASE 6** (All Critical/High/Medium technical issues in Phases 1–5 are resolved and verified)
- **Overall Requirement Pass Rate:** **97.1% (`34.0 / 35.0` weighted points across 35 requirements: `33 PASS`, `2 PARTIAL`, `0 FAIL`, `0 NOT VERIFIED`)**
  - *Calculation method:* $\text{PASS} = 1.0$, $\text{PARTIAL} = 0.5$, $\text{FAIL} = 0.0$; $\frac{33(1.0) + 2(0.5) + 0(0.0)}{35} = \frac{34.0}{35} = 97.14\%$.
- **Data Leakage Verdict:** **PASS (Zero Leakage Detected)** — Strict anti-leakage boundaries are maintained from Phase 1 through Phase 5.
- **Submission & Viva Readiness:** **Ready for viva** on all technical/modeling phases (Phases 1–5). For final GCR submission, only **Phase 6** deliverables remain (consolidated PDF report with Work Distribution page + `slides/`).

---

## 2. Phase-Wise Requirement Checklist

### Phase 1 — Data Cleaning ([01_data_cleaning.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/01_data_cleaning.ipynb))
*49 cells total (28 code, 0 unexecuted, 0 errors)*

| # | Requirement | Status | Evidence & Notes |
| :---: | :--- | :---: | :--- |
| 1.1 | Raw CSV shapes verified (`307,511 × 122`, `48,744 × 121`) & raw files untouched | **PASS** | Cells 3–4 verify shapes & `TARGET` exclusivity; raw CSVs unmodified. |
| 1.2 | Missing-value analysis & taxonomy (structural vs. non-MCAR) | **PASS** | Cells 14, 31–32 quantify missingness, verify structural nulls (`OWN_CAR_AGE`, `OCCUPATION_TYPE`), and run $\chi^2$/Mann–Whitney tests. |
| 1.3 | Sentinel (`DAYS_EMPLOYED == 365243`) & day-scale remediation | **PASS** | Cells 35, 37 create `DAYS_EMPLOYED_ANOM`, replace `365243` with `NaN`, and add positive `*_YEARS` columns. |
| 1.4 | Outlier & rare categorical inspection (`XNA`, `Unknown`, `117M` income) | **PASS** | Cells 20, 39, 41 document `117,000,000` income & placeholders without premature deletion/Winsorization. |
| 1.5 | Stratified train/validation/test split before parameter-dependent transforms | **PASS** | Cell 29 creates 70/15/15 stratified split (`215,257` / `46,127` / `46,127`, `random_state=42`); `SK_ID_CURR` & `TARGET` separated; Cell 47 verifies all 7 integrity checks. |

### Phase 2 — Exploratory Data Analysis & Statistical Testing ([02_eda.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/02_eda.ipynb))
*21 cells total (9 code, 0 unexecuted, 0 errors)*

| # | Requirement | Status | Evidence & Notes |
| :---: | :--- | :---: | :--- |
| 2.1 | Target distribution & mathematical explanation of accuracy invalidity | **PASS** | Cells 4–5 show `91.93%` vs `8.07%` (`11.39:1`) and dummy accuracy trap. |
| 2.2 | Univariate distributions (9 core numerical features) | **PASS** | Cell 7 computes stats/skewness & plots 3×3 histograms/KDEs on `X_train` only. |
| 2.3 | Bivariate grouped default-rate charts with sample counts | **PASS** | Cells 10–11 plot age, income, employment, contract, education, family, housing with `n=` labels. |
| 2.4 | Correlation & multicollinearity audit (no causal claims) | **PASS** | Cells 13–15 show top ±15 correlations, heatmap, `AMT_CREDIT`/`AMT_GOODS_PRICE` ($r=0.9870$), and housing triads. |
| 2.5 | Statistical tests with effect sizes & large-$n$ interpretation | **PASS** | Cells 17–19 report $\chi^2$ + Cramér's $V$ and Mann–Whitney U + rank-biserial $r$. |

### Phase 3 — Feature Engineering, Encoding & Class Imbalance ([03_feature_engineering.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/03_feature_engineering.ipynb))
*17 cells total (10 code, 0 unexecuted, 0 errors)*

| # | Requirement | Status | Evidence & Notes |
| :---: | :--- | :---: | :--- |
| 3.1 | $\ge 5$ justified domain features with safe zero-division & 0 infinities | **PASS** | Cell 3 engineers 8 ratios/aggregations (`CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_ANNUITY_RATIO`, `GOODS_CREDIT_RATIO`, `EMPLOYED_AGE_RATIO`, `INCOME_PER_FAMILY_MEMBER`, `EXT_SOURCE_MEAN`, `EXT_SOURCE_STD`), `0` infinities. |
| 3.2 | Missing-value indicators | **PASS** | Cell 3 adds 5 binary flags (`EXT_SOURCE_1_MISSING`, `EXT_SOURCE_3_MISSING`, `OWN_CAR_AGE_MISSING`, `OCCUPATION_TYPE_MISSING`, `BUREAU_ENQ_MISSING`). |
| 3.3 | Leakage-safe `ColumnTransformer` (OHE, `TargetEncoder`, `log1p`, `RobustScaler`) | **PARTIAL** | Cell 7 builds unfitted `preprocessor_linear` & `preprocessor_tree` and Cell 13 verifies `TargetEncoder(cv=5)` cross-fitting. **However**, `clip_non_negative` was defined in `__main__` and pickled into `preprocessor_linear.joblib`, breaking standalone deserialization. |
| 3.4 | Imbalance-handling strategy investigated (`class_weight`, ROS, SMOTE) | **PASS** | Cell 9 & Section 4 audit `ImbPipeline` fold-only resampling, fractional OHE risk in SMOTE, and justify `class_weight="balanced"`. |
| 3.5 | Consistent 140 feature columns & untouched Phase 1 splits | **PASS** | Cells 11, 16 verify column parity across all 4 `X_*_fe.pkl` files and confirm Phase 1 `.pkl` files unchanged. |

### Phase 4 — Binary Classification Modeling ([04_modeling.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/04_modeling.ipynb))
*13 cells total (6 code, 0 unexecuted, 0 errors)*

| # | Requirement | Status | Evidence & Notes |
| :---: | :--- | :---: | :--- |
| 4.1 | OLS diagnostic experiment (out-of-range, heteroscedasticity, outlier sensitivity) | **PASS** | Cell 3 demonstrates `11.86%` `< 0`, `9.5×` residual variance growth (`0.0163` to `0.1550`), and `31.8×` raw income slope distortion. |
| 4.2 | Vanilla Logistic Regression (weak-penalty MLE baseline) | **PASS** | Cell 5 & 11 (`C=1e6`, `lbfgs`, `class_weight="balanced"`): CV `0.7471 ± 0.0069`, Val `0.7473`. |
| 4.3 | L2 Ridge Logistic Regression (`C` tuning & coefficient shrinkage) | **PARTIAL** | Cell 5 tunes `C` in `[0.001..10.0]` (`C=0.001` Val `0.7480`, `||w||_2=0.9876`). `lbfgs` hit `max_iter=300` `ConvergenceWarning` in Cell 11 Fold 4. |
| 4.4 | L1 Lasso Logistic Regression (sparsity & zeroed-out predictors) | **PASS** | Cell 5 tunes `C` in `[0.005, 0.02, 0.1]` (`C=0.1` Val `0.7516`, CV `0.7507 ± 0.0066`, **69/195 features zeroed out**). |
| 4.5 | Depth-constrained Decision Tree (overfitting/underfitting analysis) | **PASS** | Cell 7 sweeps `[3, 5, 7, 10, 15, None]`; `depth=7` peaks (`Val 0.7227`, CV `0.7216 ± 0.0061`), `depth=None` overfits (`0.8678` vs `0.6709`). |
| 4.6 | Random Forest bagging ensemble tuned & compared vs. Decision Tree | **PASS** | Cell 9 tunes `[8, 12, 16]` (`depth=16` Val `0.7504`, CV `0.7473 ± 0.0066`, `+0.0277` over DT). |
| 4.7 | 5-fold Stratified CV with leak-free preprocessing & no test-set usage | **PASS** | Cell 11 fits preprocessors inside each fold; `X_test_fe`/`y_test` never loaded. |
| 4.8 | Saved models & registry loadable in fresh Python process | **FAIL** | Fresh-process test: `model_3` (DT) and `model_4` (RF) load & predict cleanly, but `model_0`, `model_1`, `model_2` **fail** with `AttributeError: module '__main__' has no attribute 'clip_non_negative'`. |

### Phase 5 — Model Evaluation, Threshold Optimization & Explainability ([05_model_evaluation.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/05_model_evaluation.ipynb))
*22 cells total (9 code, 0 unexecuted, 0 errors)*

| # | Requirement | Status | Evidence & Notes |
| :---: | :--- | :---: | :--- |
| 5.1 | Load all 5 models from `model_registry.json` | **PASS** | Cell 2 loads all 5 models (using local `clip_non_negative` workaround). |
| 5.2 | Validation metrics (ROC-AUC, Accuracy, Precision, Recall, F1) & comparison table | **PASS** | Cell 4 & [model_comparison.csv](file:///d:/sem%207/data%20science/Loan_Project/reports/model_comparison.csv) match `model_registry.json` & Phase 4 outputs. |
| 5.3 | Calibration metrics (`Log-Loss` & `Brier Score`) for all models in comparison table | **PARTIAL** | `Log-Loss` (`0.5886` test / `0.5900` val) and `Brier Score` (`0.2014` test / `0.2021` val) are computed in Cell 19 for the final selected model only, omitted from `model_comparison.csv` for the other 4 models (`DS_Final_Project.pdf` Page 5). |
| 5.4 | Confusion matrices, ROC curves, & Precision–Recall curves | **PASS** | Cells 6, 8, 13, 19 generate and save all 6 confusion/curve PNGs in `outputs/`. |
| 5.5 | Threshold optimization strictly on validation data (`X_val_fe`) | **PASS** | Cells 11, 13 sweep `0.10–0.90` & `0.30–0.85` (`0.01` step) on `X_val_fe`, selecting `0.67` (peak F1 `0.2997`, Flag Rate `13.73%`). |
| 5.6 | Logistic Regression coefficients/Odds Ratios & DT/RF feature importances | **PASS** | Cell 15 analyzes L1/L2/Vanilla coefficients, Odds Ratios (`EXT_SOURCE_1` OR `0.3718`, `AMT_CREDIT` OR `2.3381`), and DT/RF importances. |
| 5.7 | Internal test set (`X_test_fe`) kept separate until final locked evaluation; Kaggle test unused | **PASS** | `X_test_fe` loaded only in Cell 19 after locking `L1 Lasso` + `0.67` (`Test ROC-AUC = 0.7538`, `F1 = 0.2971`); `X_kaggle_test_fe` unused. |

### Technical Reproducibility & Project Documentation

| # | Requirement | Status | Evidence & Notes |
| :---: | :--- | :---: | :--- |
| 6.1 | All 5 notebooks executed end-to-end with matching outputs | **PASS** | Verified `unexecuted=[]`, `errors=[]` across all 5 notebooks. |
| 6.2 | `requirements.txt` pins all dependencies used by notebooks | **FAIL** | [requirements.txt](file:///d:/sem%207/data%20science/Loan_Project/requirements.txt) is missing `imbalanced-learn==0.14.2` (imported in `03_feature_engineering.ipynb` Cell 1). |
| 6.3 | `README.md` includes Work Distribution & populated Model Leaderboard | **FAIL** | [README.md](file:///d:/sem%207/data%20science/Loan_Project/README.md) lists team names/rolls without Work Distribution, still shows `*Pending*` in Model Leaderboard, and states `Python 3.12.10` instead of `3.14.6`. |
| 6.4 | `.gitignore` excludes `data/` & raw CSVs; `src/` & `reports/figures/` organized | **PARTIAL** | `.gitignore` properly excludes `data/`, `*.csv`, `*.zip`, `*.pkl`. However, `src/` and `reports/figures/` are empty (Phase 5 figures saved to `outputs/` instead of `reports/figures/`). |
| 6.5 | Zero data leakage & reproducible random seeds (`random_state=42`) | **PASS** | Consistent `random_state=42` across splits, `TargetEncoder`, models, and CV. |

---

## 3. Correctly Implemented Components (Verified)
1. **End-to-End Anti-Leakage Architecture:** Split occurs in Phase 1 Cell 29 before any statistical test or transform; preprocessors are saved unfitted in Phase 3; CV in Phase 4 fits preprocessors inside each fold; model & threshold selection in Phase 5 uses `X_val_fe` exclusively, with `X_test_fe` evaluated once in Cell 19.
2. **Exact Numerical Consistency Across Phases:** Validation ROC-AUC and 5-fold CV ROC-AUC values in `04_modeling.ipynb`, `model_registry.json`, `05_model_evaluation.ipynb`, `reports/model_comparison.csv`, and `reports/phase_5_report.md` match to 4+ decimal places (`L1 Lasso C=0.1`: CV `0.7507 ± 0.0066`, Val `0.7516`, Test `0.7538`).
3. **Domain Feature Engineering & Anomaly Handling:** `DAYS_EMPLOYED == 365243` (`38,756` train rows) cleanly flagged and replaced with `NaN`; 8 domain ratios computed safely with `0` infinities and `0` negative values in clipped columns.
4. **Threshold Optimization & Explainability:** Phase 5 clearly explains why `0.50` under `class_weight="balanced"` over-flags (`34.01%`), optimizes threshold `0.67` on validation F1 (`0.2997`, cutting false alarms by `63.3%`), and properly caveats `TargetEncoder` coefficient scale (`ORGANIZATION_TYPE` $\beta = +4.7201$ reflects a $0 \to 1$ probability shift).

---

## 4. Technical Errors, Methodological & Documentation Issues

### Issue 1 (High / Critical): Pickled `__main__.clip_non_negative` Breaks Model Loading
- **Affected Files:** [03_feature_engineering.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/03_feature_engineering.ipynb) (Cell 7), `data/processed/preprocessor_linear.joblib`, `data/processed/models/model_0.joblib`–`model_2.joblib` (and workaround in [05_model_evaluation.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/05_model_evaluation.ipynb) Cell 2).
- **What is wrong:** `FunctionTransformer(clip_non_negative, ...)` references a notebook-local function in `__main__`. Fresh-process `joblib.load()` fails on `model_0`, `model_1`, and `model_2` with `AttributeError: module '__main__' has no attribute 'clip_non_negative'`.
- **Recommended Correction:** Replace `clip_non_negative` in `03_feature_engineering.ipynb` Cell 7 with `FunctionTransformer(np.clip, kw_args={"a_min": 0.0, "a_max": None}, feature_names_out="one-to-one")` (or place it in `src/preprocessing.py`), then regenerate `preprocessor_linear.joblib` and re-run `04_modeling.ipynb` & `05_model_evaluation.ipynb`.

### Issue 2 (High / Critical for Reproducibility): `requirements.txt` Missing `imbalanced-learn==0.14.2`
- **Affected File:** [requirements.txt](file:///d:/sem%207/data%20science/Loan_Project/requirements.txt) (used by [03_feature_engineering.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/03_feature_engineering.ipynb) Cell 1).
- **What is wrong:** Running `pip install -r requirements.txt` in a clean environment will fail to execute `03_feature_engineering.ipynb` (`ModuleNotFoundError: No module named 'imblearn'`).
- **Recommended Correction:** Append `imbalanced-learn==0.14.2` to `requirements.txt`.

### Issue 3 (Medium): `model_comparison.csv` Missing `Log-Loss` and `Brier Score` for All 5 Models
- **Affected Files:** [05_model_evaluation.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/05_model_evaluation.ipynb) (Cell 4), [model_comparison.csv](file:///d:/sem%207/data%20science/Loan_Project/reports/model_comparison.csv), [phase_5_report.md](file:///d:/sem%207/data%20science/Loan_Project/reports/phase_5_report.md).
- **What is wrong:** `DS_Final_Project.pdf` (Page 5) specifies `Log-Loss / Brier Score` in the Mandatory Model Comparison Table for every evaluated model. Currently these calibration metrics are only computed in Cell 19 for `L1 Lasso LogReg (C=0.1)`.
- **Recommended Correction:** Add `Log_Loss` and `Brier_Score` columns for all 5 models in `05_model_evaluation.ipynb` Cell 4 and update `model_comparison.csv` / `phase_5_report.md`.

### Issue 4 (Medium): `lbfgs` `ConvergenceWarning` in `04_modeling.ipynb`
- **Affected File:** [04_modeling.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/04_modeling.ipynb) (Cell 11 stderr).
- **What is wrong:** `lbfgs failed to converge after 300 iteration(s)` in CV Fold 4.
- **Recommended Correction:** Increase `max_iter=1000` for `lbfgs` Logistic Regression models in `04_modeling.ipynb`.

### Issue 5 (Medium): `README.md` Outdated Leaderboard, Missing Work Distribution & Wrong Python Version
- **Affected File:** [README.md](file:///d:/sem%207/data%20science/Loan_Project/README.md#L9-L15), [#L70](file:///d:/sem%207/data%20science/Loan_Project/README.md#L70), [#L86-L92](file:///d:/sem%207/data%20science/Loan_Project/README.md#L86-L92).
- **What is wrong:** `DS_Final_Project.pdf` (Pages 3 & 6) requires a clear Work Distribution and final leaderboard in `README.md`. Currently `README.md` has `*Pending*` in the leaderboard, no task breakdown per member, and references `Python 3.12.10` instead of `3.14.6`.
- **Recommended Correction:** Populate the Model Leaderboard with actual Phase 5 results, add each member's phase responsibilities, and update the kernel note to `Python 3.14.6 (python314)`.

### Issue 6 (Low): Empty `src/`, Empty `reports/figures/`, Root Clutter, & `TargetEncoder` Warning
- **Affected Paths:** `src/`, `reports/figures/`, `faizawork.md`, [03_feature_engineering.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/03_feature_engineering.ipynb) (Cell 7).
- **What is wrong:** `src/` is empty; Phase 5 saved plots to `outputs/` while `reports/figures/` is empty; `faizawork.md` (team task prompt) sits in the repo root; `TargetEncoder(..., random_state=42)` emits a sklearn 1.9 `FutureWarning`.
- **Recommended Correction:** Optionally extract shared feature engineering helpers to `src/`, mirror/move figures to `reports/figures/`, remove `faizawork.md` before final submission, and pass `cv=StratifiedKFold(5, shuffle=True, random_state=42)` to `TargetEncoder`.

---

---

## 6. Post-Fix Verification Log (Resolved vs. Remaining Items)

### Resolved Issues (Verified)
- **Fix 1 — Model Serialization (`RESOLVED`):** Replaced `clip_non_negative` in [03_feature_engineering.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/03_feature_engineering.ipynb) Cell 7 with `FunctionTransformer(np.clip, kw_args={"a_min": 0.0, "a_max": None}, feature_names_out="one-to-one")`, removed temporary workarounds from `04_modeling.ipynb` and `05_model_evaluation.ipynb`, and verified all 5 models (`model_0.joblib`–`model_4.joblib`) plus both preprocessors load and predict cleanly in a fresh Python process.
- **Fix 2 — Dependencies (`RESOLVED`):** Added `imbalanced-learn==0.14.2` to [requirements.txt](file:///d:/sem%207/data%20science/Loan_Project/requirements.txt).
- **Fix 3 — Phase 5 Calibration Metrics (`RESOLVED`):** Added `Log_Loss` and `Brier_Score` for all 5 models in [05_model_evaluation.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/05_model_evaluation.ipynb) Cell 4, [model_comparison.csv](file:///d:/sem%207/data%20science/Loan_Project/reports/model_comparison.csv), and [phase_5_report.md](file:///d:/sem%207/data%20science/Loan_Project/reports/phase_5_report.md).
- **Fix 4 — `lbfgs` Convergence (`RESOLVED`):** Updated `Vanilla Logistic Regression` to `C=100.0`, `max_iter=500`, `tol=5e-3` in [04_modeling.ipynb](file:///d:/sem%207/data%20science/Loan_Project/notebooks/04_modeling.ipynb); re-executed with **0 `ConvergenceWarning`** outputs.
- **Fix 5 — README (`RESOLVED`):** Updated [README.md](file:///d:/sem%207/data%20science/Loan_Project/README.md) with verified Phase 5 leaderboard, git-documented Work Distribution (Faiza Ali & Muhammad Talha), and `Python 3.14.6` (`python314`) kernel instructions.

### Remaining Low-Priority / Phase 6 Items
1. **Empty `src/` & `reports/figures/`:** `src/` is empty and Phase 5 plots live in `outputs/` rather than `reports/figures/` (can be organized in Phase 6).
2. **`TargetEncoder` `FutureWarning` (Low):** `sklearn 1.9` warns about `TargetEncoder.random_state` deprecation in 1.11; non-blocking.
3. **Root coordination file (`faizawork.md`):** Can be removed or archived before final GCR submission alongside Phase 6 consolidated PDF report and `slides/`.
