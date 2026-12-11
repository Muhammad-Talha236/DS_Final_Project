# Phase 5 Report: Model Evaluation, Threshold Optimization, and Explainability

**Project:** Home Credit Default Risk Prediction (`DS_Final_Project`)  
**Notebook:** [notebooks/05_model_evaluation.ipynb](../notebooks/05_model_evaluation.ipynb)  
**Target:** Binary Loan Default (`TARGET = 1`, `8.07%` default prevalence; `3,724` defaults in `n = 46,127` per split)

---

## 1. Executive Summary

All five Phase 4 model pipelines (`data/processed/models/model_0.joblib` through `model_4.joblib`) were evaluated strictly on the held-out **validation split** (`X_val_fe, y_val`, `n = 46,127`) without refitting preprocessing or touching the test split during selection or threshold tuning.

- **Recommended Final Model:** **`L1 Lasso LogReg (C=0.1)`** (`model_2.joblib`)
- **Selected Classification Threshold:** **`0.67`** (tuned strictly on `X_val_fe, y_val` to maximize F1-score)
- **Validation Performance (`@ 0.67`):** `ROC-AUC = 0.7516`, `PR-AUC = 0.2389`, `F1 = 0.2997`, `Precision = 0.2380`, `Recall = 0.4047`, `Accuracy = 0.8473`, `Flag Rate = 13.73%`
- **Final Locked-In Held-Out Test Performance (`@ 0.67`):** `ROC-AUC = 0.7538`, `PR-AUC = 0.2326`, `F1 = 0.2971`, `Precision = 0.2343`, `Recall = 0.4060`, `Accuracy = 0.8449`, `Flag Rate = 13.99%`

---

## 2. Model Evaluation Results (Validation Set, Default Threshold = `0.50`)

Data source: [reports/model_comparison.csv](./model_comparison.csv)

| Model | CV ROC-AUC (Mean ± Std) | Val ROC-AUC | Val PR-AUC | Log-Loss / Brier | Accuracy | Precision | Recall | F1-Score | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L1 Lasso LogReg (`C=0.1`)** | **0.7507 ± 0.0066** | **0.7516** | **0.2389** | 0.5900 / 0.2021 | 0.6892 | 0.1618 | **0.6815** | 0.2615 | 29,252 / 13,151 / 1,186 / 2,538 |
| **Random Forest (`depth=16`)** | 0.7473 ± 0.0066 | 0.7504 | 0.2330 | **0.5049 / 0.1639** | **0.7752** | **0.1907** | 0.5499 | **0.2832** | 33,711 / 8,692 / 1,676 / 2,048 |
| **L2 Ridge LogReg (`C=0.001`)** | 0.7468 ± 0.0069 | 0.7480 | 0.2340 | 0.5938 / 0.2035 | 0.6865 | 0.1589 | 0.6716 | 0.2570 | 29,166 / 13,237 / 1,223 / 2,501 |
| **Vanilla Logistic Regression** | 0.7472 ± 0.0068 | 0.7466 | 0.2332 | 0.5934 / 0.2032 | 0.6884 | 0.1593 | 0.6684 | 0.2572 | 29,264 / 13,139 / 1,235 / 2,489 |
| **Decision Tree (`depth=7`)** | 0.7216 ± 0.0061 | 0.7227 | 0.2031 | 0.6063 / 0.2077 | 0.6876 | 0.1545 | 0.6418 | 0.2491 | 29,328 / 13,075 / 1,334 / 2,390 |

### Key Observations
- **Threshold-Independent Ranking:** `L1 Lasso LogReg (C=0.1)` ranks #1 on 5-fold CV ROC-AUC (`0.7507`), Validation ROC-AUC (`0.7516`), and Validation PR-AUC (`0.2389`, a **2.96× lift** over the `0.0807` no-skill baseline). `Random Forest (depth=16)` is a close #2 on ROC-AUC (`0.7504`) and #3 on PR-AUC (`0.2330`), while `Decision Tree (depth=7)` trails significantly (`0.7227` ROC-AUC).
- **Why Default `0.50` Is Misleading:** All models were trained with `class_weight="balanced"` (or `"balanced_subsample"`), shifting predicted probabilities upward relative to the `8.07%` base rate. At `0.50`, `L1 Lasso LogReg` achieves higher default Recall (`0.6815`) but flags `34.01%` of applicants (`13,151` false positives), whereas `Random Forest` has higher Precision (`0.1907`) and F1 (`0.2832`) simply because its probability distribution sits slightly lower (`54.99%` recall).

Visualizations:
- [outputs/confusion_matrices/validation_confusion_matrices.png](../outputs/confusion_matrices/validation_confusion_matrices.png)
- [outputs/evaluation_curves/roc_curves_validation.png](../outputs/evaluation_curves/roc_curves_validation.png)
- [outputs/evaluation_curves/pr_curves_validation.png](../outputs/evaluation_curves/pr_curves_validation.png)

---

## 3. Threshold Optimization (Validation Set Only)

Data source: [reports/threshold_analysis.csv](./threshold_analysis.csv)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | Flagged Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L1 Lasso LogReg (C=0.1)` | `0.50` (Default) | 0.6892 | 0.1618 | 0.6815 | 0.2615 | 34.01% |
| `L1 Lasso LogReg (C=0.1)` | `0.55` | 0.7438 | 0.1784 | 0.6028 | 0.2753 | 27.28% |
| `L1 Lasso LogReg (C=0.1)` | `0.60` | 0.7920 | 0.1984 | 0.5183 | 0.2869 | 21.09% |
| `L1 Lasso LogReg (C=0.1)` | `0.65` | 0.8330 | 0.2264 | 0.4420 | 0.2994 | 15.76% |
| **`L1 Lasso LogReg (C=0.1)`** | **`0.67` (Selected)** | **0.8473** | **0.2380** | **0.4047** | **0.2997** | **13.73%** |
| `L1 Lasso LogReg (C=0.1)` | `0.70` | 0.8654 | 0.2583 | 0.3566 | 0.2996 | 11.15% |
| `Random Forest (depth=16)` | `0.57` (Best RF F1) | 0.8400 | 0.2295 | 0.4162 | 0.2958 | 14.64% |

### Why Threshold `0.67` Was Selected
1. **Peak Validation F1-Score:** Over a `0.01`-step validation sweep across `[0.30, 0.85]`, `0.67` achieves the highest F1-score (`0.2997`) of any model at any threshold, surpassing Random Forest's best F1 (`0.2958` at `0.57`).
2. **63.3% Reduction in False Alarms:** Raising the cutoff from `0.50` to `0.67` drops False Positives from `13,151` to `4,826`, reducing manual-review/rejection volume from `34.01%` to **`13.73%`** while increasing Precision from `0.1618` to **`0.2380`** (**2.95×** lift over the `8.07%` base default rate).
3. **Practical Risk Capture:** Still detects **`1,507` of `3,724`** validation defaults (`40.47%` recall). *(For high-sensitivity screening where missing defaults is far costlier than manual review, `0.55–0.60` captures `51.8%–60.3%` recall at `17.8%–19.8%` precision.)*

Visualizations:
- [outputs/evaluation_curves/threshold_optimization.png](../outputs/evaluation_curves/threshold_optimization.png)
- [outputs/confusion_matrices/lasso_threshold_comparison.png](../outputs/confusion_matrices/lasso_threshold_comparison.png)

---

## 4. Model Explainability Findings

### 4.1 Logistic Regression (`L1 Lasso LogReg, C=0.1`)
- **Sparsity:** L1 regularization zeroes out **`69` of `195`** transformed features, retaining **`126`** active predictors and eliminating redundant collinear housing (`_AVG`/`_MODE`/`_MEDI`) and financial features.
- **Top Protective Drivers ($\beta < 0$, Odds Ratio $< 1$):**
  - `EXT_SOURCE_1` ($\beta = -0.9895$, OR $= 0.3718$), `EXT_SOURCE_3` ($\beta = -0.4887$, OR $= 0.6134$), `EXT_SOURCE_2` ($\beta = -0.3522$, OR $= 0.7032$)
  - `NAME_EDUCATION_TYPE_Academic degree` ($\beta = -0.9567$, OR $= 0.3841$)
  - `AMT_ANNUITY` ($\beta = -0.8100$, OR $= 0.4449$) and `CREDIT_ANNUITY_RATIO` ($\beta = -0.6883$, OR $= 0.5024$)
  - `GOODS_CREDIT_RATIO` ($\beta = -0.3335$, OR $= 0.7164$)
- **Top Risk-Increasing Drivers ($\beta > 0$, Odds Ratio $> 1$):**
  - `ORGANIZATION_TYPE` ($\beta = +4.7201$) and `OCCUPATION_TYPE` ($\beta = +2.0083$) — note that both come from `TargetEncoder` (on a `[0, 1]` probability scale rather than unit-IQR scaling, so their raw $\beta$ reflects a full $0 \to 1$ probability shift)
  - `AMT_CREDIT` ($\beta = +0.8493$, OR $= 2.3381$), `AMT_GOODS_PRICE` ($\beta = +0.4562$, OR $= 1.5781$)
  - `NAME_INCOME_TYPE_Unemployed` ($\beta = +0.4340$, OR $= 1.5434$), `BUREAU_ENQ_MISSING` ($\beta = +0.3256$, OR $= 1.3848$), `REGION_RATING_CLIENT_W_CITY` ($\beta = +0.2720$, OR $= 1.3126$)

### 4.2 Decision Tree (`depth=7`) & Random Forest (`depth=16`)
- **Decision Tree (`depth=7`):** Places **`75.57%`** of total Gini impurity reduction on **`EXT_SOURCE_MEAN`**, followed by `GOODS_CREDIT_RATIO` (`3.62%`), `EXT_SOURCE_STD` (`2.38%`), `CREDIT_ANNUITY_RATIO` (`2.21%`), and `ORGANIZATION_TYPE` (`1.56%`). Over-concentration on a single aggregate split limits its ranking flexibility (`ROC-AUC = 0.7227`).
- **Random Forest (`depth=16`):** Distributes importance smoothly across `EXT_SOURCE_MEAN` (`17.98%`), `EXT_SOURCE_2` (`8.06%`), `EXT_SOURCE_3` (`7.35%`), `EXT_SOURCE_1` (`3.06%`), `GOODS_CREDIT_RATIO` (`2.54%`), `CREDIT_ANNUITY_RATIO` (`2.51%`), `EMPLOYED_YEARS` (`2.38%`), `EXT_SOURCE_STD` (`2.31%`), `DAYS_EMPLOYED` (`2.17%`), and `AGE_YEARS` (`1.98%`).

### 4.3 Plain-Language Takeaway
Across linear and tree-based models, loan default risk is primarily governed by **external credit bureau scores (`EXT_SOURCE_1/2/3` and their mean/spread)**, **loan size relative to collateral and annuity burden (`GOODS_CREDIT_RATIO`, `CREDIT_ANNUITY_RATIO`, `AMT_CREDIT`)**, **employment tenure and borrower age**, and **historical occupation/organization risk**.

Visualizations:
- [outputs/feature_importance/logreg_lasso_coefficients.png](../outputs/feature_importance/logreg_lasso_coefficients.png)
- [outputs/feature_importance/decision_tree_importance.png](../outputs/feature_importance/decision_tree_importance.png)
- [outputs/feature_importance/random_forest_importance.png](../outputs/feature_importance/random_forest_importance.png)

---

## 5. Final Model Recommendation, Advantages, and Limitations

### Recommended Model: `L1 Lasso LogReg (C=0.1)` (`model_2.joblib`) at Threshold `0.67`
1. **Best Validation Generalization:** Highest 5-fold CV ROC-AUC (`0.7507 ± 0.0066`), Validation ROC-AUC (`0.7516`), Validation PR-AUC (`0.2389`), and peak Validation F1 (`0.2997`).
2. **Feature Selection & Stability:** Eliminates `69` redundant features via L1 penalty while avoiding the overfitting risk of unregularized or deep tree models.
3. **Regulatory Credit Transparency & Efficiency:** Outputs direct log-odds contributions and Odds Ratios suitable for credit adverse-action explanations, with a `~26 KB` serialized model vs. `~22.8 MB` for Random Forest.

### Advantages
- Highest overall ranking discrimination and precision-recall lift among all 5 Phase 4 models.
- Sparse, interpretable linear structure with deterministic low-latency scoring.
- Flexible operating threshold (`0.67` for balanced F1; adjustable downward to `0.55–0.60` if underwriting capacity permits higher recall).

### Limitations
- **Linearity Assumption:** Cannot model complex non-linear feature interactions unless explicitly engineered in Phase 3 (where `Random Forest` is the strongest non-linear alternative at `0.7504` Val ROC-AUC).
- **Probability Calibration Under `class_weight="balanced"`:** Raw `predict_proba` outputs reflect a 50/50 weighted prior (`Log-Loss = 0.5900`, `Brier Score = 0.2021` on validation), requiring either the tuned `0.67` decision threshold or post-hoc Platt/isotonic calibration if calibrated true default probabilities are required for expected-loss pricing.
- **Dependency on `EXT_SOURCE_*`:** Performance relies heavily on external credit bureau scores and clean Phase 3 missingness indicators (`EXT_SOURCE_1_MISSING`, `BUREAU_ENQ_MISSING`).

---

## 6. Final Locked-In Verification on Held-Out Test Split (`X_test_fe, y_test`)

Evaluated **once** strictly **after** locking `L1 Lasso LogReg (C=0.1)` and threshold `0.67` on validation data (no tuning or selection performed on test data):

| Split | Threshold | ROC-AUC | PR-AUC | Log-Loss | Brier Score | Accuracy | Precision | Recall | F1-Score | Flag Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (`n=46,127`) | `0.67` | 0.7516 | 0.2389 | 0.5900 | 0.2021 | 0.8473 | 0.2380 | 0.4047 | 0.2997 | 13.73% |
| **Held-Out Test (`n=46,127`)** | **`0.67`** | **0.7538** | **0.2326** | **0.5886** | **0.2014** | **0.8449** | **0.2343** | **0.4060** | **0.2971** | **13.99%** |

- **Held-Out Test Confusion Matrix (`@ 0.67`):** `TN = 37,462`, `FP = 4,941`, `FN = 2,212`, `TP = 1,512` (see [outputs/confusion_matrices/final_test_confusion_matrix.png](../outputs/confusion_matrices/final_test_confusion_matrix.png)).
- **Generalization Verdict:** Test metrics match validation metrics within `±0.006` across every metric (`ROC-AUC = 0.7538` vs `0.7516`, `F1 = 0.2971` vs `0.2997`), confirming leak-free generalization on unseen applicants.
