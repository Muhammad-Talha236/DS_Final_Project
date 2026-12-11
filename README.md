# Home Credit Default Risk Prediction

University Data Science Final Project (Fall 2026) — National University of Computer & Emerging Sciences (NUCES), Department of Computer Science.

**Course Instructors:** Dr. Rabia Maqsood, Mrs. Faryal Saud

---

## Team Members & Work Distribution

| Member | Roll Number | Documented Responsibilities |
| :--- | :--- | :--- |
| Faiza Ali | F230739 | Phase 5: Model Evaluation, Threshold Optimization, Explainability & Reporting (`05_model_evaluation.ipynb`, `reports/phase_5_report.md`, `outputs/`) |
| Muhammad Talha | F230615 | Project Setup, Phase 1–4 Pipelines & Modeling (`01_data_cleaning.ipynb`–`04_modeling.ipynb`, `.gitignore`, `README.md`) |

---

## Project Overview

Financial institutions routinely evaluate loan applicants who lack traditional credit bureau histories. Approving high-risk borrowers causes default losses, while rejecting reliable borrowers reduces access to credit. This project builds a leak-free, end-to-end binary classification pipeline to predict whether an applicant will face payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`).

### Lifecycle Phases
1. **Phase 1 — Data Cleaning:** Missing value taxonomy (MCAR/MAR/structural), anomaly & outlier remediation (`DAYS_EMPLOYED == 365243`, negative day conversions, Winsorization/`log1p`), and strict anti-leakage stratified train/validation/test split.
2. **Phase 2 — Exploratory Data Analysis (EDA) & Statistical Testing:** Target imbalance analysis, univariate/bivariate risk profiling, and correlation/multicollinearity audit.
3. **Phase 3 — Feature Engineering, Encoding & Class Imbalance Handling:** Minimum 5 domain financial ratios/aggregations and a `ColumnTransformer` pipeline (One-Hot Encoding, in-fold Target/Frequency Encoding, RobustScaler/StandardScaler).
4. **Phase 4 — Binary Classification Modeling:** OLS diagnostic experiment, Logistic Regression suite (Vanilla, Ridge/L2, Lasso/L1), Decision Tree, and Random Forest.
5. **Phase 5 — Model Evaluation, Threshold Optimization & Explainability:** ROC-AUC (5-fold Stratified CV & held-out test), Precision/Recall/F1 at default (0.50) and tuned thresholds, Log-Loss/Brier Score, ROC/PR curves, and Odds Ratios.
6. **Phase 6 — Documentation & Reporting:** Consolidated PDF report, modular repository, and final presentation.

---

## Repository Structure

```text
Loan_Project/
├── data/
│   ├── raw/                  # Raw CSV files (gitignored)
│   └── processed/            # Cleaned/engineered datasets (gitignored)
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_model_evaluation.ipynb
├── src/                      # Modular Python scripts and utilities
├── reports/
│   └── figures/              # Saved plots and diagnostic visualizations
├── requirements.txt          # Pinned Python dependencies
├── README.md
└── .gitignore
```

---

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Loan_Project
   ```

2. **Install dependencies** (Python 3.14.6):
   ```bash
   pip install -r requirements.txt
   ```

3. **Select the Jupyter Kernel in VS Code:**
   - Open any notebook in `notebooks/`.
   - Click **Select Kernel** in the top-right corner and choose `Python 3.14.6 (ipykernel)` (`python314`).

---

## Dataset Download & Verification

> **Note:** Raw datasets are excluded from version control via `.gitignore`.

1. Download `home-credit-default-risk.zip` from Google Classroom (GCR).
2. Extract the three CSV files into `data/raw/`:
   - `application_train.csv` — **307,511 rows × 122 columns** (core training/CV/test dataset with `TARGET`)
   - `application_test.csv` — **48,744 rows × 121 columns** (unlabelled inference table)
   - `HomeCredit_columns_description.csv` — official data dictionary

---

## Model Leaderboard

*(5-fold Stratified CV on `X_train_fe`; Validation metrics on `X_val_fe` at default `0.50` threshold; Final locked-in `L1 Lasso LogReg (C=0.1)` evaluated once on held-out `X_test_fe` at threshold `0.67`.)*

| Model Name | CV ROC-AUC (Mean ± Std) | Val ROC-AUC | Val PR-AUC | Precision / Recall / F1 (`0.50`) | Log-Loss / Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L1 Lasso LogReg (`C=0.1`)** *(Selected)* | **0.7507 ± 0.0066** | **0.7516** | **0.2389** | 0.1618 / **0.6815** / 0.2615 | 0.5900 / 0.2021 |
| **Random Forest (`depth=16`)** | 0.7473 ± 0.0066 | 0.7504 | 0.2330 | **0.1907** / 0.5499 / **0.2832** | **0.5049 / 0.1639** |
| **L2 Ridge LogReg (`C=0.001`)** | 0.7468 ± 0.0069 | 0.7480 | 0.2340 | 0.1589 / 0.6716 / 0.2570 | 0.5938 / 0.2035 |
| **Vanilla Logistic Regression (`C=100.0`)** | 0.7472 ± 0.0068 | 0.7466 | 0.2332 | 0.1593 / 0.6684 / 0.2572 | 0.5934 / 0.2032 |
| **Decision Tree (`depth=7`)** | 0.7216 ± 0.0061 | 0.7227 | 0.2031 | 0.1545 / 0.6418 / 0.2491 | 0.6063 / 0.2077 |

**Final Locked-In Held-Out Test Result (`L1 Lasso LogReg (C=0.1)` @ Threshold `0.67`):**  
`ROC-AUC = 0.7538` | `PR-AUC = 0.2326` | `Precision = 0.2343` | `Recall = 0.4060` | `F1 = 0.2971` | `Log-Loss = 0.5886` | `Brier = 0.2014`
