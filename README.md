# Home Credit Default Risk Prediction

University Data Science Final Project (Fall 2026) — National University of Computer & Emerging Sciences (NUCES), Department of Computer Science.

**Course Instructors:** Dr. Rabia Maqsood, Mrs. Faryal Saud

---

## Team Members & Work Distribution

| Member | Roll Number | Primary Responsibilities |
| :--- | :--- | :--- |
| Member 1 Name (`<roll-number>`) | TBD | TBD |
| Member 2 Name (`<roll-number>`) | TBD | TBD |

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

2. **Install dependencies** (Python 3.12+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

3. **Select the Jupyter Kernel in VS Code:**
   - Open any notebook in `notebooks/`.
   - Click **Select Kernel** in the top-right corner and choose `Python 3 (ipykernel)` (Python 3.12.10).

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

*(To be populated after Phase 4 & Phase 5 evaluation.)*

| Model Name | CV ROC-AUC (Mean ± Std) | Test ROC-AUC | Precision / Recall / F1 (0.50) | Precision / Recall / F1 (Tuned) | Log-Loss / Brier Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *Pending* | — | — | — | — | — |
