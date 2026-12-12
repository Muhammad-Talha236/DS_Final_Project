# Home Credit Default Risk — Interactive Streamlit Dashboard

This dashboard integrates with the completed Phases 1–5 machine learning pipeline without retraining models or introducing data leakage.

## Structure

```text
src/dashboard/
├── app.py                        # Home / Dashboard landing page
├── pages/
│   ├── 01_Project_Overview.py    # Dataset metrics, split summary, lifecycle progress
│   ├── 02_Notebook_Viewer.py     # Read-only .ipynb upload & saved output viewer
│   ├── 03_Dataset_Explorer.py    # Interactive explorer for data/raw/ and data/processed/
│   ├── 04_Model_Performance.py   # CV, validation, and held-out test metrics & curves
│   └── 05_Prediction.py          # Educational default-risk prediction interface
├── utils/
│   ├── notebook_parser.py        # Safe nbformat parser (never executes uploaded code)
│   ├── data_loader.py            # On-demand dataset & report loaders
│   └── model_loader.py           # Saved model loader & feature builder
├── assets/
└── README.md
```

## How to Run

From the project root (`Loan_Project/`):

```bash
pip install -r requirements.txt
streamlit run src/dashboard/app.py
```

## Security Notice (Notebook Viewer)

Uploaded `.ipynb` files are parsed structurally using `nbformat` and **never executed** (`exec`, `eval`, and `nbclient` are not used). Only saved outputs already embedded in the notebook are displayed.
