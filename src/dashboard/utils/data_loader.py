"""Efficient data loading utilities for the Loan Default Prediction dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st


def get_project_root() -> Path:
    here = Path(__file__).resolve()
    return here.parents[3]


ROOT_DIR = get_project_root()
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
OUTPUTS_DIR = ROOT_DIR / "outputs"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"


def list_available_datasets() -> list[dict[str, str | float]]:
    items = []
    if DATA_RAW_DIR.exists():
        for p in sorted(DATA_RAW_DIR.glob("*.csv")):
            items.append({
                "label": f"raw / {p.name}",
                "path": str(p),
                "folder": "data/raw",
                "format": "CSV",
                "size_mb": round(p.stat().st_size / 1e6, 2),
            })
    if DATA_PROC_DIR.exists():
        for p in sorted(DATA_PROC_DIR.glob("*.pkl")):
            items.append({
                "label": f"processed / {p.name}",
                "path": str(p),
                "folder": "data/processed",
                "format": "Pickle",
                "size_mb": round(p.stat().st_size / 1e6, 2),
            })
    return items


@st.cache_data(show_spinner="Loading dataset...")
def load_dataset_sample(path_str: str, csv_nrows: int | None = 50000) -> tuple[pd.DataFrame, bool]:
    """Load a dataset from disk. Large raw CSVs can be capped at csv_nrows for responsiveness."""
    p = Path(path_str)
    if p.suffix.lower() == ".csv":
        enc = "latin1" if "description" in p.name.lower() else "utf-8"
        df = pd.read_csv(p, encoding=enc, nrows=csv_nrows)
        is_sampled = csv_nrows is not None and len(df) == csv_nrows
        return df, is_sampled
    elif p.suffix.lower() == ".pkl":
        df = pd.read_pickle(p)
        return df, False
    raise ValueError(f"Unsupported file format: {p.suffix}")


@st.cache_data
def load_reports() -> dict[str, pd.DataFrame]:
    return {
        "model_comparison": pd.read_csv(REPORTS_DIR / "model_comparison.csv"),
        "test_model_comparison": pd.read_csv(REPORTS_DIR / "test_model_comparison.csv"),
        "threshold_analysis": pd.read_csv(REPORTS_DIR / "threshold_analysis.csv"),
    }


@st.cache_data
def load_feature_config() -> dict:
    return json.loads((DATA_PROC_DIR / "feature_config.json").read_text(encoding="utf-8"))


@st.cache_data
def load_sample_validation_rows(n: int = 50) -> tuple[pd.DataFrame, pd.Series]:
    """Load first n rows of X_val_fe and y_val for interactive inspection/prediction."""
    X_val = pd.read_pickle(DATA_PROC_DIR / "X_val_fe.pkl").iloc[:n].copy()
    y_val = pd.read_pickle(DATA_PROC_DIR / "y_val.pkl")["TARGET"].iloc[:n].copy()
    return X_val, y_val


@st.cache_data
def get_baseline_template_row() -> pd.Series:
    """Compute a lightweight median/mode baseline template row from X_val_fe."""
    X_val = pd.read_pickle(DATA_PROC_DIR / "X_val_fe.pkl")
    row = {}
    for col in X_val.columns:
        if pd.api.types.is_numeric_dtype(X_val[col]):
            row[col] = float(X_val[col].median())
        else:
            mode_vals = X_val[col].dropna().mode()
            row[col] = mode_vals.iloc[0] if len(mode_vals) > 0 else "Missing"
    return pd.Series(row, index=X_val.columns)
