"""Model loading and feature-preparation utilities for the Prediction page."""

from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import DATA_PROC_DIR


MODELS_DIR = DATA_PROC_DIR / "models"


@st.cache_resource
def load_model_registry() -> dict:
    return json.loads((MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_trained_model(model_name: str):
    reg = load_model_registry()
    if model_name not in reg:
        raise KeyError(f"Model '{model_name}' not found in model_registry.json")
    return joblib.load(MODELS_DIR / reg[model_name]["file"])


def validate_inputs(inputs: dict) -> list[str]:
    errors = []
    if inputs["AMT_INCOME_TOTAL"] <= 0:
        errors.append("Annual Income (AMT_INCOME_TOTAL) must be greater than 0.")
    if inputs["AMT_CREDIT"] <= 0:
        errors.append("Credit Amount (AMT_CREDIT) must be greater than 0.")
    if inputs["AMT_ANNUITY"] <= 0:
        errors.append("Loan Annuity (AMT_ANNUITY) must be greater than 0.")
    if inputs["AMT_GOODS_PRICE"] <= 0:
        errors.append("Goods Price (AMT_GOODS_PRICE) must be greater than 0.")
    if not (18.0 <= inputs["AGE_YEARS"] <= 100.0):
        errors.append("Applicant Age must be between 18 and 100 years.")
    if inputs["CNT_FAM_MEMBERS"] < 1:
        errors.append("Family Members count must be at least 1.")
    for ext_col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        val = inputs.get(ext_col)
        if val is not None and not (0.0 <= val <= 1.0):
            errors.append(f"{ext_col} must be between 0.0 and 1.0.")
    return errors


def build_feature_row(inputs: dict, template_row: pd.Series) -> pd.DataFrame:
    """Update a baseline template row with user inputs and recompute Phase 1/3 derived features."""
    row = template_row.copy()

    # Core numerical & categorical inputs
    for k in [
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "CNT_FAM_MEMBERS",
        "CODE_GENDER",
        "NAME_CONTRACT_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_INCOME_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
        "OCCUPATION_TYPE",
        "ORGANIZATION_TYPE",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
    ]:
        if k in inputs:
            row[k] = inputs[k]

    # Day & year features
    age_yrs = float(inputs["AGE_YEARS"])
    row["AGE_YEARS"] = age_yrs
    row["DAYS_BIRTH"] = -age_yrs * 365.25

    if inputs.get("IS_UNEMPLOYED_OR_PENSIONER", False):
        row["DAYS_EMPLOYED_ANOM"] = 1
        row["DAYS_EMPLOYED"] = np.nan
        row["EMPLOYED_YEARS"] = np.nan
        row["EMPLOYED_AGE_RATIO"] = np.nan
    else:
        emp_yrs = float(inputs["EMPLOYED_YEARS"])
        row["DAYS_EMPLOYED_ANOM"] = 0
        row["EMPLOYED_YEARS"] = emp_yrs
        row["DAYS_EMPLOYED"] = -emp_yrs * 365.25
        row["EMPLOYED_AGE_RATIO"] = emp_yrs / age_yrs if age_yrs > 0 else np.nan

    # Car age
    if inputs["FLAG_OWN_CAR"] == "N":
        row["OWN_CAR_AGE"] = np.nan
        row["OWN_CAR_AGE_MISSING"] = 1
    else:
        row["OWN_CAR_AGE"] = float(inputs.get("OWN_CAR_AGE", 5.0))
        row["OWN_CAR_AGE_MISSING"] = 0

    # External credit scores
    for ext_col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        row[ext_col] = inputs[ext_col] if inputs[ext_col] is not None else np.nan

    ext_vals = [row["EXT_SOURCE_1"], row["EXT_SOURCE_2"], row["EXT_SOURCE_3"]]
    valid_ext = [float(v) for v in ext_vals if pd.notna(v)]
    row["EXT_SOURCE_MEAN"] = float(np.mean(valid_ext)) if valid_ext else np.nan
    row["EXT_SOURCE_STD"] = float(np.std(valid_ext)) if valid_ext else np.nan

    # Recompute Phase 3 domain ratios safely
    inc = float(row["AMT_INCOME_TOTAL"])
    cred = float(row["AMT_CREDIT"])
    ann = float(row["AMT_ANNUITY"])
    goods = float(row["AMT_GOODS_PRICE"])
    fam = float(row["CNT_FAM_MEMBERS"])

    row["CREDIT_INCOME_RATIO"] = cred / inc if inc > 0 else np.nan
    row["ANNUITY_INCOME_RATIO"] = ann / inc if inc > 0 else np.nan
    row["CREDIT_ANNUITY_RATIO"] = cred / ann if ann > 0 else np.nan
    row["GOODS_CREDIT_RATIO"] = goods / cred if cred > 0 else np.nan
    row["INCOME_PER_FAMILY_MEMBER"] = inc / fam if fam > 0 else np.nan

    # Missingness indicators
    row["EXT_SOURCE_1_MISSING"] = int(pd.isna(row["EXT_SOURCE_1"]))
    row["EXT_SOURCE_3_MISSING"] = int(pd.isna(row["EXT_SOURCE_3"]))
    row["OCCUPATION_TYPE_MISSING"] = int(pd.isna(row["OCCUPATION_TYPE"]) or row["OCCUPATION_TYPE"] == "Missing")

    return pd.DataFrame([row], columns=template_row.index)
