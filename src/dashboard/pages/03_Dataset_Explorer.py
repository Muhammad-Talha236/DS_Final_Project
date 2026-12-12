"""Page 3: Dataset Explorer."""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from utils.data_loader import list_available_datasets, load_dataset_sample  # noqa: E402

st.set_page_config(page_title="Dataset Explorer", page_icon="🗂️", layout="wide")
st.title("Dataset Explorer")
st.caption("Explore datasets from data/raw/ and data/processed/ on demand without loading multiple large files simultaneously.")

datasets = list_available_datasets()
if not datasets:
    st.error("No datasets found in data/raw/ or data/processed/.")
    st.stop()

labels = [f"{d['label']} ({d['size_mb']} MB)" for d in datasets]
selected_idx = st.selectbox("Select Dataset", range(len(datasets)), format_func=lambda i: labels[i])
meta = datasets[selected_idx]

csv_limit = None
if meta["format"] == "CSV" and float(meta["size_mb"]) > 10.0:
    csv_limit = st.slider("Max Rows to Load (for large CSV responsiveness)", min_value=5000, max_value=100000, value=25000, step=5000)

df, is_sampled = load_dataset_sample(str(meta["path"]), csv_nrows=csv_limit)

if is_sampled:
    st.info(f"Loaded first **{len(df):,}** rows of `{Path(str(meta['path'])).name}` for fast interactive exploration.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Rows Loaded", f"{df.shape[0]:,}")
k2.metric("Columns", f"{df.shape[1]:,}")
k3.metric("Total Missing Cells", f"{int(df.isna().sum().sum()):,}")
k4.metric("Memory (MB)", f"{df.memory_usage(deep=True).sum() / 1e6:.2f}")

tab1, tab2, tab3, tab4 = st.tabs(["Interactive Preview", "Columns & Missingness", "Descriptive Statistics", "Download Sample"])

with tab1:
    search_col = st.selectbox("Filter by Column (optional)", ["None"] + df.columns.tolist())
    view_df = df
    if search_col != "None":
        if pd.api.types.is_numeric_dtype(df[search_col]):
            c_min, c_max = float(df[search_col].min()), float(df[search_col].max())
            if c_min < c_max:
                lo, hi = st.slider(f"Range for {search_col}", c_min, c_max, (c_min, c_max))
                view_df = df[(df[search_col] >= lo) & (df[search_col] <= hi)]
        else:
            query = st.text_input(f"Contains text in {search_col}")
            if query:
                view_df = df[df[search_col].astype(str).str.contains(query, case=False, na=False)]
    n_preview = st.slider("Preview Rows", 5, 200, 25)
    st.dataframe(view_df.head(n_preview), use_container_width=True)

with tab2:
    schema_df = pd.DataFrame({
        "Column": df.columns,
        "Dtype": df.dtypes.astype(str).values,
        "Non_Null": df.notna().sum().values,
        "Missing_Count": df.isna().sum().values,
        "Missing_Pct": (df.isna().mean().values * 100).round(2),
        "Unique_Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    }).sort_values("Missing_Pct", ascending=False)
    col_search = st.text_input("Search Column Name")
    if col_search:
        schema_df = schema_df[schema_df["Column"].str.contains(col_search, case=False, na=False)]
    st.dataframe(schema_df, use_container_width=True, hide_index=True)

with tab3:
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] > 0:
        st.dataframe(num_df.describe().T[["count", "mean", "std", "min", "50%", "max"]], use_container_width=True)
    else:
        st.info("No numeric columns in this dataset.")

with tab4:
    st.write("Download a CSV preview (up to 5,000 rows) for offline inspection:")
    csv_bytes = df.head(5000).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Preview CSV (max 5,000 rows)",
        data=csv_bytes,
        file_name=f"{Path(str(meta['path'])).stem}_preview.csv",
        mime="text/csv",
    )
