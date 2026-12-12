"""Page 2: Read-Only Jupyter Notebook (.ipynb) Upload & Viewer."""

import sys
from pathlib import Path
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from utils.data_loader import NOTEBOOKS_DIR  # noqa: E402
from utils.notebook_parser import NotebookParseError, ParsedCell, parse_notebook_bytes  # noqa: E402

st.set_page_config(page_title="Notebook Viewer", page_icon="📓", layout="wide")
st.title("Jupyter Notebook Upload & Read-Only Viewer")
st.caption("Security Notice: Uploaded notebooks are parsed structurally via nbformat and NEVER executed. Only saved outputs are displayed.")

src_mode = st.radio(
    "Select Notebook Source",
    ["Upload .ipynb File", "Inspect Existing Project Notebook"],
    horizontal=True,
)

raw_bytes: bytes | None = None
filename: str = ""

if src_mode == "Upload .ipynb File":
    uploaded = st.file_uploader("Upload a Jupyter Notebook (.ipynb)", type=["ipynb"])
    if uploaded is not None:
        raw_bytes = uploaded.read()
        filename = uploaded.name
else:
    proj_nbs = sorted(NOTEBOOKS_DIR.glob("*.ipynb")) if NOTEBOOKS_DIR.exists() else []
    if not proj_nbs:
        st.warning("No project notebooks found in notebooks/.")
    else:
        chosen_name = st.selectbox("Choose Project Notebook", [p.name for p in proj_nbs])
        chosen_path = NOTEBOOKS_DIR / chosen_name
        raw_bytes = chosen_path.read_bytes()
        filename = chosen_name

if raw_bytes is None:
    st.info("Upload a `.ipynb` file above or switch to **Inspect Existing Project Notebook** to view cells and saved outputs.")
    st.stop()

try:
    parsed = parse_notebook_bytes(raw_bytes, filename=filename)
except NotebookParseError as exc:
    st.error(f"Invalid or corrupted notebook: {exc}")
    st.stop()

# Header & Download
top_l, top_r = st.columns([4, 1])
with top_l:
    st.subheader(f"{parsed.title}")
    st.caption(f"Filename: `{parsed.filename}`  |  Kernel: `{parsed.kernel_name}`  |  Language: `{parsed.language_name} {parsed.language_version}`  |  nbformat: `{parsed.nbformat_version}`")
with top_r:
    st.download_button(
        label="Download .ipynb",
        data=raw_bytes,
        file_name=parsed.filename,
        mime="application/x-ipynb+json",
        use_container_width=True,
    )

# KPI Summary
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Cells", parsed.total_cells)
m2.metric("Code Cells", parsed.code_cells)
m3.metric("Markdown Cells", parsed.markdown_cells)
m4.metric("Executed Code Cells", parsed.executed_code_cells)
m5.metric("Cells With Outputs", parsed.cells_with_outputs)

if parsed.code_cells > 0 and parsed.cells_with_outputs == 0:
    st.warning(
        "This notebook has **no saved outputs**. Execute it in a trusted Jupyter environment and save the notebook "
        "before uploading if you want its outputs (plots, tables, and logs) displayed."
    )

# Navigation & Filtering Controls
c_f1, c_f2, c_f3 = st.columns([1.5, 1.5, 1.5])
with c_f1:
    cell_filter = st.selectbox("Filter Cell Type", ["All", "Code Only", "Markdown Only"])
with c_f2:
    view_mode = st.radio("Navigation Mode", ["All Matching Cells", "Cell-by-Cell"], horizontal=True)
with c_f3:
    expand_code = st.checkbox("Expand Code Cells", value=True)

filtered_cells: list[ParsedCell] = [
    c for c in parsed.cells
    if cell_filter == "All"
    or (cell_filter == "Code Only" and c.cell_type == "code")
    or (cell_filter == "Markdown Only" and c.cell_type == "markdown")
]

if not filtered_cells:
    st.info("No cells match the selected filter.")
    st.stop()

if view_mode == "Cell-by-Cell":
    pos = st.slider("Select Cell Position", min_value=1, max_value=len(filtered_cells), value=1)
    cells_to_render = [filtered_cells[pos - 1]]
else:
    cells_to_render = filtered_cells

def render_cell(cell: ParsedCell):
    if cell.cell_type == "markdown":
        with st.container(border=True):
            st.caption(f"Cell #{cell.index + 1} — Markdown")
            st.markdown(cell.source)
    elif cell.cell_type == "code":
        exec_lbl = f"In [{cell.execution_count}]" if cell.execution_count is not None else "In [ ]"
        with st.container(border=True):
            with st.expander(f"Cell #{cell.index + 1} — Code ({exec_lbl})", expanded=expand_code):
                st.code(cell.source, language=parsed.language_name or "python")

            for out in cell.outputs:
                if out.output_type == "stream":
                    st.text(out.text)
                elif out.output_type == "image" and out.image_bytes is not None:
                    st.image(out.image_bytes, use_container_width=False)
                elif out.output_type == "html" and out.html:
                    st.markdown(
                        f"<div style='overflow-x:auto; max-height:420px; border:1px solid #e2e8f0; padding:6px; border-radius:4px;'>{out.html}</div>",
                        unsafe_allow_html=True,
                    )
                elif out.output_type == "text":
                    st.text(out.text)
                elif out.output_type == "error":
                    st.error(f"{out.error_name}: {out.error_value}")
    else:
        with st.container(border=True):
            st.caption(f"Cell #{cell.index + 1} — {cell.cell_type}")
            st.text(cell.source)

for cell in cells_to_render:
    render_cell(cell)
