"""Read-only Jupyter Notebook (.ipynb) parser.

SECURITY: This module ONLY parses JSON/nbformat structures and saved outputs.
It NEVER executes arbitrary notebook code (no exec, eval, or nbclient).
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any

import nbformat


class NotebookParseError(Exception):
    """Raised when an uploaded file is not a valid Jupyter Notebook."""


@dataclass
class ParsedOutput:
    output_type: str
    text: str = ""
    html: str = ""
    image_bytes: bytes | None = None
    image_mime: str = ""
    error_name: str = ""
    error_value: str = ""


@dataclass
class ParsedCell:
    index: int
    cell_type: str
    source: str
    execution_count: int | None = None
    outputs: list[ParsedOutput] = field(default_factory=list)


@dataclass
class ParsedNotebook:
    filename: str
    title: str
    nbformat_version: str
    kernel_name: str
    language_name: str
    language_version: str
    total_cells: int
    code_cells: int
    markdown_cells: int
    raw_cells: int
    executed_code_cells: int
    cells_with_outputs: int
    cells: list[ParsedCell]


def _join_text(val: Any) -> str:
    if isinstance(val, list):
        return "".join(str(x) for x in val)
    return str(val) if val is not None else ""


def _extract_title(cells: list[ParsedCell], fallback: str) -> str:
    for c in cells:
        if c.cell_type == "markdown":
            for line in c.source.splitlines():
                stripped = line.strip()
                if stripped.startswith("# "):
                    return stripped[2:].strip()
    return fallback


def _parse_outputs(raw_outputs: list[dict[str, Any]]) -> list[ParsedOutput]:
    parsed: list[ParsedOutput] = []
    for out in raw_outputs:
        otype = out.get("output_type", "")
        if otype == "stream":
            parsed.append(ParsedOutput(output_type="stream", text=_join_text(out.get("text", ""))))
        elif otype in ("display_data", "execute_result"):
            data = out.get("data", {})
            if "image/png" in data:
                b64 = _join_text(data["image/png"]).strip()
                parsed.append(ParsedOutput(
                    output_type="image",
                    image_bytes=base64.b64decode(b64),
                    image_mime="image/png",
                ))
            elif "image/jpeg" in data:
                b64 = _join_text(data["image/jpeg"]).strip()
                parsed.append(ParsedOutput(
                    output_type="image",
                    image_bytes=base64.b64decode(b64),
                    image_mime="image/jpeg",
                ))
            elif "text/html" in data:
                parsed.append(ParsedOutput(
                    output_type="html",
                    html=_join_text(data["text/html"]),
                    text=_join_text(data.get("text/plain", "")),
                ))
            elif "text/plain" in data:
                parsed.append(ParsedOutput(
                    output_type="text",
                    text=_join_text(data["text/plain"]),
                ))
        elif otype == "error":
            tb = "\n".join(out.get("traceback", []))
            parsed.append(ParsedOutput(
                output_type="error",
                error_name=str(out.get("ename", "Error")),
                error_value=str(out.get("evalue", "")),
                text=tb,
            ))
    return parsed


def parse_notebook_bytes(raw_bytes: bytes, filename: str = "uploaded.ipynb") -> ParsedNotebook:
    """Parse raw .ipynb bytes into a structured, read-only ParsedNotebook."""
    if not raw_bytes:
        raise NotebookParseError("The uploaded file is empty.")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NotebookParseError(f"File is not valid UTF-8 text: {exc}") from exc

    try:
        raw_json = json.loads(text)
    except json.JSONDecodeError as exc:
        raise NotebookParseError(f"Invalid JSON structure in notebook: {exc}") from exc

    if not isinstance(raw_json, dict) or "cells" not in raw_json:
        raise NotebookParseError("Missing required 'cells' key; file does not appear to be a valid .ipynb notebook.")

    try:
        nb = nbformat.reads(text, as_version=4)
    except Exception as exc:
        raise NotebookParseError(f"Unable to parse notebook with nbformat: {exc}") from exc

    parsed_cells: list[ParsedCell] = []
    code_cnt = md_cnt = raw_cnt = exec_cnt = out_cnt = 0

    for idx, cell in enumerate(nb.cells):
        ctype = cell.get("cell_type", "raw")
        source = _join_text(cell.get("source", ""))
        if ctype == "code":
            code_cnt += 1
            ec = cell.get("execution_count")
            if ec is not None:
                exec_cnt += 1
            outs = _parse_outputs(cell.get("outputs", []))
            if outs:
                out_cnt += 1
            parsed_cells.append(ParsedCell(
                index=idx,
                cell_type="code",
                source=source,
                execution_count=ec,
                outputs=outs,
            ))
        elif ctype == "markdown":
            md_cnt += 1
            parsed_cells.append(ParsedCell(index=idx, cell_type="markdown", source=source))
        else:
            raw_cnt += 1
            parsed_cells.append(ParsedCell(index=idx, cell_type=ctype, source=source))

    meta = nb.get("metadata", {})
    ks = meta.get("kernelspec", {})
    li = meta.get("language_info", {})
    nb_ver = f"{nb.get('nbformat', 4)}.{nb.get('nbformat_minor', 0)}"

    return ParsedNotebook(
        filename=filename,
        title=_extract_title(parsed_cells, fallback=filename),
        nbformat_version=nb_ver,
        kernel_name=str(ks.get("display_name") or ks.get("name") or "Unknown"),
        language_name=str(li.get("name") or ks.get("language") or "python"),
        language_version=str(li.get("version") or "Unknown"),
        total_cells=len(parsed_cells),
        code_cells=code_cnt,
        markdown_cells=md_cnt,
        raw_cells=raw_cnt,
        executed_code_cells=exec_cnt,
        cells_with_outputs=out_cnt,
        cells=parsed_cells,
    )
