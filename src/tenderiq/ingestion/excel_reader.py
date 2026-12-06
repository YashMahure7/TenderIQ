"""Excel (.xlsx) ingestion module using openpyxl.

Reads every worksheet including hidden and veryHidden tabs, inspects formula
cells alongside cached values, flags hidden/draft sheets instead of discarding
them, and preserves sheet names, row numbers, and cell coordinates.
"""

import re
from pathlib import Path
from typing import Optional

import openpyxl
from openpyxl.utils import get_column_letter

from tenderiq.config import NOT_SPECIFIED
from tenderiq.schemas import (
    DocumentChunk,
    FileProcessInfo,
    SourceReference,
    ValidationFlag,
)

# Pattern detecting draft/superseded worksheet names without hardcoding tender names.
_DRAFT_SHEET_RE = re.compile(
    r"(draft|rev\s*0|\bold\b|backup|temp|obsolete|superseded)",
    re.IGNORECASE,
)


def _build_merged_cell_lookup(ws: openpyxl.worksheet.worksheet.Worksheet) -> dict[tuple[int, int], object]:
    """Map every cell inside a merged range to the top-left cell's value."""
    lookup: dict[tuple[int, int], object] = {}
    for merged_range in ws.merged_cells.ranges:
        top_left_val = ws.cell(merged_range.min_row, merged_range.min_col).value
        if top_left_val is None:
            continue
        for row in range(merged_range.min_row, merged_range.max_row + 1):
            for col in range(merged_range.min_col, merged_range.max_col + 1):
                lookup[(row, col)] = top_left_val
    return lookup


def _format_cell_value(
    cached_val: object,
    raw_formula_val: object,
) -> tuple[str, bool, bool]:
    """Return (display_text, is_formula, missing_cached_value)."""
    is_formula = isinstance(raw_formula_val, str) and raw_formula_val.startswith("=")
    if is_formula:
        if cached_val is None:
            return f"[FORMULA_NO_CACHE: {raw_formula_val}]", True, True
        return f"{cached_val} [formula: {raw_formula_val}]", True, False

    if cached_val is None:
        return "", False, False
    return re.sub(r"\s+", " ", str(cached_val)).strip(), False, False


def read_excel(
    file_path: Path,
) -> tuple[list[DocumentChunk], FileProcessInfo, list[ValidationFlag]]:
    """Read all worksheets of an .xlsx file into DocumentChunks, info, and flags."""
    filename = file_path.name
    chunks: list[DocumentChunk] = []
    flags: list[ValidationFlag] = []
    hidden_sheets: list[str] = []
    warnings: list[str] = []

    wb_values = openpyxl.load_workbook(file_path, data_only=True, read_only=False)
    wb_formulas = openpyxl.load_workbook(file_path, data_only=False, read_only=False)

    try:
        for sheet_name in wb_values.sheetnames:
            ws_val = wb_values[sheet_name]
            ws_form = wb_formulas[sheet_name]

            sheet_state = getattr(ws_val, "sheet_state", "visible")
            is_hidden = sheet_state != "visible"
            is_draft = bool(_DRAFT_SHEET_RE.search(sheet_name))

            if is_hidden:
                hidden_sheets.append(sheet_name)
                warnings.append(f"Hidden worksheet '{sheet_name}' (state={sheet_state}) was inspected.")
                flags.append(
                    ValidationFlag(
                        flag_id=f"HIDDEN-{filename}-{sheet_name}",
                        flag_type="hidden_sheet_detected",
                        severity="medium",
                        affected_id=f"{filename}::{sheet_name}",
                        description=(
                            f"Worksheet '{sheet_name}' in '{filename}' is hidden ({sheet_state}). "
                            "It was inspected rather than discarded; verify whether it is active."
                        ),
                        source_references=[
                            SourceReference(filename=filename, excel_sheet=sheet_name)
                        ],
                        review_required=True,
                    )
                )

            if is_draft:
                warnings.append(f"Possible draft/superseded worksheet '{sheet_name}' detected.")
                flags.append(
                    ValidationFlag(
                        flag_id=f"DRAFT-{filename}-{sheet_name}",
                        flag_type="draft_sheet_detected",
                        severity="medium",
                        affected_id=f"{filename}::{sheet_name}",
                        description=(
                            f"Worksheet '{sheet_name}' in '{filename}' appears to be a draft or "
                            "earlier revision; confirm it does not conflict with final sheets."
                        ),
                        source_references=[
                            SourceReference(filename=filename, excel_sheet=sheet_name)
                        ],
                        review_required=True,
                    )
                )

            merged_lookup = _build_merged_cell_lookup(ws_val)
            table_rows: list[list[str]] = []
            formatted_lines: list[str] = []

            formula_count = 0
            uncached_formula_count = 0
            first_row: Optional[int] = None
            last_row: Optional[int] = None
            min_col_idx: Optional[int] = None
            max_col_idx: Optional[int] = None

            max_row = ws_val.max_row or 0
            max_col = ws_val.max_column or 0

            for r in range(1, max_row + 1):
                row_pairs: list[str] = []
                raw_cells: list[str] = []
                for c in range(1, max_col + 1):
                    cached = ws_val.cell(r, c).value
                    if cached is None and (r, c) in merged_lookup:
                        cached = merged_lookup[(r, c)]
                    raw_form = ws_form.cell(r, c).value

                    cell_text, is_f, no_cache = _format_cell_value(cached, raw_form)
                    if is_f:
                        formula_count += 1
                    if no_cache:
                        uncached_formula_count += 1

                    raw_cells.append(cell_text)
                    if cell_text:
                        col_letter = get_column_letter(c)
                        row_pairs.append(f"{col_letter}{r}: {cell_text}")
                        min_col_idx = c if min_col_idx is None else min(min_col_idx, c)
                        max_col_idx = c if max_col_idx is None else max(max_col_idx, c)

                if row_pairs:
                    first_row = r if first_row is None else first_row
                    last_row = r
                    table_rows.append(raw_cells)
                    formatted_lines.append(f"Row {r} | " + " | ".join(row_pairs))

            row_or_cell = (
                f"Rows {first_row}-{last_row}, Cols {get_column_letter(min_col_idx)}-{get_column_letter(max_col_idx)}"
                if first_row is not None and last_row is not None and min_col_idx and max_col_idx
                else NOT_SPECIFIED
            )

            review_reasons: list[str] = []
            if is_hidden:
                review_reasons.append(f"Hidden worksheet ({sheet_state})")
            if is_draft:
                review_reasons.append("Possible draft/superseded worksheet name")
            if uncached_formula_count > 0:
                review_reasons.append(
                    f"{uncached_formula_count} formula cell(s) have no cached evaluated value"
                )
                warnings.append(
                    f"Sheet '{sheet_name}' has {uncached_formula_count} formula cell(s) missing cached values."
                )

            sheet_header = f"[Sheet: {sheet_name} | state={sheet_state} | draft_suspect={is_draft}]"
            full_text = (
                f"{sheet_header}\n" + "\n".join(formatted_lines)
                if formatted_lines
                else f"{sheet_header}\n(Empty worksheet)"
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{filename}::{sheet_name}",
                    filename=filename,
                    file_type="excel",
                    excel_sheet=sheet_name,
                    row_or_cell=row_or_cell,
                    text=full_text,
                    tables=[table_rows] if table_rows else [],
                    extraction_method="excel_parser",
                    confidence="low" if (is_hidden or is_draft or uncached_formula_count) else "high",
                    review_required=bool(review_reasons),
                    review_reason="; ".join(review_reasons) if review_reasons else NOT_SPECIFIED,
                    is_hidden_sheet=is_hidden,
                    is_draft_sheet=is_draft,
                    metadata={
                        "sheet_state": sheet_state,
                        "formula_count": formula_count,
                        "uncached_formula_count": uncached_formula_count,
                        "non_empty_rows": len(formatted_lines),
                    },
                )
            )
    finally:
        wb_values.close()
        wb_formulas.close()

    file_status = "partial" if any(c.review_required for c in chunks) else "success"
    info = FileProcessInfo(
        filename=filename,
        detected_type="excel",
        status=file_status,
        pages_or_sheets=len(chunks),
        hidden_sheets_found=hidden_sheets,
        extraction_methods=["excel_parser"],
        warnings=warnings,
    )
    return chunks, info, flags
