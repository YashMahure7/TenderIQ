"""Export TenderIQ results to JSON and Excel."""

import json
from pathlib import Path

import pandas as pd

from tenderiq.schemas import TenderExtractionResult


def export_json(result: TenderExtractionResult, output_path: Path) -> Path:
    """Save the complete tender extraction result as JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        file.write(result.model_dump_json(indent=2))

    return output_path


def _records(items):
    """Convert Pydantic models into Excel-friendly dictionaries."""
    rows = []

    for item in items:
        data = item.model_dump(mode="json")

        # Convert nested lists and dictionaries into readable JSON cells.
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                data[key] = json.dumps(value, ensure_ascii=False)

        rows.append(data)

    return rows


def export_excel(result: TenderExtractionResult, output_path: Path) -> Path:
    """Save tender information into separate Excel worksheets."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        **result.tender_metadata.model_dump(mode="json"),
        **result.processing_summary.model_dump(mode="json"),
    }

    sheets = {
        "Summary": pd.DataFrame([{
            key: json.dumps(value, ensure_ascii=False)
            if isinstance(value, (dict, list)) else value
            for key, value in summary.items()
        }]),
        "Pumps": pd.DataFrame(_records(result.pumps)),
        "Business Conditions": pd.DataFrame(
            _records(result.non_technical_conditions)
        ),
        "Excluded Equipment": pd.DataFrame(
            _records(result.non_pump_equipment_excluded)
        ),
        "Validation Flags": pd.DataFrame(
            _records(result.conflicts_and_flags)
        ),
        "Corrigendum Log": pd.DataFrame(
            _records(result.corrigendum_log)
        ),
    }

    # Keep an empty worksheet readable instead of producing a blank file.
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, dataframe in sheets.items():
            if dataframe.empty:
                dataframe = pd.DataFrame({"Information": ["No records found"]})

            dataframe.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
            )

            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions

            # Set practical column widths.
            for column in worksheet.columns:
                max_length = max(
                    len(str(cell.value or "")) for cell in column
                )
                worksheet.column_dimensions[
                    column[0].column_letter
                ].width = min(max(max_length + 2, 12), 45)

    return output_path