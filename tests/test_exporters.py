from openpyxl import load_workbook

from tenderiq.schemas import TenderExtractionResult
from tenderiq.export.exporters import export_json, export_excel


def test_json_export(tmp_path):
    result = TenderExtractionResult()

    output = tmp_path / "tender_result.json"
    export_json(result, output)

    assert output.exists()

    loaded = TenderExtractionResult.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    assert loaded.pumps == []


def test_excel_export(tmp_path):
    result = TenderExtractionResult()

    output = tmp_path / "tender_result.xlsx"
    export_excel(result, output)

    assert output.exists()

    workbook = load_workbook(output, read_only=True)

    assert "Summary" in workbook.sheetnames
    assert "Pumps" in workbook.sheetnames
    assert "Business Conditions" in workbook.sheetnames
    assert "Excluded Equipment" in workbook.sheetnames
    assert "Validation Flags" in workbook.sheetnames
    assert "Corrigendum Log" in workbook.sheetnames

    workbook.close()