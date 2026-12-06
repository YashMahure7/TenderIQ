"""Step 2 tests for multi-format ingestion and local OCR.

All test fixtures (digital PDFs, scanned/rotated PDFs, multi-sheet & hidden
Excels, PNG/JPG drawings, corrupt/unsupported files) are generated purely
synthetically inside pytest's tmp_path. Zero confidential files are used.
"""

import io
import sys
from pathlib import Path

import pymupdf
import openpyxl
import pytest
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tenderiq.config import AppConfig  # noqa: E402
from tenderiq.ingestion.loader import ingest_directory, ingest_single_file  # noqa: E402
from tenderiq.schemas import TenderExtractionResult, TenderMetadata  # noqa: E402


def _offline_config() -> AppConfig:
    """Create a deterministic config with Vision LLM explicitly disabled."""
    return AppConfig(_env_file=None, llm_provider="none", enable_vision_llm=False)


def _create_text_image_bytes(
    lines: list[str],
    size: tuple[int, int] = (1000, 420),
    rotate_deg: float = 0.0,
) -> bytes:
    """Render clean high-contrast text onto a white image for synthetic OCR testing."""
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=30)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += 65
    if rotate_deg:
        img = img.rotate(rotate_deg, expand=True, fillcolor="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_digital_pdf(path: Path) -> None:
    """Create a 2-page synthetic digital PDF with prose and a drawn grid table."""
    doc = pymupdf.open()

    # Page 1: Digital text with clause
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        "SYNTHETIC NOTICE INVITING TENDER\n"
        "Clause 3.1: Supply of Centrifugal Booster Pump (Qty: 3 Nos).\n"
        "Rated Capacity: 150 m3/h at Total Dynamic Head 45 m.\n"
        "Earnest Money Deposit (EMD): INR 1,00,000.",
        fontsize=12,
    )

    # Page 2: Digital table with drawn borders so pdfplumber detects structured cells
    p2 = doc.new_page()
    p2.insert_text((50, 45), "Pump Parameter Schedule", fontsize=13)
    rows = [
        ["Parameter", "Value", "Unit"],
        ["Rated Flow", "150", "m3/h"],
        ["Total Head", "45", "m"],
        ["Motor Power", "37", "kW"],
    ]
    x_positions = [50, 220, 340, 440]
    y_top = 70
    row_h = 28
    for r_idx, row in enumerate(rows):
        y0 = y_top + r_idx * row_h
        y1 = y0 + row_h
        for c_idx, cell in enumerate(row):
            rect = pymupdf.Rect(x_positions[c_idx], y0, x_positions[c_idx + 1], y1)
            p2.draw_rect(rect, color=(0, 0, 0), width=1)
            p2.insert_text((x_positions[c_idx] + 6, y0 + 18), cell, fontsize=11)

    doc.save(path)
    doc.close()


def _create_scanned_pdf(path: Path, rotate_deg: float = 0.0) -> None:
    """Create a synthetic image-only (scanned) PDF with zero selectable text."""
    img_bytes = _create_text_image_bytes(
        [
            "ANNEXURE-S: SITE DATA",
            "Ambient Temp Max: 44 C",
            "Suction Lift: 3.5 m",
        ],
        rotate_deg=rotate_deg,
    )
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.insert_image(pymupdf.Rect(30, 30, 812, 420), stream=img_bytes)
    doc.save(path)
    doc.close()


def _create_multisheet_excel(path: Path) -> None:
    """Create an .xlsx file with visible, hidden, draft, merged, and formula cells."""
    wb = openpyxl.Workbook()

    # Sheet 1: Active BOQ with merged header & formula
    ws_main = wb.active
    ws_main.title = "Schedule_A"
    ws_main.merge_cells("A1:C1")
    ws_main["A1"] = "SYNTHETIC PUMP SCHEDULE"
    ws_main["A2"] = "Item"
    ws_main["B2"] = "Qty"
    ws_main["C2"] = "Flow (m3/h)"
    ws_main["A3"] = "Dosing Pump"
    ws_main["B3"] = 2
    ws_main["C3"] = 50
    ws_main["A4"] = "Total Pumps"
    ws_main["B4"] = "=SUM(B3:B3)"  # Uncached formula when saved by openpyxl

    # Sheet 2: Hidden worksheet (must be inspected and flagged, not discarded!)
    ws_hidden = wb.create_sheet("Hidden_Addendum")
    ws_hidden.sheet_state = "hidden"
    ws_hidden["A1"] = "Hidden Note"
    ws_hidden["B1"] = "NPSHa available at intake is 6.2 m"

    # Sheet 3: Possible draft worksheet
    ws_draft = wb.create_sheet("Rev0_draft")
    ws_draft["A1"] = "Old Qty"
    ws_draft["B1"] = 99

    wb.save(path)
    wb.close()


def test_digital_pdf_ingestion_preserves_pages_and_tables(tmp_path: Path) -> None:
    """Digital PDF extracts text and tables page-by-page without triggering OCR."""
    pdf_path = tmp_path / "synth_nit.pdf"
    _create_digital_pdf(pdf_path)

    chunks, info, flags = ingest_single_file(pdf_path, config=_offline_config())
    assert info.status == "success"
    assert info.detected_type == "pdf_digital"
    assert info.pages_or_sheets == 2
    assert not flags
    assert len(chunks) == 2

    assert chunks[0].page_number == 1
    assert "Clause 3.1" in chunks[0].text
    assert chunks[0].extraction_method == "digital_text"

    assert chunks[1].page_number == 2
    assert chunks[1].extraction_method == "digital_text+table_parser"
    assert len(chunks[1].tables) >= 1
    assert "Rated Flow" in chunks[1].text


def test_scanned_pdf_ingestion_uses_local_ocr_without_vision(tmp_path: Path) -> None:
    """Scanned/tilted PDF falls back to local RapidOCR with Vision LLM disabled."""
    scan_path = tmp_path / "synth_scan.pdf"
    _create_scanned_pdf(scan_path, rotate_deg=4.0)

    chunks, info, _ = ingest_single_file(scan_path, config=_offline_config())
    assert info.detected_type == "pdf_scanned"
    assert "ocr" in info.extraction_methods
    assert "vision_llm" not in info.extraction_methods
    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].extraction_method == "ocr"
    assert "ANNEXURE" in chunks[0].text.upper() or "AMBIENT" in chunks[0].text.upper()


def test_excel_reads_hidden_and_draft_sheets_and_formulas(tmp_path: Path) -> None:
    """Excel reader inspects hidden & draft sheets, preserves rows/cells, and flags formulas."""
    xlsx_path = tmp_path / "synth_boq.xlsx"
    _create_multisheet_excel(xlsx_path)

    chunks, info, flags = ingest_single_file(xlsx_path, config=_offline_config())
    assert info.detected_type == "excel"
    assert info.pages_or_sheets == 3
    assert info.hidden_sheets_found == ["Hidden_Addendum"]

    sheet_map = {c.excel_sheet: c for c in chunks}
    assert "Schedule_A" in sheet_map
    assert "Hidden_Addendum" in sheet_map
    assert "Rev0_draft" in sheet_map

    # Hidden sheet must be inspected, not discarded
    hidden_chunk = sheet_map["Hidden_Addendum"]
    assert hidden_chunk.is_hidden_sheet is True
    assert hidden_chunk.review_required is True
    assert "6.2" in hidden_chunk.text

    # Draft sheet flagged
    assert sheet_map["Rev0_draft"].is_draft_sheet is True
    assert sheet_map["Rev0_draft"].review_required is True

    # Formula without cached value in openpyxl-created file is preserved & flagged
    assert "FORMULA_NO_CACHE" in sheet_map["Schedule_A"].text
    assert "Rows 1-4" in sheet_map["Schedule_A"].row_or_cell

    flag_types = {f.flag_type for f in flags}
    assert "hidden_sheet_detected" in flag_types
    assert "draft_sheet_detected" in flag_types


def test_png_and_jpg_images_work_with_ocr_and_mark_unverified(tmp_path: Path) -> None:
    """PNG and JPG images extract text via local OCR and stay marked for review without Vision."""
    png_bytes = _create_text_image_bytes(["HYD-01 CLEAR WATER", "FLOW 200 m3/h", "HEAD 32 m"])
    png_path = tmp_path / "drawing.png"
    png_path.write_bytes(png_bytes)

    jpg_path = tmp_path / "drawing.jpg"
    with Image.open(io.BytesIO(png_bytes)) as im:
        im.convert("RGB").save(jpg_path, format="JPEG")

    for img_path in (png_path, jpg_path):
        chunks, info, flags = ingest_single_file(img_path, config=_offline_config())
        assert info.detected_type == "image"
        assert info.status == "partial"
        assert len(chunks) == 1
        assert chunks[0].extraction_method == "ocr"
        assert chunks[0].review_required is True  # Vision disabled -> drawing never shown verified
        assert any(f.flag_type == "drawing_unverified" for f in flags)
        assert "200" in chunks[0].text or "HEAD" in chunks[0].text.upper()


def test_low_confidence_blank_image_flagged_for_ocr_uncertainty(tmp_path: Path) -> None:
    """Blank/noisy image returns low OCR confidence and raises ocr_uncertainty flag."""
    blank_path = tmp_path / "blank_scan.png"
    Image.new("RGB", (600, 400), "white").save(blank_path)

    chunks, info, flags = ingest_single_file(blank_path, config=_offline_config())
    assert info.status == "partial"
    assert chunks[0].confidence == "low"
    assert chunks[0].review_required is True
    assert any(f.flag_type == "ocr_uncertainty" for f in flags)


def test_corrupt_and_unsupported_files_do_not_crash_loader(tmp_path: Path) -> None:
    """Corrupt PDFs and unsupported extensions fail safely without aborting."""
    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"NOT A REAL PDF FILE 12345")

    unsupported = tmp_path / "readme.txt"
    unsupported.write_text("Plain text file", encoding="utf-8")

    chunks_bad, info_bad, _ = ingest_single_file(corrupt_pdf, config=_offline_config())
    assert chunks_bad == []
    assert info_bad.status == "failed"
    assert info_bad.error_message != "Not specified"

    chunks_unsup, info_unsup, _ = ingest_single_file(unsupported, config=_offline_config())
    assert chunks_unsup == []
    assert info_unsup.status == "failed"
    assert "Unsupported" in info_unsup.error_message


def test_mixed_tender_pack_unified_output_and_schema_compatibility(tmp_path: Path) -> None:
    """Full mixed pack produces unified DocumentChunks and valid ProcessingSummary."""
    _create_digital_pdf(tmp_path / "01_nit.pdf")
    _create_scanned_pdf(tmp_path / "02_site_scan.pdf")
    _create_multisheet_excel(tmp_path / "03_boq.xlsx")
    (tmp_path / "04_drawing.png").write_bytes(
        _create_text_image_bytes(["PUMP HOUSE SECTION", "TDH 55 m"])
    )
    (tmp_path / "05_corrupt.pdf").write_bytes(b"%PDF-corrupt-bytes")

    pack = ingest_directory(tmp_path, config=_offline_config())
    summary = pack.processing_summary

    assert pack.vision_llm_used is False
    assert summary.total_files == 5
    assert summary.successfully_processed_files + summary.partially_processed_files == 4
    assert summary.successfully_processed_files >= 1  # 01_nit.pdf (and crisp OCR scan)
    assert summary.failed_files == 1  # 05_corrupt.pdf
    assert summary.partially_processed_files >= 2  # 03_boq.xlsx + 04_drawing.png
    assert len(summary.hidden_sheets_inspected) == 1
    assert len(summary.pages_requiring_review) >= 2

    # Verify compatibility with Step 1 TenderExtractionResult schema
    first_chunk = pack.chunks[0]
    src_ref = first_chunk.to_source_reference(clause="Clause 3.1", excerpt="Rated Capacity: 150 m3/h")
    assert src_ref.filename == "01_nit.pdf"
    assert src_ref.page_number == 1

    result = TenderExtractionResult(
        tender_metadata=TenderMetadata(
            tender_id="SYNTH-MIXED-01",
            vision_llm_used=pack.vision_llm_used,
            files_processed=pack.files_processed,
        ),
        processing_summary=pack.processing_summary,
        conflicts_and_flags=pack.flags,
    )
    roundtrip = TenderExtractionResult.model_validate_json(result.model_dump_json())
    assert roundtrip.processing_summary.total_files == 5
    assert roundtrip.processing_summary.failed_files == 1
