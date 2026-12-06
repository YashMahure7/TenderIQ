"""PDF ingestion module using PyMuPDF and pdfplumber.

Processes PDFs page by page:
1. Extracts digital text (PyMuPDF) and structured tables (pdfplumber).
2. Detects scanned or image-based pages when digital text is insufficient.
3. Falls back to local RapidOCR (and optional Vision LLM if enabled).
4. Preserves exact filename and 1-based page numbers on every chunk.
"""

import re
from pathlib import Path
from typing import Optional

import pymupdf
import pdfplumber

from tenderiq.config import NOT_SPECIFIED, AppConfig, get_config
from tenderiq.ingestion import ocr_engine, vision_reader
from tenderiq.schemas import (
    DocumentChunk,
    ExtractionMethodLiteral,
    FileProcessInfo,
    FileTypeLiteral,
    SourceReference,
    ValidationFlag,
)


def _format_table_markdown(rows: list[list[str]]) -> str:
    """Convert a cleaned 2D table into readable pipe-delimited Markdown."""
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    lines = ["| " + " | ".join(padded[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * col_count) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _clean_plumber_tables(raw_tables: list[list[list[Optional[str]]]]) -> list[list[list[str]]]:
    """Normalize pdfplumber table cells by stripping whitespace and dropping empty rows."""
    cleaned_tables: list[list[list[str]]] = []
    for table in raw_tables:
        cleaned_rows: list[list[str]] = []
        for row in table or []:
            cells = [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
            if any(cells):
                cleaned_rows.append(cells)
        if cleaned_rows:
            cleaned_tables.append(cleaned_rows)
    return cleaned_tables


def read_pdf(
    file_path: Path,
    config: Optional[AppConfig] = None,
) -> tuple[list[DocumentChunk], FileProcessInfo, list[ValidationFlag]]:
    """Read a PDF file page by page into DocumentChunks, FileProcessInfo, and flags."""
    cfg = config or get_config()
    filename = file_path.name
    chunks: list[DocumentChunk] = []
    flags: list[ValidationFlag] = []

    methods_used: set[str] = set()
    pages_requiring_review: list[int] = []
    ocr_scores: list[float] = []
    warnings: list[str] = []
    digital_page_count = 0
    ocr_page_count = 0

    fitz_doc = pymupdf.open(file_path)
    try:
        if fitz_doc.is_encrypted:
            raise ValueError("PDF is password-protected / encrypted.")
        if fitz_doc.page_count == 0:
            raise ValueError("PDF has zero pages.")

        with pdfplumber.open(file_path) as plumber_doc:
            total_pages = fitz_doc.page_count
            for idx in range(total_pages):
                page_num = idx + 1
                fitz_page = fitz_doc.load_page(idx)
                plumber_page = plumber_doc.pages[idx] if idx < len(plumber_doc.pages) else None

                digital_text = (fitz_page.get_text("text") or "").strip()
                raw_tables = plumber_page.extract_tables() if plumber_page is not None else []
                cleaned_tables = _clean_plumber_tables(raw_tables)
                tables_md = "\n\n".join(_format_table_markdown(t) for t in cleaned_tables)

                meaningful_chars = len(re.sub(r"\s+", "", digital_text)) + len(
                    re.sub(r"[\s|\-]+", "", tables_md)
                )

                if meaningful_chars >= cfg.min_digital_chars_per_page:
                    # Digital page path
                    digital_page_count += 1
                    combined_parts = [p for p in (digital_text, tables_md) if p]
                    combined_text = "\n\n[EXTRACTED TABLES]\n".join(
                        [digital_text, tables_md]
                    ) if (digital_text and tables_md) else "\n\n".join(combined_parts)

                    method: ExtractionMethodLiteral = (
                        "digital_text+table_parser" if cleaned_tables else "digital_text"
                    )
                    methods_used.add("digital_text")
                    if cleaned_tables:
                        methods_used.add("table_parser")

                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{filename}::p{page_num:03d}",
                            filename=filename,
                            file_type="pdf_digital",
                            page_number=page_num,
                            text=combined_text,
                            tables=cleaned_tables,
                            extraction_method=method,
                            confidence="high",
                            review_required=False,
                            metadata={"rotation_deg": fitz_page.rotation},
                        )
                    )
                else:
                    # Scanned / image-based page path -> render to PNG and run local OCR
                    ocr_page_count += 1
                    pix = fitz_page.get_pixmap(dpi=cfg.ocr_dpi)
                    png_bytes = pix.tobytes("png")
                    ocr_res = ocr_engine.run_ocr_on_bytes(png_bytes, config=cfg)
                    methods_used.add("ocr")
                    ocr_scores.append(ocr_res.average_confidence)

                    vis_res = vision_reader.analyze_image_with_vision(
                        image_bytes=png_bytes,
                        mime_type="image/png",
                        filename=filename,
                        page_or_label=f"Page {page_num}",
                        config=cfg,
                    )

                    text_parts = []
                    if ocr_res.text:
                        text_parts.append(ocr_res.text)
                    if vis_res.used and vis_res.text:
                        methods_used.add("vision_llm")
                        text_parts.append(f"[VISION LLM TRANSCRIPTION]\n{vis_res.text}")

                    method = "ocr+vision_llm" if vis_res.used else "ocr"
                    review_required = ocr_res.review_required
                    review_reason = ocr_res.review_reason

                    if review_required:
                        pages_requiring_review.append(page_num)
                        flags.append(
                            ValidationFlag(
                                flag_id=f"OCR-{filename}-P{page_num}",
                                flag_type="ocr_uncertainty",
                                severity="medium" if ocr_res.text else "high",
                                affected_id=f"{filename}:Page {page_num}",
                                description=(
                                    f"Page {page_num} of '{filename}' used local OCR with "
                                    f"confidence {ocr_res.average_confidence:.2f}. {review_reason}"
                                ),
                                source_references=[
                                    SourceReference(
                                        filename=filename,
                                        page_number=page_num,
                                        excerpt=ocr_res.text[:160] if ocr_res.text else NOT_SPECIFIED,
                                    )
                                ],
                                review_required=True,
                            )
                        )

                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{filename}::p{page_num:03d}",
                            filename=filename,
                            file_type="pdf_scanned",
                            page_number=page_num,
                            text="\n\n".join(text_parts),
                            tables=cleaned_tables,
                            extraction_method=method,
                            confidence=ocr_res.confidence_level,
                            ocr_confidence=ocr_res.average_confidence,
                            review_required=review_required,
                            review_reason=review_reason,
                            metadata={
                                "rotation_deg": fitz_page.rotation,
                                "preprocessing": ocr_res.preprocessing_notes,
                                "vision_note": vis_res.reason,
                            },
                        )
                    )
    finally:
        fitz_doc.close()

    if digital_page_count > 0 and ocr_page_count > 0:
        detected_type: FileTypeLiteral = "pdf_mixed"
    elif ocr_page_count > 0:
        detected_type = "pdf_scanned"
    else:
        detected_type = "pdf_digital"

    # Keep file-level type consistent across chunks while preserving extraction_method per page.
    for chunk in chunks:
        chunk.file_type = detected_type

    avg_ocr = round(sum(ocr_scores) / len(ocr_scores), 4) if ocr_scores else NOT_SPECIFIED
    if pages_requiring_review:
        warnings.append(
            f"OCR uncertainty on page(s) {pages_requiring_review}; manual review recommended."
        )

    file_status = "partial" if pages_requiring_review else "success"
    info = FileProcessInfo(
        filename=filename,
        detected_type=detected_type,
        status=file_status,
        pages_or_sheets=len(chunks),
        pages_requiring_review=pages_requiring_review,
        extraction_methods=sorted(methods_used),
        ocr_average_confidence=avg_ocr,
        warnings=warnings,
    )
    return chunks, info, flags
