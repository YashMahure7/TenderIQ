"""Unified tender-pack loader routing PDF, Excel, and image files.

Handles validation, per-file error isolation (one corrupt/locked/unsupported
file never crashes the whole tender pack), OCR/drawing uncertainty flagging,
and builds the ProcessingSummary required by TenderExtractionResult.
"""

from pathlib import Path
from typing import Iterable, Optional

from PIL import Image

from tenderiq.config import NOT_SPECIFIED, AppConfig, get_config
from tenderiq.ingestion import excel_reader, ocr_engine, pdf_reader, vision_reader
from tenderiq.schemas import (
    DocumentChunk,
    ExtractionMethodLiteral,
    FailedFileDetail,
    FileProcessInfo,
    PackIngestionResult,
    ProcessingSummary,
    ReviewLocation,
    SourceReference,
    ValidationFlag,
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".xlsx", ".png", ".jpg", ".jpeg"})


def _read_image_file(
    file_path: Path,
    config: AppConfig,
) -> tuple[list[DocumentChunk], FileProcessInfo, list[ValidationFlag]]:
    """Ingest a PNG or JPG image via local OCR and optional Vision LLM."""
    filename = file_path.name
    # Validate image integrity before OCR.
    with Image.open(file_path) as img:
        img.verify()

    ocr_res = ocr_engine.run_ocr_on_file(file_path, config=config)
    raw_bytes = file_path.read_bytes()
    mime = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"

    vis_res = vision_reader.analyze_image_with_vision(
        image_bytes=raw_bytes,
        mime_type=mime,
        filename=filename,
        page_or_label="Image",
        config=config,
    )

    methods: list[str] = ["ocr"]
    text_parts: list[str] = []
    if ocr_res.text:
        text_parts.append(ocr_res.text)
    if vis_res.used and vis_res.text:
        methods.append("vision_llm")
        text_parts.append(f"[VISION LLM TRANSCRIPTION]\n{vis_res.text}")

    extraction_method: ExtractionMethodLiteral = "ocr+vision_llm" if vis_res.used else "ocr"
    flags: list[ValidationFlag] = []
    warnings: list[str] = []

    # Never present OCR-only drawing/image output as fully verified.
    review_reasons: list[str] = []
    if ocr_res.review_required:
        review_reasons.append(ocr_res.review_reason)
        flags.append(
            ValidationFlag(
                flag_id=f"OCR-{filename}",
                flag_type="ocr_uncertainty",
                severity="medium" if ocr_res.text else "high",
                affected_id=filename,
                description=(
                    f"Image '{filename}' had low OCR confidence ({ocr_res.average_confidence:.2f}). "
                    f"{ocr_res.review_reason}"
                ),
                source_references=[
                    SourceReference(
                        filename=filename,
                        excerpt=ocr_res.text[:160] if ocr_res.text else NOT_SPECIFIED,
                    )
                ],
                review_required=True,
            )
        )

    if not vis_res.used:
        note = "Image/drawing processed with local OCR only (Vision LLM disabled); verify diagram labels and levels."
        review_reasons.append(note)
        warnings.append(note)
        flags.append(
            ValidationFlag(
                flag_id=f"DRAWING-{filename}",
                flag_type="drawing_unverified",
                severity="medium",
                affected_id=filename,
                description=note,
                source_references=[
                    SourceReference(
                        filename=filename,
                        excerpt=ocr_res.text[:160] if ocr_res.text else NOT_SPECIFIED,
                    )
                ],
                review_required=True,
            )
        )

    # Cap confidence when Vision LLM is off so drawing info is never shown as verified.
    confidence = ocr_res.confidence_level
    if not vis_res.used and confidence == "high":
        confidence = "medium"

    chunk = DocumentChunk(
        chunk_id=f"{filename}::img",
        filename=filename,
        file_type="image",
        page_number=1,
        text="\n\n".join(text_parts),
        extraction_method=extraction_method,
        confidence=confidence,
        ocr_confidence=ocr_res.average_confidence,
        review_required=True if (ocr_res.review_required or not vis_res.used) else False,
        review_reason="; ".join(review_reasons) if review_reasons else NOT_SPECIFIED,
        metadata={
            "preprocessing": ocr_res.preprocessing_notes,
            "vision_note": vis_res.reason,
        },
    )

    info = FileProcessInfo(
        filename=filename,
        detected_type="image",
        status="partial" if chunk.review_required else "success",
        pages_or_sheets=1,
        pages_requiring_review=[1] if chunk.review_required else [],
        extraction_methods=methods,
        ocr_average_confidence=ocr_res.average_confidence,
        warnings=warnings,
    )
    return [chunk], info, flags


def ingest_single_file(
    file_path: Path,
    config: Optional[AppConfig] = None,
) -> tuple[list[DocumentChunk], FileProcessInfo, list[ValidationFlag]]:
    """Validate and extract one file, isolating errors so callers stay resilient."""
    cfg = config or get_config()
    path = Path(file_path)
    filename = path.name
    ext = path.suffix.lower()

    if not path.exists() or not path.is_file():
        return (
            [],
            FileProcessInfo(
                filename=filename or str(path),
                detected_type="unknown",
                status="failed",
                error_message="File does not exist or is not a regular file.",
            ),
            [],
        )

    if path.stat().st_size == 0:
        return (
            [],
            FileProcessInfo(
                filename=filename,
                detected_type="unknown",
                status="failed",
                error_message="File is empty (0 bytes).",
            ),
            [],
        )

    if ext not in SUPPORTED_EXTENSIONS:
        return (
            [],
            FileProcessInfo(
                filename=filename,
                detected_type="unknown",
                status="failed",
                error_message=f"Unsupported file extension '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            ),
            [],
        )

    try:
        if ext == ".pdf":
            return pdf_reader.read_pdf(path, config=cfg)
        if ext == ".xlsx":
            return excel_reader.read_excel(path)
        return _read_image_file(path, config=cfg)
    except Exception as exc:
        detected = (
            "excel"
            if ext == ".xlsx"
            else "image"
            if ext in {".png", ".jpg", ".jpeg"}
            else "pdf_digital"
        )
        return (
            [],
            FileProcessInfo(
                filename=filename,
                detected_type=detected,
                status="failed",
                error_message=f"{type(exc).__name__}: {exc}",
            ),
            [],
        )


def ingest_files(
    file_paths: Iterable[Path],
    config: Optional[AppConfig] = None,
) -> PackIngestionResult:
    """Ingest a complete tender pack and build ProcessingSummary + unified chunks."""
    cfg = config or get_config()
    all_chunks: list[DocumentChunk] = []
    files_processed: list[FileProcessInfo] = []
    all_flags: list[ValidationFlag] = []

    failed_details: list[FailedFileDetail] = []
    pages_review: list[ReviewLocation] = []
    hidden_inspected: list[ReviewLocation] = []
    ocr_uncertainty_present = False
    vision_used = False

    paths = [Path(p) for p in file_paths]
    for path in paths:
        chunks, info, flags = ingest_single_file(path, config=cfg)
        all_chunks.extend(chunks)
        files_processed.append(info)
        all_flags.extend(flags)

        if "vision_llm" in info.extraction_methods:
            vision_used = True

        if info.status == "failed":
            failed_details.append(
                FailedFileDetail(filename=info.filename, error_message=info.error_message)
            )

        for chunk in chunks:
            if chunk.is_hidden_sheet:
                hidden_inspected.append(
                    ReviewLocation(
                        filename=chunk.filename,
                        page_or_sheet=chunk.excel_sheet,
                        reason=chunk.review_reason,
                    )
                )
            if chunk.review_required:
                loc = (
                    f"Page {chunk.page_number}"
                    if chunk.page_number != NOT_SPECIFIED
                    else chunk.excel_sheet
                )
                pages_review.append(
                    ReviewLocation(
                        filename=chunk.filename,
                        page_or_sheet=str(loc),
                        reason=chunk.review_reason,
                    )
                )
            if chunk.extraction_method in ("ocr", "ocr+vision_llm") and (
                chunk.review_required or chunk.confidence != "high"
            ):
                ocr_uncertainty_present = True

    summary = ProcessingSummary(
        total_files=len(paths),
        successfully_processed_files=sum(1 for f in files_processed if f.status == "success"),
        partially_processed_files=sum(1 for f in files_processed if f.status == "partial"),
        failed_files=len(failed_details),
        failed_file_details=failed_details,
        pages_requiring_review=pages_review,
        hidden_sheets_inspected=hidden_inspected,
        ocr_uncertainty_present=ocr_uncertainty_present,
    )

    return PackIngestionResult(
        chunks=all_chunks,
        files_processed=files_processed,
        processing_summary=summary,
        flags=all_flags,
        vision_llm_used=vision_used,
    )


def ingest_directory(
    directory_path: Path,
    config: Optional[AppConfig] = None,
) -> PackIngestionResult:
    """Ingest all regular files inside a folder (sorted deterministically by filename)."""
    folder = Path(directory_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"Tender directory not found: {folder}")
    files = sorted((p for p in folder.iterdir() if p.is_file()), key=lambda p: p.name.lower())
    return ingest_files(files, config=config)
