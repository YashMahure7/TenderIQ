"""Ingestion layer: reads PDFs, Excel workbooks, and images into unified DocumentChunks."""

from tenderiq.ingestion.loader import (
    SUPPORTED_EXTENSIONS,
    ingest_directory,
    ingest_files,
    ingest_single_file,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ingest_directory",
    "ingest_files",
    "ingest_single_file",
]
