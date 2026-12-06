
"""Main TenderIQ pipeline."""

from pathlib import Path
from typing import Iterable

from pydantic import BaseModel

from tenderiq.schemas import TenderExtractionResult, TenderMetadata
from tenderiq.ingestion.loader import ingest_files
from tenderiq.extraction.pump_extractor import extract_pumps
from tenderiq.extraction.condition_extractor import extract_conditions
from tenderiq.validation.validator import validate_extraction
from tenderiq.llm.client import LLMClient


class ExtractedTenderMetadata(BaseModel):
    """Basic identifying information extracted from tender documents."""

    tender_id: str = "Not specified"
    tender_title: str = "Not specified"
    issuing_authority: str = "Not specified"
    project_location: str = "Not specified"


METADATA_PROMPT = """
Extract the general tender information from the provided documents.

Return:
- tender_id: Tender reference number or tender ID.
- tender_title: Official title or name of the tender.
- issuing_authority: Organization or department issuing the tender.
- project_location: Location where the project or equipment is required.

Rules:
1. Use only information explicitly present in the documents.
2. Do not guess or infer missing information.
3. If a value is absent, return exactly "Not specified".
4. Do not confuse the bidder's address with the project location.
5. Return only valid JSON matching the requested structure.
"""


def extract_tender_metadata(ingestion, client):
    """Extract tender identification fields from document chunks."""

    if not ingestion.chunks:
        return ExtractedTenderMetadata()

    results = client.generate_structured_batched(
        prompt=METADATA_PROMPT,
        response_model=ExtractedTenderMetadata,
        chunks=ingestion.chunks,
    ) or []

    # Combine results from batches without replacing known values
    metadata = ExtractedTenderMetadata()

    for item in results:
        for field in (
            "tender_id",
            "tender_title",
            "issuing_authority",
            "project_location",
        ):
            value = getattr(item, field)

            if (
                value
                and value.strip().lower() != "not specified"
                and getattr(metadata, field) == "Not specified"
            ):
                setattr(metadata, field, value.strip())

    return metadata



def classify_documents(ingestion):
    """Classify each uploaded document using filename and extracted page text."""
    role_rules = [
        ("corrigendum", ("corrigendum", "addendum")),
        ("boq", ("bill of quantities", "schedule of quantities", "boq")),
        ("existing_equipment", ("existing pumps", "existing equipment", "existing raw water pumps")),
        ("main_nit", ("notice inviting tender", "nit", "tender document")),
        ("fluid_report", ("water quality report", "raw water quality", "water analysis")),
        ("site_data", ("site data", "site conditions", "project site")),
        ("drawing", ("drawing", "p&id", "general arrangement")),
    ]

    for file_info in ingestion.files_processed:
        filename = file_info.filename.lower()
        chunks = [c for c in ingestion.chunks if c.filename == file_info.filename]
        text = " ".join(
            (c.text or "") + " " + " ".join(
                str(cell) for table in (c.tables or []) for row in table for cell in row
            )
            for c in chunks
        ).lower()
        combined = f"{filename} {text}"

        role = "other"
        for candidate, terms in role_rules:
            if any(term in combined for term in terms):
                role = candidate
                break

        reference_only = (
            "for reference only" in combined
            or "reference purpose only" in combined
            or "not for design" in combined
        )
        # Existing equipment schedules are historical/reference data unless the
        # document explicitly says they are contractual requirements.
        if role == "existing_equipment" and not any(
            phrase in combined for phrase in
            ("shall be supplied", "new pump requirement", "scope of supply")
        ):
            reference_only = True

        file_info.detected_role = role
        document_role = (
            "reference_only" if reference_only else
            "amendment" if role == "corrigendum" else
            "contractual_requirement" if role in {"main_nit", "boq"} else
            "supporting_information" if role != "other" else
            "unknown"
        )
        for chunk in chunks:
            chunk.metadata = dict(chunk.metadata or {})
            chunk.metadata["document_type"] = role
            chunk.metadata["document_role"] = document_role


def process_tender_pack(file_paths: Iterable[Path], llm_client=None):
    """Process tender files and return structured extraction results."""

    # 1. Read all uploaded files.
    ingestion = ingest_files(list(file_paths))

    # 2. Classify documents before extracting technical/business information.
    classify_documents(ingestion)

    # 3. Initialize the LLM client.
    client = llm_client or LLMClient()

    # 4. Extract general tender metadata.
    metadata_result = extract_tender_metadata(ingestion, client)

    # 5. Extract pump specifications.
    pump_result = extract_pumps(ingestion, llm_client=client)

    # 6. Extract business conditions.
    condition_result = extract_conditions(ingestion, llm_client=client)

    # 7. Combine all results.
    result = TenderExtractionResult(
        tender_metadata=TenderMetadata(
            tender_id=metadata_result.tender_id,
            tender_title=metadata_result.tender_title,
            issuing_authority=metadata_result.issuing_authority,
            project_location=metadata_result.project_location,
            files_processed=ingestion.files_processed,
            vision_llm_used=ingestion.vision_llm_used,
        ),
        processing_summary=ingestion.processing_summary,
        pumps=pump_result.pumps,
        non_pump_equipment_excluded=pump_result.non_pump_equipment_excluded,
        non_technical_conditions=condition_result,
        conflicts_and_flags=list(ingestion.flags),
    )

    # 8. Validate the extracted information.
    validation_flags = validate_extraction(result)
    result.conflicts_and_flags.extend(validation_flags)

    return result
