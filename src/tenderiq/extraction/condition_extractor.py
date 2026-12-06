
"""Extract important business conditions from tender documents."""

from pydantic import BaseModel, Field

from tenderiq.schemas import (
    TenderCondition,
    ParameterRecord,
)
from tenderiq.llm.client import LLMClient


class ExtractedCondition(BaseModel):
    title: str
    category: str
    importance: str
    importance_reason: str
    statement: str
    # Optional atomic value/unit for conditions that contain a measurable value.
    value: str = "Not specified"
    unit: str = "Not specified"
    # Exact supporting phrase copied from the cited source chunk.
    source_evidence: str = ""
    source_chunk_ids: list[str] = Field(default_factory=list)


class ConditionExtractionResult(BaseModel):
    conditions: list[ExtractedCondition] = Field(default_factory=list)


PROMPT = """
Extract all important non-technical business conditions from the tender.
Return one condition per independently meaningful requirement or site parameter.
Do not combine unrelated measurable parameters into one condition. For example,
separate seismic zone, wind speed, soil bearing capacity, rainfall, and atmospheric
conditions into distinct records when each is stated independently.

Look for:
- Eligibility and qualification
- Documents to submit
- Submission deadlines
- EMD, deposits and fees
- Penalties and liquidated damages
- Payment and contract terms
- Delivery and site conditions
- Warranty and maintenance
- Other unusual business conditions

Rules:
1. Do not extract pump technical specifications here.
2. Do not guess missing information.
3. Preserve the original meaning and important numbers.
4. Mark business-critical conditions as critical.
5. Mark ordinary administrative conditions as routine.
6. Use only these categories:
eligibility_qualification, documents_to_submit, deadlines,
deposits_and_fees, penalties_and_ld, payment_and_contract,
site_and_delivery, warranty_and_maintenance,
other_business_critical.
7. For every condition, return the exact source_chunk_ids from the provided
   document chunks. Never invent or modify a chunk ID.
8. If a condition is supported by multiple chunks, return all relevant chunk IDs.
9. Return value and unit separately when the condition contains a clear value
   and unit. Otherwise use "Not specified" for value/unit.
10. source_evidence must be the shortest exact verbatim phrase that supports
    the condition, copied from one of its cited source chunks. Do not paraphrase.
11. Return structured data only.
"""


def _normalize_text(value):
    """Normalize whitespace and case for exact phrase matching."""
    return " ".join(str(value or "").lower().split())


def _chunk_text(chunk):
    """Include extracted text and table cells when checking evidence."""
    table_text = " ".join(
        str(cell)
        for table in (getattr(chunk, "tables", None) or [])
        for row in table
        for cell in row
    )
    return f"{getattr(chunk, 'text', '') or ''} {table_text}"


def get_condition_references(item, ingestion, chunk_map):
    """Resolve cited chunks and verify exact, field-specific source evidence."""
    references = []
    seen = set()
    evidence = (item.source_evidence or "").strip()
    normalized_evidence = _normalize_text(evidence)

    for chunk_id in item.source_chunk_ids:
        chunk = chunk_map.get(chunk_id)
        if chunk is None or chunk_id in seen:
            continue
        seen.add(chunk_id)

        source_text = _chunk_text(chunk)
        matched = bool(
            normalized_evidence
            and normalized_evidence in _normalize_text(source_text)
        )
        excerpt = (
            evidence if matched
            else (source_text[:500] or "Not specified")
        )
        reference = chunk.to_source_reference(excerpt=excerpt)
        # Keep the original reference metadata, but explicitly record whether
        # the supplied evidence phrase was found in this exact chunk.
        reference = reference.model_copy(update={
            "grounding_verified": matched,
            "grounding_note": (
                "Exact supporting text matched in source chunk."
                if matched else
                "Chunk cited, but exact condition evidence was not verified."
            ),
        })
        references.append(reference)

    # Retain the prior safe fallback only for a single-chunk document.
    if not references and len(ingestion.chunks) == 1:
        chunk = ingestion.chunks[0]
        source_text = _chunk_text(chunk)
        matched = bool(
            normalized_evidence
            and normalized_evidence in _normalize_text(source_text)
        )
        reference = chunk.to_source_reference(
            excerpt=evidence if matched else (source_text[:500] or "Not specified")
        )
        reference = reference.model_copy(update={
            "grounding_verified": matched,
            "grounding_note": (
                "Exact supporting text matched in source chunk."
                if matched else
                "Single source chunk attached, but exact condition evidence was not verified."
            ),
        })
        references.append(reference)

    return references


def extract_conditions(ingestion, llm_client=None):
    """Extract business conditions and attach their source references."""

    if not ingestion.chunks:
        return []

    client = llm_client or LLMClient()

    results = client.generate_structured_batched(
        prompt=PROMPT,
        response_model=ConditionExtractionResult,
        chunks=ingestion.chunks,
    )

    final_conditions = []

    chunk_map = {
        chunk.chunk_id: chunk
        for chunk in ingestion.chunks
    }

    valid_categories = {
        "eligibility_qualification",
        "documents_to_submit",
        "deadlines",
        "deposits_and_fees",
        "penalties_and_ld",
        "payment_and_contract",
        "site_and_delivery",
        "warranty_and_maintenance",
        "other_business_critical",
    }

    for batch in (results or []):
        for item in batch.conditions:

            references = get_condition_references(
                item, ingestion, chunk_map
            )

            category = item.category

            if category not in valid_categories:
                category = "other_business_critical"

            importance = (
                item.importance
                if item.importance in {"critical", "routine"}
                else "critical"
            )

            extracted_value = (
                item.value
                if item.value and item.value != "Not specified"
                else item.statement
            )
            extracted_unit = (
                item.unit if item.unit else "Not specified"
            )
            parameter = ParameterRecord(
                status="stated",
                original_value=extracted_value,
                original_unit=extracted_unit,
                effective_value=extracted_value,
                effective_unit=extracted_unit,
                raw_text=item.statement,
                source_references=references,
                confidence="medium",
                review_required=True,
                review_reason=(
                    "AI-extracted condition requires human verification."
                ),
            ) if item.statement else ParameterRecord()

            final_conditions.append(
                TenderCondition(
                    condition_id=f"COND-{len(final_conditions) + 1:03d}",
                    category=category,
                    importance=importance,
                    importance_reason=item.importance_reason,
                    title=item.title,
                    original_statement=item.statement,
                    effective_statement=item.statement,
                    key_value=parameter,
                    source_references=references,
                    confidence="medium",
                    review_required=True,
                    review_reason=(
                        "AI-extracted condition requires human verification."
                    ),
                )
            )

    return final_conditions
