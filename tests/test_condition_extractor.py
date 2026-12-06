
from tenderiq.schemas import DocumentChunk, PackIngestionResult

from tenderiq.extraction.condition_extractor import (
    extract_conditions,
    ConditionExtractionResult,
    ExtractedCondition,
)


class FakeLLMClient:

    def generate_structured_batched(
        self, prompt, response_model, chunks
    ):
        sample_condition = ExtractedCondition(
            title="EMD Submission",
            category="deposits_and_fees",
            importance="critical",
            importance_reason="Required for bid submission.",
            statement="Bidder must submit EMD of Rs. 50000.",
            source_chunk_ids=["CHUNK-01"],
        )

        return [
            ConditionExtractionResult(
                conditions=[sample_condition]
            )
        ]


def test_extract_condition():

    chunk = DocumentChunk(
        chunk_id="CHUNK-01",
        filename="sample_tender.pdf",
        file_type="pdf_digital",
        page_number=3,
        text="Bidder must submit EMD of Rs. 50000.",
        extraction_method="digital_text",
    )

    ingestion = PackIngestionResult(chunks=[chunk])

    result = extract_conditions(
        ingestion,
        llm_client=FakeLLMClient(),
    )

    assert len(result) == 1
    assert result[0].title == "EMD Submission"
    assert result[0].importance == "critical"


def test_empty_conditions():

    result = extract_conditions(PackIngestionResult())

    assert result == []


def test_condition_references_keep_matching_excerpt_per_chunk():
    from tenderiq.extraction.condition_extractor import get_condition_references

    chunks = [
        DocumentChunk(chunk_id="CHUNK-01", filename="a.pdf", file_type="pdf_digital",
                      page_number=1, text="EMD is Rs. 50000", extraction_method="digital_text"),
        DocumentChunk(chunk_id="CHUNK-02", filename="a.pdf", file_type="pdf_digital",
                      page_number=2, text="Bid deadline is 15 December", extraction_method="digital_text"),
    ]
    ingestion = PackIngestionResult(chunks=chunks)
    item = ExtractedCondition(
        title="Deadline", category="deadlines", importance="critical",
        importance_reason="Submission deadline", statement="Submit by 15 December",
        source_chunk_ids=["CHUNK-02"],
    )
    refs = get_condition_references(item, ingestion, {c.chunk_id: c for c in chunks})
    assert len(refs) == 1
    assert refs[0].page_number == 2
    assert "Bid deadline" in refs[0].excerpt
