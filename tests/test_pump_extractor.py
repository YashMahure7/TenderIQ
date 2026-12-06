
from tenderiq.schemas import DocumentChunk, PackIngestionResult

from tenderiq.extraction.pump_extractor import (
    extract_pumps,
    SimpleExtractionResult,
    ExtractedPump,
)


class FakeLLMClient:

    def generate_structured_batched(
        self, prompt, response_model, chunks
    ):
        sample_pump = ExtractedPump(
            pump_id="PUMP-01",
            pump_name="Clear Water Pump",
            service_application="Water supply",
            quantity="1",
            source_chunk_ids=["CHUNK-01"],
        )

        return [
            SimpleExtractionResult(pumps=[sample_pump])
        ]


def test_extract_pump():

    chunk = DocumentChunk(
        chunk_id="CHUNK-01",
        filename="sample_tender.pdf",
        file_type="pdf_digital",
        page_number=2,
        text="Provide one clear water pump.",
        extraction_method="digital_text",
    )

    ingestion = PackIngestionResult(chunks=[chunk])

    result = extract_pumps(
        ingestion,
        llm_client=FakeLLMClient(),
    )

    assert len(result.pumps) == 1
    assert result.pumps[0].pump_name == "Clear Water Pump"


def test_empty_documents():

    result = extract_pumps(PackIngestionResult())

    assert len(result.pumps) == 0


def test_repeated_pump_mentions_across_batches_are_merged():
    """Repeated pump mentions fill missing fields instead of creating duplicates."""
    from tenderiq.extraction.pump_extractor import ExtractedPump, SimpleExtractionResult

    class MultiBatchClient:
        def generate_structured_batched(self, prompt, response_model, chunks):
            return [
                SimpleExtractionResult(pumps=[ExtractedPump(
                    pump_name="Clear Water Pump",
                    service_application="Water supply",
                    pump_category="centrifugal",
                    rated_flow="100 m3/h",
                    source_chunk_ids=["CHUNK-01"],
                )]),
                SimpleExtractionResult(pumps=[ExtractedPump(
                    pump_name="Clear Water Pump",
                    service_application="Water supply",
                    pump_category="centrifugal",
                    total_dynamic_head="50 m",
                    source_chunk_ids=["CHUNK-02"],
                )]),
            ]

    chunks = [
        DocumentChunk(chunk_id="CHUNK-01", filename="a.pdf", file_type="pdf_digital",
                      page_number=1, text="Flow 100 m3/h", extraction_method="digital_text"),
        DocumentChunk(chunk_id="CHUNK-02", filename="a.pdf", file_type="pdf_digital",
                      page_number=2, text="Head 50 m", extraction_method="digital_text"),
    ]
    result = extract_pumps(PackIngestionResult(chunks=chunks), llm_client=MultiBatchClient())
    assert len(result.pumps) == 1
    pump = result.pumps[0]
    assert pump.hydraulic_parameters.rated_flow.original_value == "100 m3/h"
    assert pump.hydraulic_parameters.total_dynamic_head.original_value == "50 m"
    assert {ref.page_number for ref in pump.source_references} == {1, 2}
