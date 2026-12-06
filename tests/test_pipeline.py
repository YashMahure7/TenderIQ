from tenderiq.schemas import DocumentChunk, PackIngestionResult
from tenderiq.pipeline import process_tender_pack

from tenderiq.extraction.pump_extractor import (
    SimpleExtractionResult,
    ExtractedPump,
)
from tenderiq.extraction.condition_extractor import (
    ConditionExtractionResult,
    ExtractedCondition,
)


class FakeLLMClient:

    def generate_structured_batched(self, prompt, response_model, chunks):

        if response_model == SimpleExtractionResult:
            return [
                SimpleExtractionResult(
                    pumps=[
                        ExtractedPump(
                            pump_id="PUMP-01",
                            pump_name="Clear Water Pump",
                            service_application="Water supply",
                            quantity="1",
                            flow="100 m3/hr",
                            head="40 m",
                            motor_power="15 kW",
                            casing_material="Cast iron",
                            source_chunk_ids=["CHUNK-01"],
                        )
                    ]
                )
            ]

        if response_model == ConditionExtractionResult:
            return [
                ConditionExtractionResult(
                    conditions=[
                        ExtractedCondition(
                            title="EMD Submission",
                            category="deposits_and_fees",
                            importance="critical",
                            importance_reason="Required for bid submission.",
                            statement="Submit EMD of Rs. 50000.",
                            source_chunk_ids=["CHUNK-01"],
                        )
                    ]
                )
            ]


def test_pipeline_connects_all_modules(monkeypatch):

    ingestion = PackIngestionResult(
        chunks=[
            DocumentChunk(
                chunk_id="CHUNK-01",
                filename="synthetic_tender.pdf",
                file_type="pdf_digital",
                page_number=1,
                text="Synthetic pump and EMD requirements.",
                extraction_method="digital_text",
            )
        ]
    )

    monkeypatch.setattr(
        "tenderiq.pipeline.ingest_files",
        lambda file_paths: ingestion,
    )

    result = process_tender_pack(
        ["synthetic_tender.pdf"],
        llm_client=FakeLLMClient(),
    )

    assert len(result.pumps) == 1
    assert result.pumps[0].pump_name == "Clear Water Pump"

    assert len(result.non_technical_conditions) == 1
    assert result.non_technical_conditions[0].title == "EMD Submission"

    assert len(result.pumps[0].source_references) == 1
    assert len(result.non_technical_conditions[0].source_references) == 1