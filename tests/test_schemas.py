"""Step 1 tests for AppConfig and TenderIQ Pydantic schemas.

Uses purely synthetic test data — zero confidential tender documents.
"""

import json
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

# Allow running pytest cleanly from project root without editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tenderiq.config import NOT_SPECIFIED, AppConfig, get_config  # noqa: E402
from tenderiq.schemas import (  # noqa: E402
    AmendmentRecord,
    ConflictingReading,
    CorrigendumLogEntry,
    FailedFileDetail,
    FileProcessInfo,
    NonPumpEquipmentItem,
    ParameterRecord,
    ProcessingSummary,
    PumpQuantity,
    PumpSpec,
    ReviewLocation,
    SourceReference,
    TenderCondition,
    TenderExtractionResult,
    TenderMetadata,
    ValidationFlag,
    not_specified_param,
)


def test_config_defaults_and_safe_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config should disable Vision LLM by default and never expose API keys anywhere."""
    monkeypatch.setenv("LLM_API_KEY", "secret-demo-key-12345")
    cfg = AppConfig(_env_file=None)
    assert cfg.enable_vision_llm is False
    assert isinstance(cfg.llm_api_key, SecretStr)
    assert cfg.get_api_key() == "secret-demo-key-12345"

    summary = cfg.safe_summary()
    assert summary["api_key_configured"] is True
    assert "secret-demo-key-12345" not in json.dumps(summary)
    assert "secret-demo-key-12345" not in repr(cfg)
    assert "secret-demo-key-12345" not in str(cfg)
    assert "secret-demo-key-12345" not in json.dumps(cfg.model_dump(mode="json"))
    assert "secret-demo-key-12345" not in cfg.model_dump_json()
    assert get_config() is not None


def test_ollama_default_base_url_and_custom_model() -> None:
    """Ollama provider defaults base URL to localhost:11434 and keeps model configurable."""
    cfg_default = AppConfig(_env_file=None, llm_provider="ollama", llm_model="llama3.1:8b")
    assert cfg_default.llm_base_url == "http://localhost:11434"
    assert cfg_default.llm_model == "llama3.1:8b"
    assert cfg_default.enable_vision_llm is False

    cfg_custom = AppConfig(
        _env_file=None,
        llm_provider="ollama",
        llm_model="qwen2.5:7b",
        llm_base_url="http://127.0.0.1:11435",
    )
    assert cfg_custom.llm_base_url == "http://127.0.0.1:11435"
    assert cfg_custom.llm_model == "qwen2.5:7b"


def test_not_specified_defaults() -> None:
    """Unset fields must default explicitly to 'Not specified', never guessed."""
    param = not_specified_param()
    assert param.status == NOT_SPECIFIED
    assert param.original_value == NOT_SPECIFIED
    assert param.normalized_value == NOT_SPECIFIED
    assert param.effective_value == NOT_SPECIFIED
    assert param.review_required is False

    pump = PumpSpec(pump_id="PUMP-01", pump_name="Synthetic Booster Pump")
    assert pump.hydraulic_parameters.rated_flow.effective_value == "Not specified"
    assert pump.fluid_properties.viscosity.original_value == "Not specified"


def test_stated_parameter_mirrors_effective_and_checks_source() -> None:
    """A stated parameter mirrors effective_value and flags missing source references."""
    ref = SourceReference(
        filename="synthetic_nit.pdf",
        page_number=4,
        clause="Clause 3.1",
        excerpt="Rated capacity: 50 L/s",
        grounding_verified=True,
        grounding_note="Matched parameter, value, unit, pump identity, and context.",
    )
    flow = ParameterRecord(
        status="stated",
        original_value=50,
        original_unit="L/s",
        normalized_value=180.0,
        normalized_unit="m3/h",
        source_references=[ref],
        confidence="high",
    )
    assert flow.effective_value == 50
    assert flow.effective_unit == "L/s"
    assert flow.review_required is False

    # Missing source reference must automatically force review_required=True.
    ungrounded = ParameterRecord(
        status="stated",
        original_value=50,
        original_unit="L/s",
        confidence="high",
    )
    assert ungrounded.review_required is True
    assert "source reference" in ungrounded.review_reason.lower()


def test_corrigendum_preserves_original_amended_normalized_and_effective() -> None:
    """Corrigenda must keep original, amended, normalized, and effective values intact."""
    orig_ref = SourceReference(filename="synthetic_nit.pdf", page_number=6, clause="Clause 5.2")
    corr_ref = SourceReference(filename="synthetic_corrigendum_01.pdf", page_number=1, clause="Item 2")

    amendment = AmendmentRecord(
        corrigendum_file="synthetic_corrigendum_01.pdf",
        issue_date="2026-11-20",
        clause_or_reference="Clause 5.2",
        original_value=100,
        original_unit="L/s",
        amended_value=125,
        amended_unit="L/s",
        normalized_value=450.0,
        normalized_unit="m3/h",
        effective_value=450.0,
        effective_unit="m3/h",
        source_references=[corr_ref],
    )
    flow = ParameterRecord(
        status="amended_by_corrigendum",
        original_value=100,
        original_unit="L/s",
        normalized_value=450.0,
        normalized_unit="m3/h",
        effective_value=450.0,
        effective_unit="m3/h",
        amendment_history=[amendment],
        source_references=[orig_ref, corr_ref],
        confidence="high",
    )
    assert flow.original_value == 100
    assert flow.amendment_history[0].amended_value == 125
    assert flow.normalized_value == 450.0
    assert flow.effective_value == 450.0
    assert flow.review_required is False


def test_conflicting_parameter_forces_review_and_low_confidence() -> None:
    """Conflicting values must never be silently overwritten and must require review."""
    ref_boq = SourceReference(
        filename="synthetic_boq.xlsx",
        excel_sheet="Schedule-A",
        row_or_cell="Row 5",
    )
    ref_spec = SourceReference(
        filename="synthetic_nit.pdf",
        page_number=9,
        clause="Clause 4.1",
    )
    qty = ParameterRecord(
        status="conflicting",
        original_value=4,
        original_unit="Nos",
        effective_value="Not specified",
        conflicting_alternatives=[
            ConflictingReading(value=4, unit="Nos", source_references=[ref_boq]),
            ConflictingReading(value=3, unit="Nos", source_references=[ref_spec]),
        ],
        source_references=[ref_boq, ref_spec],
        confidence="high",  # Validator must downgrade conflicting parameters to low.
    )
    assert qty.review_required is True
    assert qty.confidence == "low"
    assert len(qty.conflicting_alternatives) == 2


def test_condition_requires_source_and_flags_conflict() -> None:
    """Non-technical conditions enforce source traceability and conflict review."""
    cond_no_src = TenderCondition(
        condition_id="COND-01",
        category="deposits_and_fees",
        importance="critical",
        importance_reason="Missing EMD causes immediate bid rejection.",
        title="Earnest Money Deposit",
        original_statement="Bidder shall submit EMD of INR 50,000.",
        effective_statement="Bidder shall submit EMD of INR 50,000.",
    )
    assert cond_no_src.review_required is True

    corr_ref = SourceReference(filename="synthetic_corr.pdf", page_number=1, clause="Item 1")
    cond_ok = TenderCondition(
        condition_id="COND-02",
        category="deadlines",
        importance="critical",
        importance_reason="Late bids are rejected.",
        title="Bid Submission Deadline",
        original_statement="Submit by 10 Dec 2026.",
        effective_statement="Extended to 18 Dec 2026.",
        status="amended_by_corrigendum",
        amendment_history=[
            AmendmentRecord(
                corrigendum_file="synthetic_corr.pdf",
                original_value="2026-12-10",
                amended_value="2026-12-18",
                effective_value="2026-12-18",
                source_references=[corr_ref],
            )
        ],
        source_references=[SourceReference(filename="synthetic_nit.pdf", page_number=1), corr_ref],
        confidence="high",
    )
    assert cond_ok.review_required is False


def test_amended_condition_without_history_requires_review() -> None:
    """Amended TenderCondition with empty amendment_history must trigger review_required."""
    cond_missing_history = TenderCondition(
        condition_id="COND-03",
        category="deadlines",
        importance="critical",
        importance_reason="Late bids are rejected.",
        title="Bid Submission Deadline",
        original_statement="Submit by 10 Dec 2026.",
        effective_statement="Extended to 18 Dec 2026.",
        status="amended_by_corrigendum",
        amendment_history=[],
        source_references=[SourceReference(filename="synthetic_nit.pdf", page_number=1)],
        confidence="high",
    )
    assert cond_missing_history.review_required is True
    assert "amendment history" in cond_missing_history.review_reason.lower()


def test_full_extraction_result_json_roundtrip() -> None:
    """Verify full TenderExtractionResult serializes cleanly to JSON and back."""
    ref = SourceReference(filename="synthetic_boq.xlsx", excel_sheet="Main", row_or_cell="Row 3")
    result = TenderExtractionResult(
        tender_metadata=TenderMetadata(
            tender_id="SYNTH-2026-01",
            vision_llm_used=False,
            files_processed=[
                FileProcessInfo(
                    filename="synthetic_boq.xlsx",
                    detected_type="excel",
                    detected_role="boq",
                    status="partial",
                    pages_or_sheets=2,
                    hidden_sheets_found=["Archive_Hidden"],
                    extraction_methods=["excel_parser"],
                    warnings=["Hidden sheet 'Archive_Hidden' inspected."],
                ),
                FileProcessInfo(
                    filename="synthetic_scan.pdf",
                    detected_type="pdf_scanned",
                    detected_role="drawing",
                    status="partial",
                    pages_or_sheets=1,
                    pages_requiring_review=[1],
                    extraction_methods=["ocr"],
                    ocr_average_confidence=0.58,
                ),
            ],
        ),
        processing_summary=ProcessingSummary(
            total_files=3,
            successfully_processed_files=0,
            partially_processed_files=2,
            failed_files=1,
            failed_file_details=[
                FailedFileDetail(filename="broken.xlsx", error_message="File locked")
            ],
            pages_requiring_review=[
                ReviewLocation(
                    filename="synthetic_scan.pdf",
                    page_or_sheet="Page 1",
                    reason="Low OCR confidence (0.58) on drawing; Vision LLM disabled.",
                )
            ],
            hidden_sheets_inspected=[
                ReviewLocation(
                    filename="synthetic_boq.xlsx",
                    page_or_sheet="Archive_Hidden",
                    reason="Hidden Excel sheet inspected for completeness.",
                )
            ],
            ocr_uncertainty_present=True,
        ),
        pumps=[
            PumpSpec(
                pump_id="PUMP-01",
                pump_name="Synthetic Clear Water Pump",
                pump_category="centrifugal",
                source_references=[ref],
                quantity=PumpQuantity(
                    total_quantity=ParameterRecord(
                        status="stated",
                        original_value=2,
                        original_unit="Nos",
                        normalized_value=2,
                        normalized_unit="Nos",
                        source_references=[ref],
                        confidence="high",
                    ),
                    working_count=1,
                    standby_count=1,
                    source_references=[ref],
                    confidence="high",
                ),
            )
        ],
        non_pump_equipment_excluded=[
            NonPumpEquipmentItem(
                item_name="Sluice Valve DN200",
                equipment_type="valve",
                source_references=[ref],
            )
        ],
        corrigendum_log=[
            CorrigendumLogEntry(
                corrigendum_file="synthetic_corr.pdf",
                target_reference="Clause 2.1",
                target_entity_id="PUMP-01",
                change_summary="Head increased",
                original_value=30,
                original_unit="m",
                amended_value=35,
                amended_unit="m",
                normalized_value=35.0,
                normalized_unit="m",
                effective_value=35.0,
                effective_unit="m",
                source_references=[SourceReference(filename="synthetic_corr.pdf", page_number=1)],
            )
        ],
        conflicts_and_flags=[
            ValidationFlag(
                flag_id="FLAG-01",
                flag_type="npsha_margin_review",
                severity="medium",
                affected_id="PUMP-01",
                description="NPSHa margin should be verified against required safety margin.",
                source_references=[ref],
            )
        ],
    )

    dumped = result.model_dump_json(indent=2)
    reloaded = TenderExtractionResult.model_validate_json(dumped)
    assert reloaded.processing_summary.total_files == 3
    assert reloaded.processing_summary.failed_files == 1
    assert reloaded.processing_summary.ocr_uncertainty_present is True
    assert reloaded.pumps[0].pump_id == "PUMP-01"


def test_invalid_category_rejected() -> None:
    """Invalid enum/literal values must raise a Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        TenderCondition(
            condition_id="COND-BAD",
            category="invalid_category",  # type: ignore[arg-type]
            importance="critical",
            importance_reason="Test",
            title="Bad",
            original_statement="Text",
            effective_statement="Text",
        )
