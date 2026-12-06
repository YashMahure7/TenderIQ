"""Step 3 unit tests for provider-agnostic LLMClient (fully mocked, no API credits)."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tenderiq.config import AppConfig  # noqa: E402
from tenderiq.ingestion.vision_reader import analyze_image_with_vision  # noqa: E402
from tenderiq.llm.client import (  # noqa: E402
    LLMClient,
    LLMContextLengthError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
    LLMValidationError,
    batch_chunks,
    format_chunk_for_prompt,
)
from tenderiq.schemas import (  # noqa: E402
    DocumentChunk,
    ParameterRecord,
    PumpSpec,
    SourceReference,
)


def _ollama_cfg(retries: int = 2, max_batch_chars: int = 12000) -> AppConfig:
    return AppConfig(
        _env_file=None,
        llm_provider="ollama",
        llm_model="qwen2.5:7b",
        max_llm_retries=retries,
        max_batch_chars=max_batch_chars,
    )


def _sample_chunk(chunk_id: str = "nit.pdf::p004", text: str = "Rated Flow: 50 L/s") -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        filename="synthetic_nit.pdf",
        file_type="pdf_digital",
        page_number=4,
        text=text,
        extraction_method="digital_text",
        confidence="high",
    )


def _valid_pump_json() -> str:
    pump = PumpSpec(
        pump_id="PUMP-01",
        pump_name="Synthetic Intake Pump",
        pump_category="centrifugal",
        source_references=[
            SourceReference(
                filename="synthetic_nit.pdf",
                page_number=4,
                clause="Clause 3.1",
                excerpt="Rated Flow: 50 L/s",
            )
        ],
    )
    pump.hydraulic_parameters.rated_flow = ParameterRecord(
        status="stated",
        original_value=50,
        original_unit="L/s",
        source_references=[
            SourceReference(
                filename="synthetic_nit.pdf",
                page_number=4,
                clause="Clause 3.1",
                excerpt="Rated Flow: 50 L/s",
            )
        ],
        confidence="high",
    )
    return pump.model_dump_json()


def test_default_provider_is_ollama_and_vision_is_separate() -> None:
    """Default config uses Ollama + qwen2.5:7b and keeps Vision separate & disabled."""
    cfg = AppConfig(_env_file=None)
    assert cfg.llm_provider == "ollama"
    assert cfg.llm_model == "qwen2.5:7b"
    assert cfg.llm_base_url == "http://localhost:11434"
    assert cfg.enable_vision_llm is False
    assert cfg.vision_model is None

    # Even if enable_vision_llm=True without an explicit vision_model, qwen2.5:7b is NOT assumed to support images.
    cfg_no_vis_model = AppConfig(_env_file=None, enable_vision_llm=True, vision_model=None)
    vis = analyze_image_with_vision(b"fake", "image/png", "img.png", "Page 1", config=cfg_no_vis_model)
    assert vis.used is False
    assert "vision_model" in vis.reason


def test_valid_json_response_preserves_source_references() -> None:
    """Valid (even markdown-fenced) JSON parses into Pydantic and keeps source_references."""
    client = LLMClient(config=_ollama_cfg())
    fenced_payload = f"```json\n{_valid_pump_json()}\n```"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"message": {"content": fenced_payload}}

    chunk = _sample_chunk()
    with patch("tenderiq.llm.client.requests.post", return_value=mock_resp) as mock_post:
        result = client.generate_structured(
            prompt="Extract pump specification.",
            response_model=PumpSpec,
            chunks=[chunk],
        )

    assert result.pump_id == "PUMP-01"
    assert result.hydraulic_parameters.rated_flow.original_value == 50
    assert result.hydraulic_parameters.rated_flow.source_references[0].filename == "synthetic_nit.pdf"
    assert result.hydraulic_parameters.rated_flow.source_references[0].page_number == 4

    # Verify prompt sent to Ollama preserved source metadata & grounding rules
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == "qwen2.5:7b"
    user_msg = sent_payload["messages"][1]["content"]
    assert "filename=synthetic_nit.pdf" in user_msg
    assert "page_number=4" in user_msg
    assert "Not specified" in sent_payload["messages"][0]["content"]


def test_malformed_json_triggers_retry_and_recovers() -> None:
    """Malformed JSON triggers retry with error feedback and succeeds when fixed."""
    client = LLMClient(config=_ollama_cfg(retries=2))

    bad_resp = MagicMock(status_code=200)
    bad_resp.json.return_value = {"message": {"content": "{not valid json"}}

    good_resp = MagicMock(status_code=200)
    good_resp.json.return_value = {"message": {"content": _valid_pump_json()}}

    with patch("tenderiq.llm.client.requests.post", side_effect=[bad_resp, good_resp]) as mock_post:
        result = client.generate_structured(
            prompt="Extract pump.",
            response_model=PumpSpec,
            chunks=[_sample_chunk()],
        )

    assert result.pump_id == "PUMP-01"
    assert mock_post.call_count == 2
    retry_messages = mock_post.call_args_list[1].kwargs["json"]["messages"]
    assert "failed schema validation" in retry_messages[-1]["content"].lower()


def test_pydantic_validation_failure_retries_and_raises_clear_error() -> None:
    """Repeated Pydantic ValidationErrors exhaust retries and raise LLMValidationError."""
    client = LLMClient(config=_ollama_cfg(retries=1))

    # Missing required fields (pump_id, pump_name) -> triggers Pydantic ValidationError
    invalid_schema_resp = MagicMock(status_code=200)
    invalid_schema_resp.json.return_value = {"message": {"content": json.dumps({"wrong_field": 123})}}

    with patch(
        "tenderiq.llm.client.requests.post",
        side_effect=[invalid_schema_resp, invalid_schema_resp],
    ) as mock_post:
        with pytest.raises(LLMValidationError, match="PumpSpec"):
            client.generate_structured(
                prompt="Extract pump.",
                response_model=PumpSpec,
                chunks=[_sample_chunk()],
            )

    assert mock_post.call_count == 2


def test_unavailable_ollama_server_and_missing_model() -> None:
    """ConnectionError and 404 missing-model raise LLMUnavailableError without downloading."""
    client = LLMClient(config=_ollama_cfg())

    with patch(
        "tenderiq.llm.client.requests.post",
        side_effect=requests.ConnectionError("Connection refused"),
    ):
        with pytest.raises(LLMUnavailableError, match="unreachable"):
            client.generate_structured("Extract", PumpSpec, chunks=[_sample_chunk()])

    not_found_resp = MagicMock(status_code=404, text="model 'qwen2.5:7b' not found")
    with patch("tenderiq.llm.client.requests.post", return_value=not_found_resp):
        with pytest.raises(LLMUnavailableError, match="auto-download is disabled"):
            client.generate_structured("Extract", PumpSpec, chunks=[_sample_chunk()])


def test_empty_response_timeout_rate_limit_and_context_error() -> None:
    """Handles empty responses, timeouts, HTTP 429 rate limits, and context limits."""
    client = LLMClient(config=_ollama_cfg(retries=1))

    # Empty response -> retried -> raises LLMValidationError
    empty_resp = MagicMock(status_code=200)
    empty_resp.json.return_value = {"message": {"content": "   "}}
    with patch("tenderiq.llm.client.requests.post", side_effect=[empty_resp, empty_resp]):
        with pytest.raises(LLMValidationError, match="empty response"):
            client.generate_structured("Extract", PumpSpec, chunks=[_sample_chunk()])

    # Timeout -> raises LLMTimeoutError
    with patch("tenderiq.llm.client.requests.post", side_effect=requests.Timeout("read timed out")):
        with pytest.raises(LLMTimeoutError, match="Timed out"):
            client.generate_structured("Extract", PumpSpec, chunks=[_sample_chunk()])

    # Rate limit -> raises LLMRateLimitError
    rate_resp = MagicMock(status_code=429, text="Too Many Requests")
    with patch("tenderiq.llm.client.requests.post", return_value=rate_resp):
        with pytest.raises(LLMRateLimitError, match="429"):
            client.generate_structured("Extract", PumpSpec, chunks=[_sample_chunk()])

    # Oversized single call -> raises LLMContextLengthError (use batched method instead)
    huge_chunk = _sample_chunk(text="A" * 30000)
    with pytest.raises(LLMContextLengthError, match="generate_structured_batched"):
        client.generate_structured("Extract", PumpSpec, chunks=[huge_chunk])


def test_api_key_security_redacts_secrets_from_errors_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cloud API keys via SecretStr are never leaked in errors, repr, or logs."""
    secret = "super-secret-cloud-key-999"
    cfg = AppConfig(
        _env_file=None,
        llm_provider="groq",
        llm_model="llama-3.3-70b-versatile",
        llm_api_key=secret,
    )
    client = LLMClient(config=cfg)

    with patch("groq.Groq", side_effect=RuntimeError(f"Auth failed using key {secret}")):
        with pytest.raises(Exception) as exc_info:
            client.generate_structured("Extract", PumpSpec, chunks=[_sample_chunk()])

    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert secret not in repr(cfg)
    assert secret not in caplog.text


def test_chunk_batching_and_batched_extraction_preserves_sources() -> None:
    """Large chunk lists split into batches with source headers intact on every part."""
    c1 = _sample_chunk("doc.pdf::p001", text="Line 1\n" * 220)
    c2 = DocumentChunk(
        chunk_id="boq.xlsx::Main",
        filename="boq.xlsx",
        file_type="excel",
        excel_sheet="Main",
        row_or_cell="Rows 1-10, Cols A-D",
        text="Row 2 | A2: Dosing Pump | B2: 2 Nos\n" * 60,
        extraction_method="excel_parser",
        confidence="high",
    )

    batches = batch_chunks([c1, c2], max_chars=2000)
    assert len(batches) >= 2
    for b in batches:
        for ch in b:
            formatted = format_chunk_for_prompt(ch)
            assert "filename=" in formatted
            assert ch.filename in formatted

    cfg = _ollama_cfg(max_batch_chars=2000)
    client = LLMClient(config=cfg)
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"message": {"content": _valid_pump_json()}}

    with patch("tenderiq.llm.client.requests.post", return_value=ok_resp) as mock_post:
        results = client.generate_structured_batched(
            prompt="Extract pumps",
            response_model=PumpSpec,
            chunks=[c1, c2],
        )

    assert len(results) == len(batches)
    assert mock_post.call_count == len(batches)
