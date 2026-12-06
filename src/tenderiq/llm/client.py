"""Provider-agnostic structured LLM client for TenderIQ.

Supports:
- Ollama (local HTTP API, default provider with configurable model e.g. qwen2.5:7b)
- Google Gemini
- Groq
- OpenAI-compatible APIs

Enforces strict grounding rules, manages DocumentChunk batching for context
limits, validates every response against Pydantic v2 schemas, retries with
validation error feedback, and never logs or exposes SecretStr API keys.
Vision LLM remains separate and optional in ingestion/vision_reader.py.
"""

import json
import re
import time
from typing import Any, Callable, Optional, Sequence, Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from tenderiq.config import AppConfig, get_config
from tenderiq.schemas import DocumentChunk

T = TypeVar("T", bound=BaseModel)

# Strict instruction injected into every extraction call to prevent hallucinations.
GROUNDING_SYSTEM_PROMPT = (
    "You are a precise engineering tender requirement extraction assistant.\n"
    "MANDATORY RULES:\n"
    "1. Extract ONLY facts explicitly supported by the provided document chunks.\n"
    "2. NEVER invent, guess, or fill in typical values for missing fields.\n"
    "3. When information is absent, return exact string \"Not specified\".\n"
    "4. NEVER fabricate source references. Cite ONLY exact filename, page_number, "
    "excel_sheet, and row_or_cell values present in the [SOURCE ...] headers.\n"
    "5. Preserve original document wording, numbers, and units where useful.\n"
    "6. If text or OCR looks ambiguous or uncertain, mark confidence as \"low\" or "
    "\"medium\" and set review_required=true instead of guessing.\n"
    "7. Output ONLY valid JSON matching the requested schema (no prose outside JSON)."
)


# ---------------------------------------------------------------------------
# Custom Exception Hierarchy (Never includes API keys)
# ---------------------------------------------------------------------------


class LLMError(Exception):
    """Base exception for all LLM client failures."""


class LLMUnavailableError(LLMError):
    """Raised when the provider, server, model, or credentials are unavailable."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds the configured timeout."""


class LLMRateLimitError(LLMError):
    """Raised when the provider rejects requests due to rate limits or quota."""


class LLMContextLengthError(LLMError):
    """Raised when the input exceeds the model's maximum context window."""


class LLMValidationError(LLMError):
    """Raised when LLM output is empty, invalid JSON, or fails Pydantic validation."""


# ---------------------------------------------------------------------------
# DocumentChunk Formatting & Batching Helpers
# ---------------------------------------------------------------------------


def format_chunk_for_prompt(chunk: DocumentChunk) -> str:
    """Format a DocumentChunk with clear source headers so citations stay exact."""
    header = (
        f"[SOURCE | chunk_id={chunk.chunk_id} | filename={chunk.filename} | "
        f"file_type={chunk.file_type} | page_number={chunk.page_number} | "
        f"excel_sheet={chunk.excel_sheet} | row_or_cell={chunk.row_or_cell} | "
        f"extraction_method={chunk.extraction_method} | confidence={chunk.confidence} | "
        f"review_required={chunk.review_required}]"
    )
    body = (chunk.text or "").strip() or "(No text extracted)"
    return f"{header}\n{body}"


def _split_oversized_chunk(chunk: DocumentChunk, max_chars: int) -> list[DocumentChunk]:
    """Split a single huge DocumentChunk along line boundaries while keeping source metadata."""
    formatted_header_len = len(format_chunk_for_prompt(chunk.model_copy(update={"text": ""}))) + 8
    text_budget = max(500, max_chars - formatted_header_len)

    lines = (chunk.text or "").splitlines()
    if not lines:
        return [chunk]

    parts: list[DocumentChunk] = []
    buf: list[str] = []
    buf_len = 0

    for line in lines:
        # Handle an individual ultra-long line safely
        if len(line) > text_budget:
            if buf:
                parts.append(
                    chunk.model_copy(
                        update={
                            "chunk_id": f"{chunk.chunk_id}#part{len(parts) + 1}",
                            "text": "\n".join(buf),
                        }
                    )
                )
                buf, buf_len = [], 0
            for start in range(0, len(line), text_budget):
                parts.append(
                    chunk.model_copy(
                        update={
                            "chunk_id": f"{chunk.chunk_id}#part{len(parts) + 1}",
                            "text": line[start : start + text_budget],
                        }
                    )
                )
            continue

        if buf and buf_len + len(line) + 1 > text_budget:
            parts.append(
                chunk.model_copy(
                    update={
                        "chunk_id": f"{chunk.chunk_id}#part{len(parts) + 1}",
                        "text": "\n".join(buf),
                    }
                )
            )
            buf = [line]
            buf_len = len(line)
        else:
            buf.append(line)
            buf_len += len(line) + 1

    if buf:
        parts.append(
            chunk.model_copy(
                update={
                    "chunk_id": f"{chunk.chunk_id}#part{len(parts) + 1}",
                    "text": "\n".join(buf),
                }
            )
        )
    return parts


def batch_chunks(
    chunks: Sequence[DocumentChunk],
    max_chars: int = 12000,
) -> list[list[DocumentChunk]]:
    """Group DocumentChunks into character-bounded batches to respect context limits."""
    if not chunks:
        return []

    expanded: list[DocumentChunk] = []
    for ch in chunks:
        if len(format_chunk_for_prompt(ch)) > max_chars:
            expanded.extend(_split_oversized_chunk(ch, max_chars=max_chars))
        else:
            expanded.append(ch)

    batches: list[list[DocumentChunk]] = []
    current_batch: list[DocumentChunk] = []
    current_len = 0

    for ch in expanded:
        ch_len = len(format_chunk_for_prompt(ch)) + 2
        if current_batch and (current_len + ch_len > max_chars):
            batches.append(current_batch)
            current_batch = [ch]
            current_len = ch_len
        else:
            current_batch.append(ch)
            current_len += ch_len

    if current_batch:
        batches.append(current_batch)
    return batches


# ---------------------------------------------------------------------------
# JSON Extraction & Secret Redaction Helpers
# ---------------------------------------------------------------------------


def _redact_secret(message: str, secret: Optional[str]) -> str:
    """Ensure an API key never leaks even inside third-party exception messages."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _extract_json_text(raw_text: str) -> str:
    """Strip markdown code fences or surrounding text to isolate a JSON object/array."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Model returned an empty response.")

    # Remove ```json ... ``` wrappers if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # If the response already parses cleanly, return it directly
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...} or [...]
    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        candidate = cleaned[obj_start : obj_end + 1]
        json.loads(candidate)  # raises JSONDecodeError if invalid
        return candidate

    arr_start = cleaned.find("[")
    arr_end = cleaned.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        candidate = cleaned[arr_start : arr_end + 1]
        json.loads(candidate)
        return candidate

    raise ValueError("Response did not contain valid JSON.")


def _classify_provider_error(exc: Exception, provider: str, secret: Optional[str]) -> LLMError:
    """Convert raw HTTP/SDK exceptions into clean TenderIQ LLMError subclasses."""
    if isinstance(exc, LLMError):
        return exc

    msg = _redact_secret(str(exc), secret)
    low = msg.lower()

    if isinstance(exc, (TimeoutError, requests.Timeout)) or "timed out" in low or "timeout" in low:
        return LLMTimeoutError(f"[{provider}] Request timed out: {msg}")

    if "429" in low or "rate limit" in low or "quota" in low or "too many requests" in low:
        return LLMRateLimitError(f"[{provider}] Rate limit or quota exceeded: {msg}")

    if (
        "context length" in low
        or "maximum context" in low
        or "too many tokens" in low
        or "token limit" in low
        or "prompt is too long" in low
    ):
        return LLMContextLengthError(f"[{provider}] Input exceeded model context limit: {msg}")

    # Temporary provider/server failures can be retried by the provider caller.
    if any(code in low for code in ("500", "502", "503", "504")):
        return LLMUnavailableError(f"[{provider}] Temporary provider server error: {msg}")

    if (
        isinstance(exc, requests.ConnectionError)
        or "connection refused" in low
        or "failed to establish a new connection" in low
        or "not found" in low
        or "404" in low
        or "model" in low and "pull" in low
    ):
        return LLMUnavailableError(f"[{provider}] Service or model unavailable: {msg}")

    return LLMError(f"[{provider}] Unexpected provider error: {msg}")


# ---------------------------------------------------------------------------
# Provider-Agnostic Structured LLM Client
# ---------------------------------------------------------------------------


class LLMClient:
    """Unified text-extraction LLM client with Pydantic validation and retry loop."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or get_config()

    def _build_messages(
        self,
        prompt: str,
        response_model: Type[T],
        chunks: Optional[Sequence[DocumentChunk]] = None,
        system_prompt: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Assemble grounded system + user messages including schema & source chunks."""
        sys_parts = [GROUNDING_SYSTEM_PROMPT]
        if system_prompt:
            sys_parts.append(system_prompt.strip())
        full_system = "\n\n".join(sys_parts)

        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        user_parts = [f"TASK:\n{prompt.strip()}"]

        if chunks:
            formatted_chunks = "\n\n---\n\n".join(format_chunk_for_prompt(c) for c in chunks)
            user_parts.append(f"DOCUMENT CHUNKS:\n{formatted_chunks}")

        user_parts.append(f"REQUIRED JSON SCHEMA:\n{schema_json}")
        return [
            {"role": "system", "content": full_system},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

    def _call_ollama(self, messages: list[dict[str, str]]) -> str:
        """Call a local Ollama server via /api/chat without auto-downloading models."""
        base_url = (self.config.llm_base_url or "http://localhost:11434").rstrip("/")
        url = f"{base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
        try:
            resp = requests.post(url, json=payload, timeout=self.config.request_timeout_sec)
        except requests.Timeout as exc:
            raise LLMTimeoutError(
                f"[ollama] Timed out after {self.config.request_timeout_sec}s contacting {base_url}."
            ) from exc
        except requests.RequestException as exc:
            raise LLMUnavailableError(
                f"[ollama] Server unreachable at {base_url}. Ensure Ollama is running. Details: {exc}"
            ) from exc

        if resp.status_code == 404:
            raise LLMUnavailableError(
                f"[ollama] Model '{self.config.llm_model}' or endpoint not found at {base_url} "
                "(auto-download is disabled)."
            )
        if resp.status_code == 429:
            raise LLMRateLimitError(f"[ollama] Rate limited (HTTP 429): {resp.text[:200]}")
        if resp.status_code >= 400:
            err_text = resp.text[:300]
            if "context" in err_text.lower() or "token" in err_text.lower():
                raise LLMContextLengthError(f"[ollama] Context limit error: {err_text}")
            raise LLMUnavailableError(f"[ollama] HTTP {resp.status_code}: {err_text}")

        data = resp.json()
        return str(data.get("message", {}).get("content", "") or "")

    def _call_gemini(self, messages: list[dict[str, str]], response_model: Type[T]) -> str:
        """Call Gemini, retrying temporary 5xx server errors with backoff."""
        api_key = self.config.get_api_key()
        if not api_key:
            raise LLMUnavailableError("[gemini] LLM_API_KEY is not configured.")

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            system_text = messages[0]["content"]
            conversation = "\\n\\n".join(
                f"{m['role'].upper()}:\\n{m['content']}" for m in messages[1:]
            )
            config = types.GenerateContentConfig(
                system_instruction=system_text,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=response_model,
            )

            # Four total attempts: initial request + three retries.
            # Delays are 2, 4, and 8 seconds for temporary 5xx errors only.
            for attempt in range(4):
                try:
                    response = client.models.generate_content(
                        model=self.config.llm_model,
                        contents=conversation,
                        config=config,
                    )
                    return str(response.text or "")
                except Exception as exc:
                    classified = _classify_provider_error(exc, "gemini", api_key)
                    message = str(exc).lower()
                    is_temporary_server_error = any(
                        code in message for code in ("500", "502", "503", "504")
                    )
                    if not is_temporary_server_error or attempt == 3:
                        raise classified from exc

                    delay = 2 ** (attempt + 1)
                    time.sleep(delay)

        except LLMError:
            raise
        except Exception as exc:
            raise _classify_provider_error(exc, "gemini", api_key) from exc

        raise LLMUnavailableError("[gemini] Request failed after temporary-error retries.")

    def _call_groq(self, messages: list[dict[str, str]]) -> str:
        """Call Groq API using the official groq Python client."""
        api_key = self.config.get_api_key()
        if not api_key:
            raise LLMUnavailableError("[groq] LLM_API_KEY is not configured.")
        try:
            from groq import Groq

            client = Groq(api_key=api_key, timeout=self.config.request_timeout_sec)
            resp = client.chat.completions.create(
                model=self.config.llm_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return str(resp.choices[0].message.content or "")
        except Exception as exc:
            raise _classify_provider_error(exc, "groq", api_key) from exc

    def _call_openai_compatible(self, messages: list[dict[str, str]]) -> str:
        """Call any OpenAI-compatible API endpoint."""
        api_key = self.config.get_api_key()
        if not api_key and not self.config.llm_base_url:
            raise LLMUnavailableError(
                "[openai_compatible] Configure LLM_API_KEY or a local LLM_BASE_URL."
            )
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=api_key or "not-required",
                base_url=self.config.llm_base_url,
                timeout=self.config.request_timeout_sec,
            )
            resp = client.chat.completions.create(
                model=self.config.llm_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return str(resp.choices[0].message.content or "")
        except Exception as exc:
            raise _classify_provider_error(exc, "openai_compatible", api_key) from exc

    def _dispatch_provider(self, messages: list[dict[str, str]], response_model: Type[T]) -> str:
        """Route request to the configured LLM provider."""
        provider = self.config.llm_provider
        if provider == "none":
            raise LLMUnavailableError("LLM provider is set to 'none'.")
        if provider == "ollama":
            return self._call_ollama(messages)
        if provider == "gemini":
            return self._call_gemini(messages, response_model)
        if provider == "groq":
            return self._call_groq(messages)
        if provider == "openai_compatible":
            return self._call_openai_compatible(messages)
        raise LLMUnavailableError(f"Unsupported LLM provider: {provider}")

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        chunks: Optional[Sequence[DocumentChunk]] = None,
        system_prompt: Optional[str] = None,
    ) -> T:
        """Send a grounded prompt and validate output against `response_model`.

        Retries up to `config.max_llm_retries` times on empty output, invalid JSON,
        or Pydantic validation failures, feeding exact errors back to the model.
        """
        if chunks:
            total_chars = sum(len(format_chunk_for_prompt(c)) for c in chunks)
            if total_chars > self.config.max_batch_chars * 2:
                raise LLMContextLengthError(
                    f"Input chunk batch ({total_chars} chars) exceeds safe budget "
                    f"({self.config.max_batch_chars * 2} chars). Use generate_structured_batched()."
                )

        messages = self._build_messages(
            prompt=prompt,
            response_model=response_model,
            chunks=chunks,
            system_prompt=system_prompt,
        )

        last_error: Optional[Exception] = None
        attempts = 1 + self.config.max_llm_retries

        for attempt in range(1, attempts + 1):
            raw_text = self._dispatch_provider(messages, response_model)
            try:
                json_str = _extract_json_text(raw_text)
                return response_model.model_validate_json(json_str)
            except (ValueError, json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                if attempt >= attempts:
                    break
                # Provide the exact validation error to the model for self-correction.
                messages.append({"role": "assistant", "content": raw_text or "(empty response)"})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON output failed schema validation:\n{exc}\n\n"
                            "Fix ONLY the formatting/schema errors and return valid JSON. "
                            "Do NOT invent values; use \"Not specified\" for missing fields and "
                            "preserve exact source references."
                        ),
                    }
                )

        raise LLMValidationError(
            f"Failed to obtain valid {response_model.__name__} after {attempts} attempt(s). "
            f"Last error: {last_error}"
        )

    def generate_structured_batched(
        self,
        prompt: str,
        response_model: Type[T],
        chunks: Sequence[DocumentChunk],
        system_prompt: Optional[str] = None,
        on_batch_error: Optional[Callable[[int, Exception], None]] = None,
    ) -> list[T]:
        """Split large DocumentChunk sets into context-safe batches and extract each."""
        batches = batch_chunks(chunks, max_chars=self.config.max_batch_chars)
        results: list[T] = []
        for idx, batch in enumerate(batches, start=1):
            try:
                batch_prompt = (
                    f"{prompt.strip()}\n\n"
                    f"[Processing batch {idx} of {len(batches)}]"
                )
                results.append(
                    self.generate_structured(
                        prompt=batch_prompt,
                        response_model=response_model,
                        chunks=batch,
                        system_prompt=system_prompt,
                    )
                )
            except Exception as exc:
                if on_batch_error is not None:
                    on_batch_error(idx, exc)
                else:
                    raise
        return results
