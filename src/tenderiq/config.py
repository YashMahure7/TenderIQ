"""Application configuration for TenderIQ.

Loads environment variables safely (from .env if present) and stores
default thresholds for ingestion, OCR, validation, and optional Vision LLM.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Standard sentinel value used everywhere when a tender does not state a field.
NOT_SPECIFIED: str = "Not specified"

# Supported LLM provider identifiers.
LLMProviderType = Literal["gemini", "groq", "openai_compatible", "ollama", "none"]


class AppConfig(BaseSettings):
    """Central settings object loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM Configuration ---
    llm_provider: LLMProviderType = Field(
        default="ollama",
        description="Which LLM backend to use (ollama, gemini, groq, openai_compatible, or none).",
    )
    llm_api_key: Optional[SecretStr] = Field(
        default=None,
        exclude=True,
        repr=False,
        description="API key for the chosen cloud provider. Loaded from .env; never committed.",
    )
    llm_model: str = Field(
        default="qwen2.5:7b",
        description="Text model name used for structured requirement extraction.",
    )
    llm_base_url: Optional[str] = Field(
        default=None,
        description="Base URL for Ollama (defaults to http://localhost:11434) or OpenAI-compatible servers.",
    )
    max_batch_chars: int = Field(
        default=12000,
        ge=2000,
        le=120000,
        description="Maximum character budget per chunk batch sent to the LLM.",
    )

    # --- Optional Vision LLM Configuration ---
    # Disabled by default so TenderIQ is guaranteed to function using local OCR alone.
    # Kept strictly separate from the default text model (e.g., qwen2.5:7b is text-only).
    enable_vision_llm: bool = Field(
        default=False,
        description="If True, uses an explicit Vision-capable model for drawings and noisy scans.",
    )
    vision_model: Optional[str] = Field(
        default=None,
        description="Optional Vision-capable model name when enable_vision_llm is True.",
    )

    # --- Ingestion & OCR Thresholds ---
    ocr_dpi: int = Field(
        default=300,
        ge=150,
        le=600,
        description="Resolution (dots per inch) when rendering scanned PDF pages to images.",
    )
    min_digital_chars_per_page: int = Field(
        default=40,
        ge=0,
        description="Pages with fewer extracted characters than this trigger OCR fallback.",
    )
    ocr_confidence_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="OCR confidence below this threshold marks the page/field for user review.",
    )

    # --- Engineering Review Guidelines (NOT rigid pass/fail rules) ---
    npsha_min_margin_m: float = Field(
        default=0.5,
        ge=0.0,
        description="Minimum typical NPSHa - NPSHr margin (meters) used to raise a review flag.",
    )
    npsha_min_margin_ratio: float = Field(
        default=0.10,
        ge=0.0,
        description="Minimum fractional margin above NPSHr (e.g., 0.10 = 10%) for review flag.",
    )

    # --- Reliability Settings ---
    max_llm_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="How many times to retry if the LLM returns invalid JSON.",
    )
    request_timeout_sec: int = Field(
        default=60,
        ge=5,
        le=300,
        description="Timeout in seconds for external LLM API calls.",
    )

    # --- Paths ---
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2],
        description="Root directory of the TenderIQ project.",
    )

    @model_validator(mode="after")
    def _apply_provider_defaults(self) -> "AppConfig":
        """Apply provider-specific defaults without downloading any models."""
        if self.llm_provider == "ollama" and (
            self.llm_base_url is None or not self.llm_base_url.strip()
        ):
            self.llm_base_url = "http://localhost:11434"
        return self

    def get_api_key(self) -> Optional[str]:
        """Return the plain API key string only when needed by an API client."""
        if self.llm_api_key is None:
            return None
        value = self.llm_api_key.get_secret_value().strip()
        return value or None

    def safe_summary(self) -> dict[str, object]:
        """Return non-sensitive settings for UI display or logging (masks API key)."""
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "api_key_configured": self.get_api_key() is not None,
            "enable_vision_llm": self.enable_vision_llm,
            "vision_model": self.vision_model if self.enable_vision_llm else "Disabled",
            "ocr_dpi": self.ocr_dpi,
            "min_digital_chars_per_page": self.min_digital_chars_per_page,
            "ocr_confidence_threshold": self.ocr_confidence_threshold,
        }


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return a cached AppConfig instance so settings are loaded once."""
    return AppConfig()
