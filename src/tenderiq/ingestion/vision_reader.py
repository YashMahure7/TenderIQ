"""Optional Vision LLM reader for drawings and noisy scanned pages.

Disabled by default (AppConfig.enable_vision_llm = False).
The entire TenderIQ pipeline works without this module enabled.
"""

import base64
from typing import Optional

from pydantic import BaseModel, Field

from tenderiq.config import AppConfig, get_config

_VISION_PROMPT = (
    "You are reading an engineering drawing, scan, or table from a pump tender. "
    "Transcribe ONLY text, equipment tags, flow/head numbers, units, elevation levels, "
    "pipe sizes, and notes that are clearly visible in the image. "
    "If any label or value is blurry or cut off, write 'ILLEGIBLE'. "
    "Never guess or invent missing numbers."
)


class VisionResult(BaseModel):
    """Result returned by the optional Vision LLM reader."""

    used: bool = Field(default=False)
    text: str = Field(default="")
    reason: str = Field(default="")


def analyze_image_with_vision(
    image_bytes: bytes,
    mime_type: str,
    filename: str,
    page_or_label: str,
    config: Optional[AppConfig] = None,
) -> VisionResult:
    """Optionally inspect an image with a multimodal Vision LLM.

    Returns immediately with used=False whenever enable_vision_llm is False
    or when the configured provider/credentials do not support Vision.
    """
    cfg = config or get_config()
    if not cfg.enable_vision_llm:
        return VisionResult(used=False, reason="Vision LLM disabled in configuration.")

    if cfg.llm_provider == "none":
        return VisionResult(used=False, reason="LLM provider is set to 'none'.")

    api_key = cfg.get_api_key()
    model_name = cfg.vision_model
    if not model_name or not model_name.strip():
        return VisionResult(
            used=False,
            reason="No dedicated vision_model configured (text-only models are not assumed to support images).",
        )

    try:
        if cfg.llm_provider == "gemini":
            if not api_key:
                return VisionResult(used=False, reason="Gemini API key not configured.")
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = f"{_VISION_PROMPT}\nSource: {filename} ({page_or_label})."
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                ],
            )
            text = (response.text or "").strip()
            return VisionResult(used=bool(text), text=text, reason="Vision extraction succeeded.")

        if cfg.llm_provider in ("openai_compatible", "ollama"):
            from openai import OpenAI

            client = OpenAI(
                api_key=api_key or "ollama",
                base_url=cfg.llm_base_url,
                timeout=cfg.request_timeout_sec,
            )
            b64 = base64.b64encode(image_bytes).decode("ascii")
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"{_VISION_PROMPT}\nSource: {filename} ({page_or_label})."},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                        ],
                    }
                ],
            )
            text = (response.choices[0].message.content or "").strip()
            return VisionResult(used=bool(text), text=text, reason="Vision extraction succeeded.")

        return VisionResult(
            used=False,
            reason=f"Vision LLM not enabled for provider '{cfg.llm_provider}'; using local OCR only.",
        )
    except Exception as exc:
        # Never break ingestion if an optional cloud vision call fails.
        return VisionResult(
            used=False,
            reason=f"Vision LLM fallback to local OCR due to error: {exc}",
        )
