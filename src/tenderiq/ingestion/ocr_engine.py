"""Local OCR engine powered by RapidOCR + ONNX Runtime and OpenCV."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Optional
import re

import cv2
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from rapidocr import RapidOCR

from tenderiq.config import NOT_SPECIFIED, AppConfig, get_config
from tenderiq.schemas import ConfidenceLevel


class OCRResult(BaseModel):
    text: str = Field(default="")
    line_count: int = Field(default=0, ge=0)
    average_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = Field(default="low")
    review_required: bool = Field(default=True)
    review_reason: str = Field(default=NOT_SPECIFIED)
    preprocessing_notes: list[str] = Field(default_factory=list)


@lru_cache(maxsize=1)
def _get_rapidocr_engine() -> RapidOCR:
    return RapidOCR()


def _estimate_skew_angle(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180.0, threshold=80,
        minLineLength=max(40, gray.shape[1] // 8), maxLineGap=20,
    )
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if x2 == x1:
            continue
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if -25 <= angle <= 25:
            angles.append(angle)
    return float(np.median(angles)) if len(angles) >= 3 else 0.0


def _rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a, sin_a = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]
    return cv2.warpAffine(
        image, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )


def preprocess_image(pil_image: Image.Image) -> tuple[np.ndarray, list[str]]:
    notes = []
    oriented = ImageOps.exif_transpose(pil_image).convert("RGB")
    bgr = cv2.cvtColor(np.array(oriented), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if min(h, w) < 900:
        scale = min(2.0, 900.0 / max(1, min(h, w)))
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        notes.append(f"upscaled_{scale:.2f}x")

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_chan)
    bgr = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    notes.append("clahe_contrast")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    skew = _estimate_skew_angle(gray)
    if 0.6 <= abs(skew) <= 25:
        bgr = _rotate_image(bgr, skew)
        notes.append(f"deskewed_{skew:.1f}deg")
    return bgr, notes


def _run_rapidocr_single(engine: RapidOCR, image: np.ndarray):
    out = engine(image)
    texts = list(getattr(out, "txts", None) or [])
    scores_raw = list(getattr(out, "scores", None) or [])
    pairs = [(str(t).strip(), float(s)) for t, s in zip(texts, scores_raw) if str(t).strip()]
    return pairs


# Score orientation by readable English/table labels as well as OCR confidence.
# Confidence alone is unsafe: sideways technical tables can still score highly.
_WORDS = {
    "pump", "motor", "capacity", "head", "speed", "efficiency", "quantity",
    "model", "make", "supply", "voltage", "frequency", "column", "length",
    "bhp", "duty", "point", "material", "year", "remarks", "test", "total",
    "flow", "pressure", "stage", "discharge", "suction", "impeller",
}


def _orientation_score(pairs):
    text = " ".join(t for t, _ in pairs).lower()
    words = re.findall(r"[a-z]{2,}", text)
    recognizable = sum(1 for word in words if word in _WORDS)
    alphabetic = sum(ch.isalpha() for ch in text)
    useful_lines = sum(1 for t, _ in pairs if len(re.findall(r"[A-Za-z]", t)) >= 3)
    avg_conf = sum(s for _, s in pairs) / len(pairs) if pairs else 0.0
    return recognizable * 5 + useful_lines * 0.4 + min(alphabetic, 500) / 100 + avg_conf


def _confidence_level_from_score(score: float, threshold: float) -> ConfidenceLevel:
    if score >= 0.85:
        return "high"
    if score >= threshold:
        return "medium"
    return "low"


def run_ocr_on_pil_image(pil_image: Image.Image, config: Optional[AppConfig] = None) -> OCRResult:
    cfg = config or get_config()
    engine = _get_rapidocr_engine()
    processed, notes = preprocess_image(pil_image)

    # Always compare all four right-angle orientations. Do not trust a high
    # OCR confidence score to prove that a page is upright.
    candidates = []
    rotations = [
        ("0deg", processed),
        ("90cw", cv2.rotate(processed, cv2.ROTATE_90_CLOCKWISE)),
        ("180deg", cv2.rotate(processed, cv2.ROTATE_180)),
        ("270cw", cv2.rotate(processed, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]
    for label, candidate in rotations:
        pairs = _run_rapidocr_single(engine, candidate)
        candidates.append((_orientation_score(pairs), label, pairs))

    _, chosen_rotation, best_pairs = max(candidates, key=lambda item: item[0])
    if chosen_rotation != "0deg":
        notes.append(f"orientation_corrected_{chosen_rotation}")

    lines = [text for text, _ in best_pairs]
    scores = [score for _, score in best_pairs]
    joined = "\n".join(lines)
    if not lines:
        return OCRResult(
            text="", line_count=0, average_confidence=0.0,
            confidence_level="low", review_required=True,
            review_reason="Local OCR detected no readable text on this page/image.",
            preprocessing_notes=notes,
        )

    avg = float(sum(scores) / len(scores)) if scores else 0.0
    level = _confidence_level_from_score(avg, cfg.ocr_confidence_threshold)
    # Rotated-page correction and low OCR confidence both remain visible to reviewer.
    review = avg < cfg.ocr_confidence_threshold
    reason = (
        f"Low local OCR confidence ({avg:.2f} < {cfg.ocr_confidence_threshold:.2f}); manual verification recommended."
        if review else NOT_SPECIFIED
    )
    return OCRResult(
        text=joined, line_count=len(lines), average_confidence=round(avg, 4),
        confidence_level=level, review_required=review,
        review_reason=reason, preprocessing_notes=notes,
    )


def run_ocr_on_bytes(image_bytes: bytes, config: Optional[AppConfig] = None) -> OCRResult:
    with Image.open(BytesIO(image_bytes)) as img:
        return run_ocr_on_pil_image(img, config=config)


def run_ocr_on_file(image_path: Path, config: Optional[AppConfig] = None) -> OCRResult:
    with Image.open(image_path) as img:
        return run_ocr_on_pil_image(img, config=config)
