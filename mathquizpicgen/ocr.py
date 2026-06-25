from __future__ import annotations

from pathlib import Path
from typing import Any

from .schemas import OcrResult


class OcrEngine:
    """Use the fastest available local OCR backend, falling back gracefully."""

    def __init__(self) -> None:
        self._rapidocr: Any | None = None
        self._has_pytesseract = False
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapidocr = RapidOCR()
        except Exception:
            self._rapidocr = None
        try:
            import pytesseract  # noqa: F401

            self._has_pytesseract = True
        except Exception:
            self._has_pytesseract = False

    def read(self, image_path: Path) -> OcrResult:
        if self._rapidocr is not None:
            result = self._read_rapidocr(image_path)
            if result.text.strip():
                return result
        if self._has_pytesseract:
            result = self._read_pytesseract(image_path)
            if result.text.strip():
                return result
        return OcrResult(text="", confidence=0.0, engine="none")

    def _read_rapidocr(self, image_path: Path) -> OcrResult:
        try:
            raw, _ = self._rapidocr(str(image_path))
        except Exception:
            return OcrResult(text="", confidence=0.0, engine="rapidocr-error")
        if not raw:
            return OcrResult(text="", confidence=0.0, engine="rapidocr")
        lines: list[str] = []
        boxes: list[tuple[int, int, int, int]] = []
        confidences: list[float] = []
        for item in raw:
            box, text, score = item[0], item[1], float(item[2])
            lines.append(str(text))
            confidences.append(score)
            xs = [int(point[0]) for point in box]
            ys = [int(point[1]) for point in box]
            boxes.append((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
        confidence = sum(confidences) / max(len(confidences), 1)
        return OcrResult(
            text="\n".join(lines),
            confidence=confidence,
            engine="rapidocr",
            boxes=boxes,
            lines=lines,
        )

    def _read_pytesseract(self, image_path: Path) -> OcrResult:
        try:
            import pytesseract
            from PIL import Image

            image = Image.open(image_path)
            text = pytesseract.image_to_string(image, lang="chi_sim+eng")
        except Exception:
            return OcrResult(text="", confidence=0.0, engine="pytesseract-error")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return OcrResult(
            text=text.strip(),
            confidence=0.35 if text.strip() else 0.0,
            engine="pytesseract",
            lines=lines,
        )
