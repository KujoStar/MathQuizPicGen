from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .schemas import DiagramCandidate


class VisionAnalyzer:
    def __init__(self, threshold: float = 0.42) -> None:
        self.threshold = threshold

    def find_embedded_diagram(self, image_path: Path) -> DiagramCandidate | None:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        binary = _binarize(gray)
        components = _connected_components(binary, width, height)
        if not components:
            return None
        candidates = [_score_box(binary, box, width, height) for box in _group_boxes(components, width, height)]
        candidates = [candidate for candidate in candidates if candidate is not None]
        if not candidates:
            return None
        best = max(candidates, key=lambda item: item.confidence)
        return best if best.confidence >= self.threshold else None

    def recover_diagram(self, image_path: Path, candidate: DiagramCandidate, output_dir: Path) -> dict[str, Path]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        height, width = image.shape[:2]
        x, y, w, h = _expand_box(candidate.bbox, width, height, margin=18)
        crop = image[y : y + h, x : x + w]
        output_dir.mkdir(parents=True, exist_ok=True)
        crop_path = output_dir / "recovered_diagram_crop.png"
        clean_path = output_dir / "recovered_diagram_clean.png"
        svg_path = output_dir / "recovered_diagram.svg"
        meta_path = output_dir / "recovered_metadata.json"

        cv2.imwrite(str(crop_path), crop)
        clean = _clean_crop(crop)
        cv2.imwrite(str(clean_path), clean)
        _write_contour_svg(clean, svg_path)
        meta_path.write_text(
            json.dumps(
                {
                    "bbox": [x, y, w, h],
                    "confidence": candidate.confidence,
                    "reason": candidate.reason,
                    "strategy": "local_cv_crop_clean_vectorize",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "crop_png": crop_path,
            "clean_png": clean_path,
            "svg": svg_path,
            "metadata": meta_path,
        }


def _binarize(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )


def _connected_components(binary: np.ndarray, width: int, height: int) -> list[tuple[int, int, int, int]]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    boxes: list[tuple[int, int, int, int]] = []
    image_area = width * height
    for label in range(1, num_labels):
        x, y, w, h, area = [int(v) for v in stats[label]]
        if area < max(12, image_area * 0.00002):
            continue
        if w > width * 0.96 or h > height * 0.96:
            continue
        boxes.append((x, y, w, h))
    return boxes


def _group_boxes(
    boxes: list[tuple[int, int, int, int]],
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, w, h in boxes:
        if h < 6 and w < 6:
            continue
        pad_x = max(6, min(35, int(w * 0.35)))
        pad_y = max(6, min(35, int(h * 0.35)))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 13))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grouped: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area_ratio = (w * h) / (width * height)
        if area_ratio < 0.015 or area_ratio > 0.78:
            continue
        if w < 45 or h < 45:
            continue
        grouped.append((x, y, w, h))
    return grouped


def _score_box(binary: np.ndarray, box: tuple[int, int, int, int], width: int, height: int) -> DiagramCandidate | None:
    x, y, w, h = box
    crop = binary[y : y + h, x : x + w]
    if crop.size == 0:
        return None
    area_ratio = (w * h) / (width * height)
    ink_ratio = float(np.count_nonzero(crop)) / crop.size
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = len(contours)
    small_text_components = _small_text_component_count(contours)
    long_lines = _hough_line_count(crop)
    circles = _hough_circle_count(crop)
    aspect = w / max(h, 1)

    score = 0.0
    reasons: list[str] = []
    if 0.04 <= area_ratio <= 0.55:
        score += 0.18
        reasons.append("reasonable_area")
    if 0.008 <= ink_ratio <= 0.22:
        score += 0.18
        reasons.append("diagram_like_ink_density")
    if contour_count <= 80:
        score += 0.08
        reasons.append("not_text_dense")
    if long_lines:
        score += min(0.28, 0.06 * long_lines)
        reasons.append(f"hough_lines={long_lines}")
    if circles:
        score += min(0.22, 0.08 * circles)
        reasons.append(f"hough_circles={circles}")
    if 0.25 <= aspect <= 4.2:
        score += 0.08
        reasons.append("balanced_aspect")
    if y > height * 0.18:
        score += 0.05
        reasons.append("below_title_region")
    if _looks_like_text_block(crop, w, h):
        score -= 0.50
        reasons.append("text_block_penalty")
    if _looks_like_short_text_line(h, height, aspect, contour_count, small_text_components, long_lines, circles):
        score -= 0.72
        reasons.append("short_text_line_penalty")
    if area_ratio > 0.62 or ink_ratio > 0.32:
        score -= 0.18
        reasons.append("oversized_or_too_dense")
    return DiagramCandidate(bbox=box, confidence=max(0.0, min(1.0, score)), reason=",".join(reasons))


def _hough_line_count(crop: np.ndarray) -> int:
    edges = cv2.Canny(crop, 50, 150, apertureSize=3)
    min_len = max(24, min(crop.shape[:2]) // 4)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=min_len, maxLineGap=8)
    return 0 if lines is None else min(len(lines), 12)


def _hough_circle_count(crop: np.ndarray) -> int:
    if min(crop.shape[:2]) < 55:
        return 0
    blurred = cv2.medianBlur(crop, 5)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=30,
        param1=80,
        param2=18,
        minRadius=12,
        maxRadius=max(15, min(crop.shape[:2]) // 2),
    )
    return 0 if circles is None else min(circles.shape[1], 8)


def _looks_like_text_block(crop: np.ndarray, width: int, height: int) -> bool:
    horizontal = cv2.reduce(crop, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).flatten()
    active_rows = int(np.count_nonzero(horizontal > 255 * max(2, width * 0.006)))
    row_ratio = active_rows / max(height, 1)
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    smallish = _small_text_component_count(contours)
    return row_ratio > 0.30 and smallish > 14


def _small_text_component_count(contours: tuple[np.ndarray, ...] | list[np.ndarray]) -> int:
    smallish = 0
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if 3 <= w <= 65 and 5 <= h <= 55:
            smallish += 1
    return smallish


def _looks_like_short_text_line(
    box_height: int,
    image_height: int,
    aspect: float,
    contour_count: int,
    small_text_components: int,
    long_lines: int,
    circles: int,
) -> bool:
    if box_height > max(160, image_height * 0.65):
        return False
    if aspect < 2.3:
        return False
    many_glyphs = small_text_components >= 10 and contour_count >= 12
    hough_from_glyphs = long_lines >= 4 or circles >= 2
    return many_glyphs and hough_from_glyphs


def _expand_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    *,
    margin: int,
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(width, x + w + margin)
    y2 = min(height, y + h + margin)
    return x1, y1, x2 - x1, y2 - y1


def _clean_crop(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    pil = Image.fromarray(binary).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _write_contour_svg(clean_bgr: np.ndarray, output_path: Path) -> None:
    gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    ink = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)[1]
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = ink.shape[:2]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 8:
            continue
        epsilon = max(1.0, 0.004 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points = " ".join(f"{int(point[0][0])},{int(point[0][1])}" for point in approx)
        parts.append(f'<polyline points="{points}" fill="none" stroke="#111111" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")
