from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class PreprocessResult:
    image_path: Path
    metadata_path: Path
    changed: bool
    steps: list[str] = field(default_factory=list)


class PhotoPreprocessor:
    """Prepare phone photos or unclear screenshots for OCR and diagram detection."""

    def run(self, image_path: Path, output_dir: Path) -> PreprocessResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        processed_path = output_dir / "preprocessed_question.png"
        metadata_path = output_dir / "preprocess_metadata.json"
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        steps: list[str] = []
        work = _limit_size(image, max_side=1800)
        if work.shape[:2] != image.shape[:2]:
            steps.append("resize_for_processing")

        quad = _find_document_quad(work)
        if quad is None:
            quad = _find_bright_page_quad(work)
        if quad is not None:
            warped = _four_point_warp(work, quad)
            if _quad_covers_ink(work, quad) and _warp_quality_ok(warped):
                work = warped
                steps.append("perspective_correction")
            else:
                steps.append("perspective_rejected")
                cropped = _crop_content(work)
                if cropped is not None:
                    work = cropped
                    steps.append("content_crop")
        else:
            cropped = _crop_content(work)
            if cropped is not None:
                work = cropped
                steps.append("content_crop")

        deskewed, angle = _deskew(work)
        if deskewed is not None:
            work = deskewed
            steps.append(f"deskew:{angle:.2f}")

        work = _remove_shadow_and_enhance(work)
        steps.append("shadow_removal_contrast_sharpen")

        cv2.imwrite(str(processed_path), work)
        metadata_path.write_text(
            json.dumps(
                {
                    "source": str(image_path),
                    "output": str(processed_path),
                    "changed": True,
                    "steps": steps,
                    "original_size": [int(image.shape[1]), int(image.shape[0])],
                    "processed_size": [int(work.shape[1]), int(work.shape[0])],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return PreprocessResult(processed_path, metadata_path, changed=True, steps=steps)


def _limit_size(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    side = max(height, width)
    if side <= max_side:
        return image
    scale = max_side / side
    return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def _find_document_quad(image: np.ndarray) -> np.ndarray | None:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    image_area = width * height
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        area = cv2.contourArea(contour)
        if area < image_area * 0.18:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            points = approx.reshape(4, 2).astype("float32")
            if _quad_is_reasonable(points, width, height):
                return _order_points(points)
    return None


def _find_bright_page_quad(image: np.ndarray) -> np.ndarray | None:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    image_area = width * height
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if area < image_area * 0.20 or area > image_area * 0.96:
            continue
        perimeter = cv2.arcLength(contour, True)
        for epsilon_ratio in (0.015, 0.025, 0.04, 0.065):
            approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                points = approx.reshape(4, 2).astype("float32")
                if _quad_is_reasonable(points, width, height):
                    return _order_points(points)
        rect = cv2.boxPoints(cv2.minAreaRect(contour)).astype("float32")
        if _quad_is_reasonable(rect, width, height):
            return _order_points(rect)
    return None


def _quad_is_reasonable(points: np.ndarray, width: int, height: int) -> bool:
    area = cv2.contourArea(points.astype("float32"))
    if area < width * height * 0.18:
        return False
    x, y, w, h = cv2.boundingRect(points.astype("int32"))
    if w < width * 0.35 or h < height * 0.25:
        return False
    return True


def _order_points(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    summed = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(4)
    rect[0] = points[np.argmin(summed)]
    rect[2] = points[np.argmax(summed)]
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]
    return rect


def _four_point_warp(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = points
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_width = max(100, int(max(width_a, width_b)))
    max_height = max(100, int(max(height_a, height_b)))
    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(points, destination)
    return cv2.warpPerspective(image, matrix, (max_width, max_height), flags=cv2.INTER_CUBIC)


def _quad_covers_ink(image: np.ndarray, quad: np.ndarray) -> bool:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(contour) for contour in contours if cv2.contourArea(contour) > 8]
    if not boxes:
        return True
    x1 = min(x for x, _, _, _ in boxes)
    y1 = min(y for _, y, _, _ in boxes)
    x2 = max(x + w for x, _, w, _ in boxes)
    y2 = max(y + h for _, y, _, h in boxes)
    margin = 10
    corners = [
        (x1 - margin, y1 - margin),
        (x2 + margin, y1 - margin),
        (x2 + margin, y2 + margin),
        (x1 - margin, y2 + margin),
    ]
    polygon = quad.astype("float32")
    return all(cv2.pointPolygonTest(polygon, point, False) >= 0 for point in corners)


def _warp_quality_ok(image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    if width < 120 or height < 120:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    ink_count = int(np.count_nonzero(ink))
    if ink_count < 80:
        return False
    margin_x = max(3, int(width * 0.018))
    margin_y = max(3, int(height * 0.018))
    border = np.zeros_like(ink)
    border[:margin_y, :] = 255
    border[-margin_y:, :] = 255
    border[:, :margin_x] = 255
    border[:, -margin_x:] = 255
    border_ink = int(np.count_nonzero(cv2.bitwise_and(ink, border)))
    return border_ink / ink_count < 0.035


def _crop_content(image: np.ndarray) -> np.ndarray | None:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 11))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    boxes = [cv2.boundingRect(contour) for contour in contours if cv2.contourArea(contour) > 20]
    if not boxes:
        return None
    x1 = max(0, min(x for x, _, _, _ in boxes) - 32)
    y1 = max(0, min(y for _, y, _, _ in boxes) - 32)
    x2 = min(width, max(x + w for x, _, w, _ in boxes) + 32)
    y2 = min(height, max(y + h for _, y, _, h in boxes) + 32)
    if (x2 - x1) * (y2 - y1) < width * height * 0.08:
        return None
    if x1 < 8 and y1 < 8 and x2 > width - 8 and y2 > height - 8:
        return None
    return image[y1:y2, x1:x2]


def _deskew(image: np.ndarray) -> tuple[np.ndarray | None, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 120:
        return None, 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    else:
        angle = -angle
    if abs(angle) < 0.6 or abs(angle) > 12:
        return None, 0.0
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))
    matrix[0, 2] += (new_width / 2) - center[0]
    matrix[1, 2] += (new_height / 2) - center[1]
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated, angle


def _remove_shadow_and_enhance(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(gray, 35)
    normalized = cv2.divide(gray, background, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(normalized)
    denoised = cv2.fastNlMeansDenoising(enhanced, None, h=7, templateWindowSize=7, searchWindowSize=21)
    blurred = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.1)
    sharpened = cv2.addWeighted(denoised, 1.45, blurred, -0.45, 0)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
