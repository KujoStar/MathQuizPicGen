from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(slots=True)
class AugmentationResult:
    files: dict[str, Path]
    note: str


@dataclass(slots=True)
class SquareCutTask:
    length: float
    width: float
    square_side: float

    @property
    def columns(self) -> int:
        return int(math.floor(self.length / self.square_side + 1e-9))

    @property
    def rows(self) -> int:
        return int(math.floor(self.width / self.square_side + 1e-9))

    @property
    def count(self) -> int:
        return self.columns * self.rows


class DiagramAugmenter:
    def augment(
        self,
        problem_text: str,
        recovered_clean_path: Path,
        output_dir: Path,
    ) -> AugmentationResult | None:
        task = _parse_square_cut_task(problem_text)
        if task is None:
            return None
        image = cv2.imread(str(recovered_clean_path))
        if image is None:
            return None
        rect = _find_main_rectangle(image)
        if rect is None:
            return None

        augmented = _draw_square_cut_overlay(image, rect, task)
        png_path = output_dir / "augmented_diagram.png"
        meta_path = output_dir / "augmentation_metadata.json"
        cv2.imwrite(str(png_path), augmented)
        meta_path.write_text(
            json.dumps(
                {
                    "strategy": "rectangle_square_cut_grid",
                    "length": task.length,
                    "width": task.width,
                    "square_side": task.square_side,
                    "columns": task.columns,
                    "rows": task.rows,
                    "max_square_count": task.count,
                    "rectangle_bbox": list(rect),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return AugmentationResult(
            files={"augmented_png": png_path, "augmentation_metadata": meta_path},
            note=(
                f"Augmented embedded rectangle with a {task.columns}x{task.rows} grid "
                f"for {task.count} full square(s)."
            ),
        )


def _parse_square_cut_task(text: str) -> SquareCutTask | None:
    lower = text.lower()
    if not _has_any(lower, ["正方形", "square"]):
        return None
    if not _has_any(lower, ["长方形", "矩形", "rectangle"]):
        return None
    if not _has_any(lower, ["剪", "切", "裁", "分", "cut"]):
        return None

    length = _number_after(text, [r"长(?:为|是)?\s*", r"length(?:\s*is|\s*=|\s*)", r"([0-9]+(?:\.[0-9]+)?)\s*(?:cm|厘米)?\s*long"])
    width = _number_after(text, [r"宽(?:为|是)?\s*", r"width(?:\s*is|\s*=|\s*)", r"([0-9]+(?:\.[0-9]+)?)\s*(?:cm|厘米)?\s*wide"])
    side = _number_after(text, [r"边长(?:为|是)?\s*", r"side(?:\s*length)?(?:\s*is|\s*=|\s*)"])
    numbers = _numbers_without_problem_index(text)

    if length is None or width is None:
        candidates = _unique_numbers(number for number in numbers if number > 0)
        if len(candidates) < 2:
            return None
        candidates = sorted(candidates, reverse=True)
        length = length if length is not None else candidates[0]
        width = width if width is not None else candidates[1]
    if side is None:
        smaller = [number for number in numbers if 0 < number <= min(length, width)]
        if not smaller:
            return None
        side = min(smaller)

    if min(length, width, side) <= 0:
        return None
    if side > max(length, width):
        return None
    return SquareCutTask(length=max(length, width), width=min(length, width), square_side=side)


def _number_after(text: str, prefixes: list[str]) -> float | None:
    for pattern in prefixes:
        if pattern.startswith("("):
            match = re.search(pattern, text, re.I)
        else:
            match = re.search(pattern + r"([0-9]+(?:\.[0-9]+)?)", text, re.I)
        if match:
            return float(match.group(1))
    return None


def _unique_numbers(numbers) -> list[float]:
    unique: list[float] = []
    for number in numbers:
        if not any(abs(number - existing) < 1e-9 for existing in unique):
            unique.append(number)
    return unique


def _numbers_without_problem_index(text: str) -> list[float]:
    cleaned = re.sub(r"^\s*\d+\s*[.、．)]", "", text.strip())
    return [float(raw) for raw in re.findall(r"\d+(?:\.\d+)?", cleaned)]


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _find_main_rectangle(image: np.ndarray) -> tuple[int, int, int, int] | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[int, int, int, int, float]] = []
    height, width = ink.shape[:2]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area_ratio = (w * h) / max(width * height, 1)
        aspect = w / max(h, 1)
        if area_ratio < 0.08 or not 1.15 <= aspect <= 5.0:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        rectangular_bonus = 1.0 if len(approx) == 4 else 0.0
        candidates.append((x, y, w, h, area_ratio + rectangular_bonus))
    if candidates:
        x, y, w, h, _ = max(candidates, key=lambda item: item[4])
        return x, y, w, h
    lines = cv2.HoughLinesP(ink, 1, np.pi / 180, threshold=35, minLineLength=40, maxLineGap=8)
    if lines is None:
        return None
    xs: list[int] = []
    ys: list[int] = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = [int(v) for v in line]
        xs.extend([x1, x2])
        ys.extend([y1, y2])
    if not xs or not ys:
        return None
    x1, x2 = max(0, min(xs)), min(width - 1, max(xs))
    y1, y2 = max(0, min(ys)), min(height - 1, max(ys))
    if x2 - x1 < 60 or y2 - y1 < 35:
        return None
    return x1, y1, x2 - x1, y2 - y1


def _draw_square_cut_overlay(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    task: SquareCutTask,
) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    x, y, w, h = rect
    usable_w = w * (task.columns * task.square_side / task.length)
    usable_h = h * (task.rows * task.square_side / task.width)
    grid_right = x + usable_w
    grid_bottom = y + usable_h

    grid_color = "#d11f1f"
    leftover_color = "#777777"
    line_width = max(2, int(min(w, h) * 0.018))
    for col in range(task.columns + 1):
        gx = x + col * usable_w / max(task.columns, 1)
        draw.line([(gx, y), (gx, grid_bottom)], fill=grid_color, width=line_width)
    for row in range(task.rows + 1):
        gy = y + row * usable_h / max(task.rows, 1)
        draw.line([(x, gy), (grid_right, gy)], fill=grid_color, width=line_width)
    if grid_right < x + w - 2:
        draw.rectangle([grid_right, y, x + w, y + h], outline=leftover_color, width=max(1, line_width - 1))
    if grid_bottom < y + h - 2:
        draw.rectangle([x, grid_bottom, x + w, y + h], outline=leftover_color, width=max(1, line_width - 1))

    font = _font(max(18, int(min(w, h) * 0.16)))
    caption = f"{task.columns} x {task.rows} = {task.count}"
    tx = x + max(4, int(w * 0.04))
    ty = max(4, y - int(min(w, h) * 0.22))
    draw.text((tx, ty), caption, fill=grid_color, font=font)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()
