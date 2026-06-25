from __future__ import annotations

import re

from .schema import DslDiagram, DslEntity, DslMeasurement, DslOperation


class DslParser:
    def parse(self, problem_text: str) -> DslDiagram | None:
        text = problem_text.strip()
        lower = text.lower()
        if not text:
            return None
        square_cut = _parse_square_cut(text)
        if square_cut:
            return square_cut
        if _has_any(lower, ["数轴", "number line"]):
            return _number_line(text)
        if _has_any(lower, ["钟", "clock", "时间"]):
            return _clock()
        if _has_any(lower, ["圆", "circle", "半径", "直径"]):
            return _circle(text)
        if _has_any(lower, ["长方形", "矩形", "rectangle"]):
            return _rectangle(text)
        if _has_any(lower, ["正方形", "square"]):
            return _square(text)
        if _has_any(lower, ["三角形", "triangle", "△"]):
            return _triangle(text)
        if _has_any(lower, ["分数", "fraction", "几分之"]):
            return _fraction_bar(text)
        return None


def _parse_square_cut(text: str) -> DslDiagram | None:
    lower = text.lower()
    if not _has_any(lower, ["正方形", "square"]):
        return None
    if not _has_any(lower, ["长方形", "矩形", "rectangle"]):
        return None
    if not _has_any(lower, ["剪", "切", "裁", "分", "cut"]):
        return None
    length = _number_near(text, [r"长(?:为|是)?\s*", r"([0-9]+(?:\.[0-9]+)?)\s*(?:cm|厘米)?\s*long"])
    width = _number_near(text, [r"宽(?:为|是)?\s*", r"([0-9]+(?:\.[0-9]+)?)\s*(?:cm|厘米)?\s*wide"])
    side = _number_near(text, [r"边长(?:为|是)?\s*", r"side(?:\s*length)?(?:\s*is|\s*=|\s*)"])
    numbers = _unique(_numbers_without_problem_index(text))
    if length is None or width is None:
        candidates = sorted([value for value in numbers if value > 0], reverse=True)
        if len(candidates) < 2:
            return None
        length = length if length is not None else candidates[0]
        width = width if width is not None else candidates[1]
    if side is None:
        side_candidates = [value for value in numbers if 0 < value <= min(length, width)]
        if not side_candidates:
            return None
        side = min(side_candidates)
    length, width = max(length, width), min(length, width)
    return DslDiagram(
        intent="cut_rectangle_into_squares",
        entities=[
            DslEntity(
                id="R",
                kind="rectangle",
                attrs={"length": length, "width": width, "unit": _unit(text) or "cm"},
            )
        ],
        operations=[
            DslOperation(
                kind="cut_into_squares",
                target="R",
                params={"side": side, "unit": _unit(text) or "cm"},
            )
        ],
        display=["grid", "remainders", "count", "dimensions"],
    )


def _rectangle(text: str) -> DslDiagram:
    values = _numbers_without_problem_index(text)
    attrs: dict[str, float | str] = {"unit": _unit(text) or ""}
    length = _number_near(text, [r"长(?:为|是)?\s*", r"length(?:\s*is|\s*=|\s*)", r"([0-9]+(?:\.[0-9]+)?)\s*(?:cm|厘米)?\s*long"])
    width = _number_near(text, [r"宽(?:为|是)?\s*", r"width(?:\s*is|\s*=|\s*)", r"([0-9]+(?:\.[0-9]+)?)\s*(?:cm|厘米)?\s*wide"])
    if length is None and values:
        length = values[0]
    if width is None and len(values) > 1:
        width = values[1]
    if length is not None:
        attrs["length"] = length
    if width is not None:
        attrs["width"] = width
    return DslDiagram(
        intent="draw_rectangle",
        entities=[DslEntity(id="R", kind="rectangle", attrs=attrs)],
        display=["labels", "dimensions"],
    )


def _square(text: str) -> DslDiagram:
    values = _numbers_without_problem_index(text)
    attrs: dict[str, float | str] = {"unit": _unit(text) or ""}
    if values:
        attrs["side"] = values[0]
    return DslDiagram(
        intent="draw_square",
        entities=[DslEntity(id="S", kind="square", attrs=attrs)],
        display=["labels", "dimensions"],
    )


def _triangle(text: str) -> DslDiagram:
    measurements = _triangle_measurements(text)
    return DslDiagram(
        intent="draw_triangle",
        entities=[
            DslEntity(
                id="T",
                kind="triangle",
                attrs={"vertices": ["A", "B", "C"], "unit": _unit(text) or ""},
            )
        ],
        measurements=measurements,
        display=["labels", "side_lengths", "area"],
    )


def _circle(text: str) -> DslDiagram:
    values = _numbers_without_problem_index(text)
    attr_name = "diameter" if _has_any(text.lower(), ["直径", "diameter"]) else "radius"
    attrs: dict[str, float | str] = {"unit": _unit(text) or ""}
    if values:
        attrs[attr_name] = values[0]
    return DslDiagram(
        intent="draw_circle",
        entities=[DslEntity(id="C", kind="circle", attrs=attrs)],
        display=["center", "dimensions"],
    )


def _number_line(text: str) -> DslDiagram:
    values = _numbers_without_problem_index(text)
    return DslDiagram(
        intent="draw_number_line",
        entities=[DslEntity(id="N", kind="number_line", attrs={"ticks": values})],
        display=["ticks"],
    )


def _fraction_bar(text: str) -> DslDiagram:
    values = _numbers_without_problem_index(text)
    parts = int(values[-1]) if values else 4
    return DslDiagram(
        intent="draw_fraction_bar",
        entities=[DslEntity(id="F", kind="fraction_bar", attrs={"parts": parts})],
        display=["segments"],
    )


def _clock() -> DslDiagram:
    return DslDiagram(
        intent="draw_clock",
        entities=[DslEntity(id="K", kind="clock", attrs={})],
        display=["major_ticks", "hands"],
    )


def _number_near(text: str, patterns: list[str]) -> float | None:
    for pattern in patterns:
        if pattern.startswith("("):
            match = re.search(pattern, text, re.I)
        else:
            match = re.search(pattern + r"([0-9]+(?:\.[0-9]+)?)", text, re.I)
        if match:
            return float(match.group(1))
    return None


def _triangle_measurements(text: str) -> list[DslMeasurement]:
    normalized = _normalize_math_text(text)
    unit = _unit(text) or ""
    measurements: list[DslMeasurement] = []
    seen: set[tuple[str, str]] = set()

    for match in re.finditer(r"((?:[A-Z]{2}\s*=\s*)+)(\d+(?:\.\d+)?)", normalized):
        labels = re.findall(r"[A-Z]{2}", match.group(1))
        value = float(match.group(2))
        for label in labels:
            key = ("side", label)
            if _is_triangle_side(label) and key not in seen:
                measurements.append(DslMeasurement(kind="side", target=label, value=value, unit=unit))
                seen.add(key)

    for match in re.finditer(r"\b([A-Z]{2})\s*=\s*(\d+(?:\.\d+)?)", normalized):
        label = match.group(1)
        key = ("side", label)
        if _is_triangle_side(label) and key not in seen:
            measurements.append(DslMeasurement(kind="side", target=label, value=float(match.group(2)), unit=unit))
            seen.add(key)

    for match in re.finditer(r"([A-Z]{2})\s*=\s*(?:\?|$|,|\.)", normalized):
        label = match.group(1)
        key = ("unknown_side", label)
        if _is_triangle_side(label) and key not in seen:
            measurements.append(DslMeasurement(kind="unknown_side", target=label, value=None, unit=unit))
            seen.add(key)

    area = _triangle_area(normalized)
    if area is not None:
        measurements.append(DslMeasurement(kind="area", target="ABC", value=area, unit=f"{unit}^2" if unit else ""))

    return measurements


def _normalize_math_text(text: str) -> str:
    table = str.maketrans({
        "＝": "=",
        "：": ":",
        "，": ",",
        "。": ".",
        "（": "(",
        "）": ")",
    })
    return text.translate(table).replace(" ", "")


def _triangle_area(text: str) -> float | None:
    patterns = [
        r"(?:△?ABC|三角形ABC)?的?面积(?:为|是|=)?(\d+(?:\.\d+)?)",
        r"area(?:of)?(?:triangle)?ABC(?:is|=)?(\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return float(match.group(1))
    return None


def _is_triangle_side(label: str) -> bool:
    return len(label) == 2 and set(label).issubset({"A", "B", "C"}) and label[0] != label[1]


def _numbers_without_problem_index(text: str) -> list[float]:
    cleaned = re.sub(r"^\s*\d+\s*[.、．)]", "", text.strip())
    return [float(raw) for raw in re.findall(r"\d+(?:\.\d+)?", cleaned)]


def _unit(text: str) -> str | None:
    lower = text.lower()
    if "厘米" in text or "cm" in lower:
        return "cm"
    if "毫米" in text or "mm" in lower:
        return "mm"
    if "米" in text or re.search(r"\bm\b", lower):
        return "m"
    return None


def _unique(values: list[float]) -> list[float]:
    unique: list[float] = []
    for value in values:
        if not any(abs(value - existing) < 1e-9 for existing in unique):
            unique.append(value)
    return unique


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)
