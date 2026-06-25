from __future__ import annotations

import re

from .schemas import DiagramSpec, Primitive


def rule_based_spec(problem_text: str) -> DiagramSpec:
    text = problem_text.lower()
    if _has_any(text, ["数轴", "number line"]):
        return _number_line(problem_text)
    if _has_any(text, ["钟", "clock", "时间"]):
        return _clock(problem_text)
    if _has_any(text, ["圆", "circle", "半径", "直径"]):
        return _circle(problem_text)
    if _has_any(text, ["长方形", "矩形", "rectangle"]):
        return _rectangle(problem_text)
    if _has_any(text, ["正方形", "square"]):
        return _square(problem_text)
    if _has_any(text, ["三角形", "triangle", "△"]):
        return _triangle(problem_text)
    if _has_any(text, ["分数", "fraction", "几分之"]):
        return _fraction_bar(problem_text)
    return _generic_math_picture(problem_text)


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _triangle(problem_text: str) -> DiagramSpec:
    points = [[450, 110], [210, 520], [690, 520]]
    primitives = [
        Primitive("polygon", {"points": points, "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("text", {"xy": [435, 62], "text": "A", "size": 34}),
        Primitive("text", {"xy": [170, 515], "text": "B", "size": 34}),
        Primitive("text", {"xy": [704, 515], "text": "C", "size": 34}),
    ]
    values = _numbers(problem_text)
    if values:
        primitives.append(Primitive("text", {"xy": [270, 272], "text": str(values[0]), "size": 28}))
    if len(values) > 1:
        primitives.append(Primitive("text", {"xy": [614, 272], "text": str(values[1]), "size": 28}))
    if len(values) > 2:
        primitives.append(Primitive("text", {"xy": [438, 532], "text": str(values[2]), "size": 28}))
    return DiagramSpec(title="triangle", primitives=primitives)


def _rectangle(problem_text: str) -> DiagramSpec:
    primitives = [
        Primitive("rectangle", {"xy": [190, 170, 710, 500], "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("text", {"xy": [174, 126], "text": "A", "size": 32}),
        Primitive("text", {"xy": [713, 126], "text": "B", "size": 32}),
        Primitive("text", {"xy": [713, 504], "text": "C", "size": 32}),
        Primitive("text", {"xy": [174, 504], "text": "D", "size": 32}),
    ]
    values = _numbers(problem_text)
    if values:
        primitives.append(Primitive("text", {"xy": [425, 112], "text": str(values[0]), "size": 30}))
    if len(values) > 1:
        primitives.append(Primitive("text", {"xy": [734, 315], "text": str(values[1]), "size": 30}))
    return DiagramSpec(title="rectangle", primitives=primitives)


def _square(problem_text: str) -> DiagramSpec:
    primitives = [
        Primitive("rectangle", {"xy": [250, 130, 650, 530], "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("text", {"xy": [236, 92], "text": "A", "size": 32}),
        Primitive("text", {"xy": [660, 92], "text": "B", "size": 32}),
        Primitive("text", {"xy": [660, 536], "text": "C", "size": 32}),
        Primitive("text", {"xy": [236, 536], "text": "D", "size": 32}),
    ]
    values = _numbers(problem_text)
    if values:
        primitives.append(Primitive("text", {"xy": [428, 76], "text": str(values[0]), "size": 30}))
    return DiagramSpec(title="square", primitives=primitives)


def _circle(problem_text: str) -> DiagramSpec:
    primitives = [
        Primitive("circle", {"center": [450, 330], "radius": 190, "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("line", {"xy": [450, 330, 640, 330], "stroke": "#111111", "width": 3}),
        Primitive("text", {"xy": [430, 336], "text": "O", "size": 30}),
    ]
    values = _numbers(problem_text)
    if values:
        primitives.append(Primitive("text", {"xy": [522, 292], "text": f"r={values[0]}", "size": 30}))
    return DiagramSpec(title="circle", primitives=primitives)


def _number_line(problem_text: str) -> DiagramSpec:
    primitives = [
        Primitive("arrow", {"xy": [100, 330, 800, 330], "stroke": "#111111", "width": 4}),
    ]
    values = _numbers(problem_text)
    ticks = values if len(values) >= 2 else list(range(0, 6))
    if len(ticks) > 8:
        ticks = ticks[:8]
    for index, value in enumerate(ticks):
        x = 120 + index * 90
        primitives.append(Primitive("line", {"xy": [x, 312, x, 348], "stroke": "#111111", "width": 3}))
        primitives.append(Primitive("text", {"xy": [x - 12, 356], "text": str(value), "size": 26}))
    return DiagramSpec(title="number line", primitives=primitives)


def _clock(problem_text: str) -> DiagramSpec:
    primitives = [
        Primitive("circle", {"center": [450, 330], "radius": 210, "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("text", {"xy": [435, 105], "text": "12", "size": 28}),
        Primitive("text", {"xy": [648, 316], "text": "3", "size": 28}),
        Primitive("text", {"xy": [443, 520], "text": "6", "size": 28}),
        Primitive("text", {"xy": [232, 316], "text": "9", "size": 28}),
        Primitive("line", {"xy": [450, 330, 450, 205], "stroke": "#111111", "width": 5}),
        Primitive("line", {"xy": [450, 330, 555, 330], "stroke": "#111111", "width": 4}),
    ]
    return DiagramSpec(title="clock", primitives=primitives)


def _fraction_bar(problem_text: str) -> DiagramSpec:
    values = _numbers(problem_text)
    parts = max(2, min(10, int(values[-1]) if values else 4))
    primitives: list[Primitive] = [
        Primitive("rectangle", {"xy": [140, 270, 760, 390], "outline": "#111111", "fill": "#ffffff", "width": 4}),
    ]
    segment = 620 / parts
    for index in range(1, parts):
        x = int(140 + index * segment)
        primitives.append(Primitive("line", {"xy": [x, 270, x, 390], "stroke": "#111111", "width": 3}))
    return DiagramSpec(title="fraction bar", primitives=primitives)


def _generic_math_picture(problem_text: str) -> DiagramSpec:
    values = _numbers(problem_text)
    primitives = [
        Primitive("rectangle", {"xy": [160, 250, 740, 405], "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("line", {"xy": [160, 405, 740, 405], "stroke": "#111111", "width": 4}),
    ]
    for index, value in enumerate(values[:5]):
        x = 195 + index * 105
        primitives.append(Primitive("circle", {"center": [x, 328], "radius": 34, "outline": "#111111", "fill": "#ffffff", "width": 3}))
        primitives.append(Primitive("text", {"xy": [x - 16, 300], "text": str(value), "size": 26}))
    if not values:
        primitives.append(Primitive("text", {"xy": [300, 305], "text": "?", "size": 60}))
    return DiagramSpec(title="math model", primitives=primitives)


def _numbers(text: str) -> list[int | float]:
    values: list[int | float] = []
    for raw in re.findall(r"-?\d+(?:\.\d+)?", text):
        value: int | float
        if "." in raw:
            value = float(raw)
        else:
            value = int(raw)
        values.append(value)
    return values
