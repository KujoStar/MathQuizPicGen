from __future__ import annotations

import math

from .schema import DslDiagram, DslEntity, DslMeasurement, DslOperation
from ..schemas import DiagramSpec, Primitive


class DslCompiler:
    def compile(self, diagram: DslDiagram) -> DiagramSpec | None:
        if not diagram.entities:
            return None
        operation = diagram.operations[0] if diagram.operations else None
        entity = diagram.entities[0]
        if operation and operation.kind == "cut_into_squares":
            return _cut_rectangle_into_squares(entity, operation)
        if entity.kind == "rectangle":
            return _rectangle(entity)
        if entity.kind == "square":
            return _square(entity)
        if entity.kind == "triangle":
            return _triangle(entity, diagram.measurements)
        if entity.kind == "circle":
            return _circle(entity)
        if entity.kind == "number_line":
            return _number_line(entity)
        if entity.kind == "fraction_bar":
            return _fraction_bar(entity)
        if entity.kind == "clock":
            return _clock()
        return None


def _cut_rectangle_into_squares(entity: DslEntity, operation: DslOperation) -> DiagramSpec | None:
    length = _float(entity.attrs.get("length"))
    width = _float(entity.attrs.get("width"))
    side = _float(operation.params.get("side"))
    if not length or not width or not side:
        return None
    length, width = max(length, width), min(length, width)
    columns = int(math.floor(length / side + 1e-9))
    rows = int(math.floor(width / side + 1e-9))
    if columns <= 0 or rows <= 0:
        return None
    x, y, rect_w = 150, 210, 600
    rect_h = max(100, int(rect_w * width / length))
    grid_w = int(rect_w * columns * side / length)
    grid_h = int(rect_h * rows * side / width)
    primitives: list[Primitive] = [
        Primitive("rectangle", {"xy": [x, y, x + rect_w, y + rect_h], "outline": "#111111", "fill": "#ffffff", "width": 4}),
    ]
    for col in range(columns + 1):
        gx = int(x + col * grid_w / columns)
        primitives.append(Primitive("line", {"xy": [gx, y, gx, y + grid_h], "stroke": "#d11f1f", "width": 3}))
    for row in range(rows + 1):
        gy = int(y + row * grid_h / rows)
        primitives.append(Primitive("line", {"xy": [x, gy, x + grid_w, gy], "stroke": "#d11f1f", "width": 3}))
    if grid_w < rect_w:
        primitives.append(Primitive("rectangle", {"xy": [x + grid_w, y, x + rect_w, y + rect_h], "outline": "#777777", "fill": None, "width": 2}))
    if grid_h < rect_h:
        primitives.append(Primitive("rectangle", {"xy": [x, y + grid_h, x + rect_w, y + rect_h], "outline": "#777777", "fill": None, "width": 2}))
    unit = str(entity.attrs.get("unit") or operation.params.get("unit") or "")
    primitives.extend(
        [
            Primitive("text", {"xy": [x + 20, y - 52], "text": f"{columns} x {rows} = {columns * rows}", "size": 34, "fill": "#d11f1f"}),
            Primitive("text", {"xy": [x + rect_w // 2 - 52, y + rect_h + 32], "text": _measure(length, unit), "size": 30}),
            Primitive("text", {"xy": [x + rect_w + 24, y + rect_h // 2 - 18], "text": _measure(width, unit), "size": 30}),
        ]
    )
    return DiagramSpec(title="square cut grid", primitives=primitives)


def _rectangle(entity: DslEntity) -> DiagramSpec:
    x1, y1, x2, y2 = 190, 170, 710, 500
    primitives = [
        Primitive("rectangle", {"xy": [x1, y1, x2, y2], "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("text", {"xy": [174, 126], "text": "A", "size": 32}),
        Primitive("text", {"xy": [713, 126], "text": "B", "size": 32}),
        Primitive("text", {"xy": [713, 504], "text": "C", "size": 32}),
        Primitive("text", {"xy": [174, 504], "text": "D", "size": 32}),
    ]
    unit = str(entity.attrs.get("unit") or "")
    length = _float(entity.attrs.get("length"))
    width = _float(entity.attrs.get("width"))
    if length is not None:
        primitives.append(Primitive("text", {"xy": [425, 112], "text": _measure(length, unit), "size": 30}))
    if width is not None:
        primitives.append(Primitive("text", {"xy": [734, 315], "text": _measure(width, unit), "size": 30}))
    return DiagramSpec(title="rectangle", primitives=primitives)


def _square(entity: DslEntity) -> DiagramSpec:
    primitives = [
        Primitive("rectangle", {"xy": [250, 130, 650, 530], "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("text", {"xy": [236, 92], "text": "A", "size": 32}),
        Primitive("text", {"xy": [660, 92], "text": "B", "size": 32}),
        Primitive("text", {"xy": [660, 536], "text": "C", "size": 32}),
        Primitive("text", {"xy": [236, 536], "text": "D", "size": 32}),
    ]
    side = _float(entity.attrs.get("side"))
    unit = str(entity.attrs.get("unit") or "")
    if side is not None:
        primitives.append(Primitive("text", {"xy": [428, 76], "text": _measure(side, unit), "size": 30}))
    return DiagramSpec(title="square", primitives=primitives)


def _triangle(entity: DslEntity, measurements: list[DslMeasurement]) -> DiagramSpec:
    points = [[450, 110], [210, 520], [690, 520]]
    primitives = [
        Primitive("polygon", {"points": points, "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("text", {"xy": [435, 62], "text": "A", "size": 34}),
        Primitive("text", {"xy": [170, 515], "text": "B", "size": 34}),
        Primitive("text", {"xy": [704, 515], "text": "C", "size": 34}),
    ]
    side_positions = {"AB": [270, 272], "BA": [270, 272], "AC": [614, 272], "CA": [614, 272], "BC": [438, 532], "CB": [438, 532]}
    for measurement in measurements:
        if measurement.kind != "side" or measurement.value is None:
            continue
        xy = side_positions.get(measurement.target)
        if xy:
            primitives.append(Primitive("text", {"xy": xy, "text": _measure_value(measurement), "size": 28}))
    for measurement in measurements:
        if measurement.kind == "unknown_side":
            xy = side_positions.get(measurement.target)
            if xy:
                primitives.append(Primitive("text", {"xy": [xy[0], xy[1] + 34], "text": "?", "size": 28, "fill": "#d11f1f"}))
    for measurement in measurements:
        if measurement.kind == "area" and measurement.value is not None:
            primitives.append(Primitive("text", {"xy": [398, 382], "text": f"S={_measure_value(measurement)}", "size": 28}))
    return DiagramSpec(title="triangle", primitives=primitives)


def _circle(entity: DslEntity) -> DiagramSpec:
    primitives = [
        Primitive("circle", {"center": [450, 330], "radius": 190, "outline": "#111111", "fill": "#ffffff", "width": 4}),
        Primitive("line", {"xy": [450, 330, 640, 330], "stroke": "#111111", "width": 3}),
        Primitive("text", {"xy": [430, 336], "text": "O", "size": 30}),
    ]
    unit = str(entity.attrs.get("unit") or "")
    radius = _float(entity.attrs.get("radius"))
    diameter = _float(entity.attrs.get("diameter"))
    if radius is not None:
        primitives.append(Primitive("text", {"xy": [522, 292], "text": f"r={_measure(radius, unit)}", "size": 30}))
    elif diameter is not None:
        primitives.append(Primitive("line", {"xy": [260, 330, 640, 330], "stroke": "#111111", "width": 3}))
        primitives.append(Primitive("text", {"xy": [410, 292], "text": f"d={_measure(diameter, unit)}", "size": 30}))
    return DiagramSpec(title="circle", primitives=primitives)


def _number_line(entity: DslEntity) -> DiagramSpec:
    primitives = [Primitive("arrow", {"xy": [100, 330, 800, 330], "stroke": "#111111", "width": 4})]
    ticks = entity.attrs.get("ticks") or list(range(0, 6))
    ticks = ticks[:8]
    for index, value in enumerate(ticks):
        x = 120 + index * 90
        primitives.append(Primitive("line", {"xy": [x, 312, x, 348], "stroke": "#111111", "width": 3}))
        primitives.append(Primitive("text", {"xy": [x - 12, 356], "text": str(value), "size": 26}))
    return DiagramSpec(title="number line", primitives=primitives)


def _fraction_bar(entity: DslEntity) -> DiagramSpec:
    parts = int(_float(entity.attrs.get("parts")) or 4)
    parts = max(2, min(10, parts))
    primitives = [Primitive("rectangle", {"xy": [140, 270, 760, 390], "outline": "#111111", "fill": "#ffffff", "width": 4})]
    segment = 620 / parts
    for index in range(1, parts):
        x = int(140 + index * segment)
        primitives.append(Primitive("line", {"xy": [x, 270, x, 390], "stroke": "#111111", "width": 3}))
    return DiagramSpec(title="fraction bar", primitives=primitives)


def _clock() -> DiagramSpec:
    return DiagramSpec(
        title="clock",
        primitives=[
            Primitive("circle", {"center": [450, 330], "radius": 210, "outline": "#111111", "fill": "#ffffff", "width": 4}),
            Primitive("text", {"xy": [435, 105], "text": "12", "size": 28}),
            Primitive("text", {"xy": [648, 316], "text": "3", "size": 28}),
            Primitive("text", {"xy": [443, 520], "text": "6", "size": 28}),
            Primitive("text", {"xy": [232, 316], "text": "9", "size": 28}),
            Primitive("line", {"xy": [450, 330, 450, 205], "stroke": "#111111", "width": 5}),
            Primitive("line", {"xy": [450, 330, 555, 330], "stroke": "#111111", "width": 4}),
        ],
    )


def _float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _measure(value: float, unit: str) -> str:
    raw = f"{value:g}"
    return f"{raw} {unit}".strip()


def _measure_value(measurement: DslMeasurement) -> str:
    try:
        raw = f"{float(measurement.value):g}"
    except (TypeError, ValueError):
        raw = str(measurement.value)
    if measurement.unit:
        return f"{raw} {measurement.unit}"
    return raw
