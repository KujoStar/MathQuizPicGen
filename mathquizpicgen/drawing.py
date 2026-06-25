from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

from .schemas import DiagramSpec, Primitive


class DiagramRenderer:
    def render_png(self, spec: DiagramSpec, output_path: Path) -> None:
        image = Image.new("RGB", (spec.width, spec.height), "white")
        draw = ImageDraw.Draw(image)
        obstacles = _obstacle_segments(spec.primitives)
        for primitive in spec.primitives:
            if primitive.kind != "text":
                self._draw_primitive(draw, primitive)
        for primitive in spec.primitives:
            if primitive.kind != "text":
                continue
            data = dict(primitive.data)
            font = _font(int(data.get("size", 30)))
            data["xy"] = _adjust_text_xy(
                data,
                obstacles,
                spec.width,
                spec.height,
                lambda xy: draw.textbbox(tuple(xy), str(data.get("text", "")), font=font),
            )
            _draw_text(draw, data, font, data.get("fill", "#111111"))
        image.save(output_path)

    def render_svg(self, spec: DiagramSpec, output_path: Path) -> None:
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{spec.width}" height="{spec.height}" viewBox="0 0 {spec.width} {spec.height}">',
            '<rect width="100%" height="100%" fill="white"/>',
        ]
        obstacles = _obstacle_segments(spec.primitives)
        for primitive in spec.primitives:
            if primitive.kind == "text":
                data = dict(primitive.data)
                data["xy"] = _adjust_text_xy(
                    data,
                    obstacles,
                    spec.width,
                    spec.height,
                    lambda xy: _approx_text_bbox(data, xy),
                )
                primitive = replace(primitive, data=data)
            parts.extend(_primitive_to_svg(primitive))
        parts.append("</svg>")
        output_path.write_text("\n".join(parts), encoding="utf-8")

    def _draw_primitive(self, draw: ImageDraw.ImageDraw, primitive: Primitive) -> None:
        data = primitive.data
        width = int(data.get("width", 3))
        stroke = data.get("stroke") or data.get("outline") or "#111111"
        fill = data.get("fill", None)
        if primitive.kind == "line":
            draw.line(_xy(data), fill=stroke, width=width)
        elif primitive.kind == "arrow":
            xy = _xy(data)
            draw.line(xy, fill=stroke, width=width)
            _draw_arrow_head(draw, xy, stroke, width)
        elif primitive.kind == "rectangle":
            draw.rectangle(_xy(data), outline=data.get("outline", stroke), fill=fill, width=width)
        elif primitive.kind == "circle":
            cx, cy = data.get("center", [0, 0])
            radius = int(data.get("radius", 10))
            draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=data.get("outline", stroke), fill=fill, width=width)
        elif primitive.kind == "ellipse":
            draw.ellipse(_xy(data), outline=data.get("outline", stroke), fill=fill, width=width)
        elif primitive.kind == "polygon":
            points = [tuple(map(int, point)) for point in data.get("points", [])]
            if len(points) >= 2:
                draw.polygon(points, outline=data.get("outline", stroke), fill=fill)
                draw.line(points + [points[0]], fill=data.get("outline", stroke), width=width)
        elif primitive.kind == "arc":
            draw.arc(_xy(data), start=int(data.get("start", 0)), end=int(data.get("end", 90)), fill=stroke, width=width)
        elif primitive.kind == "text":
            font = _font(int(data.get("size", 30)))
            _draw_text(draw, data, font, stroke)


def _xy(data: dict) -> list[int]:
    return [int(v) for v in data.get("xy", [0, 0, 0, 0])]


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


def _draw_arrow_head(draw: ImageDraw.ImageDraw, xy: Iterable[int], color: str, width: int) -> None:
    x1, y1, x2, y2 = list(xy)
    angle = math.atan2(y2 - y1, x2 - x1)
    length = max(12, width * 5)
    spread = math.radians(28)
    points = [(x2, y2)]
    for delta in (math.pi - spread, math.pi + spread):
        points.append(
            (
                x2 + length * math.cos(angle + delta),
                y2 + length * math.sin(angle + delta),
            )
        )
    draw.polygon(points, fill=color)


def _draw_text(
    draw: ImageDraw.ImageDraw,
    data: dict,
    font: ImageFont.ImageFont,
    default_fill: str,
) -> None:
    text = str(data.get("text", ""))
    xy = tuple(data.get("xy", [0, 0]))
    fill = data.get("fill", default_fill)
    background = data.get("background")
    padding = int(data.get("padding", max(3, int(data.get("size", 30)) * 0.14)))
    if background and text:
        bbox = draw.textbbox(xy, text, font=font)
        draw.rectangle(
            [
                bbox[0] - padding,
                bbox[1] - padding,
                bbox[2] + padding,
                bbox[3] + padding,
            ],
            fill=background,
        )
    draw.text(xy, text, fill=fill, font=font)


def _primitive_to_svg(primitive: Primitive) -> list[str]:
    data = primitive.data
    width = int(data.get("width", 3))
    stroke = _escape(data.get("stroke") or data.get("outline") or "#111111")
    outline = _escape(data.get("outline", stroke))
    fill = _escape(data.get("fill", "none") or "none")
    if primitive.kind == "line":
        x1, y1, x2, y2 = _xy(data)
        return [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"/>']
    if primitive.kind == "arrow":
        x1, y1, x2, y2 = _xy(data)
        marker = '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#111111"/></marker></defs>'
        return [marker, f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" marker-end="url(#arrow)"/>']
    if primitive.kind == "rectangle":
        x1, y1, x2, y2 = _xy(data)
        return [f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}" stroke="{outline}" fill="{fill}" stroke-width="{width}"/>']
    if primitive.kind == "circle":
        cx, cy = data.get("center", [0, 0])
        radius = int(data.get("radius", 10))
        return [f'<circle cx="{int(cx)}" cy="{int(cy)}" r="{radius}" stroke="{outline}" fill="{fill}" stroke-width="{width}"/>']
    if primitive.kind == "ellipse":
        x1, y1, x2, y2 = _xy(data)
        return [f'<ellipse cx="{(x1 + x2) / 2:.1f}" cy="{(y1 + y2) / 2:.1f}" rx="{abs(x2 - x1) / 2:.1f}" ry="{abs(y2 - y1) / 2:.1f}" stroke="{outline}" fill="{fill}" stroke-width="{width}"/>']
    if primitive.kind == "polygon":
        points = " ".join(f"{int(x)},{int(y)}" for x, y in data.get("points", []))
        return [f'<polygon points="{points}" stroke="{outline}" fill="{fill}" stroke-width="{width}"/>']
    if primitive.kind == "arc":
        return [_arc_to_svg(data, stroke, width)]
    if primitive.kind == "text":
        x, y = data.get("xy", [0, 0])
        text = _escape(str(data.get("text", "")))
        size = int(data.get("size", 30))
        color = _escape(data.get("fill", stroke))
        background = data.get("background")
        stroke_attrs = ""
        if background:
            stroke_attrs = f' stroke="{_escape(str(background))}" stroke-width="{max(4, int(size * 0.22))}" paint-order="stroke fill" stroke-linejoin="round"'
        return [f'<text x="{int(x)}" y="{int(y) + size}" font-size="{size}" fill="{color}" font-family="Arial, sans-serif"{stroke_attrs}>{text}</text>']
    return []


def _arc_to_svg(data: dict, stroke: str, width: int) -> str:
    x1, y1, x2, y2 = _xy(data)
    start = math.radians(float(data.get("start", 0)))
    end = math.radians(float(data.get("end", 90)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx, ry = abs(x2 - x1) / 2, abs(y2 - y1) / 2
    sx, sy = cx + rx * math.cos(start), cy + ry * math.sin(start)
    ex, ey = cx + rx * math.cos(end), cy + ry * math.sin(end)
    large_arc = 1 if abs(end - start) > math.pi else 0
    return f'<path d="M {sx:.1f} {sy:.1f} A {rx:.1f} {ry:.1f} 0 {large_arc} 1 {ex:.1f} {ey:.1f}" stroke="{stroke}" fill="none" stroke-width="{width}"/>'


def _escape(value: str) -> str:
    return str(value).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def _obstacle_segments(primitives: list[Primitive]) -> list[tuple[float, float, float, float]]:
    segments: list[tuple[float, float, float, float]] = []
    for primitive in primitives:
        data = primitive.data
        if primitive.kind in {"line", "arrow"}:
            x1, y1, x2, y2 = _xy(data)
            segments.append((x1, y1, x2, y2))
        elif primitive.kind == "rectangle":
            x1, y1, x2, y2 = _xy(data)
            segments.extend([(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)])
        elif primitive.kind == "polygon":
            points = [tuple(map(float, point)) for point in data.get("points", [])]
            if len(points) >= 2:
                segments.extend((points[index][0], points[index][1], points[(index + 1) % len(points)][0], points[(index + 1) % len(points)][1]) for index in range(len(points)))
    return segments


def _adjust_text_xy(
    data: dict,
    obstacles: list[tuple[float, float, float, float]],
    canvas_width: int,
    canvas_height: int,
    bbox_fn,
) -> list[int]:
    if data.get("auto_avoid", True) is False or not str(data.get("text", "")):
        return [int(v) for v in data.get("xy", [0, 0])]
    original = [int(v) for v in data.get("xy", [0, 0])]
    candidates = _text_candidates(original, int(data.get("size", 30)))
    best_xy = original
    best_score = float("inf")
    for xy in candidates:
        bbox = bbox_fn(xy)
        score = _text_collision_score(bbox, obstacles)
        score += _edge_penalty(bbox, canvas_width, canvas_height)
        score += math.hypot(xy[0] - original[0], xy[1] - original[1]) * 0.08
        if score < best_score:
            best_score = score
            best_xy = xy
    return [int(best_xy[0]), int(best_xy[1])]


def _text_candidates(original: list[int], size: int) -> list[list[int]]:
    step = max(10, int(size * 0.45))
    directions = [(0, 0), (0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    candidates: list[list[int]] = []
    for radius in (0, step, int(step * 1.6), int(step * 2.3), int(step * 3.0)):
        for dx, dy in directions:
            xy = [original[0] + dx * radius, original[1] + dy * radius]
            if xy not in candidates:
                candidates.append(xy)
    return candidates


def _text_collision_score(
    bbox: tuple[float, float, float, float],
    obstacles: list[tuple[float, float, float, float]],
) -> float:
    inflated = _inflate_bbox(bbox, 6)
    collisions = 0
    for segment in obstacles:
        if _segment_intersects_bbox(segment, inflated):
            collisions += 1
    return collisions * 1000


def _edge_penalty(bbox: tuple[float, float, float, float], width: int, height: int) -> float:
    x1, y1, x2, y2 = bbox
    penalty = 0.0
    if x1 < 8:
        penalty += (8 - x1) * 20
    if y1 < 8:
        penalty += (8 - y1) * 20
    if x2 > width - 8:
        penalty += (x2 - width + 8) * 20
    if y2 > height - 8:
        penalty += (y2 - height + 8) * 20
    return penalty


def _approx_text_bbox(data: dict, xy: list[int]) -> tuple[float, float, float, float]:
    text = str(data.get("text", ""))
    size = int(data.get("size", 30))
    width = max(size * 0.45, len(text) * size * 0.58)
    return (xy[0], xy[1], xy[0] + width, xy[1] + size)


def _inflate_bbox(bbox: tuple[float, float, float, float], amount: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 - amount, y1 - amount, x2 + amount, y2 + amount)


def _segment_intersects_bbox(
    segment: tuple[float, float, float, float],
    bbox: tuple[float, float, float, float],
) -> bool:
    x1, y1, x2, y2 = segment
    bx1, by1, bx2, by2 = bbox
    if (bx1 <= x1 <= bx2 and by1 <= y1 <= by2) or (bx1 <= x2 <= bx2 and by1 <= y2 <= by2):
        return True
    edges = [(bx1, by1, bx2, by1), (bx2, by1, bx2, by2), (bx2, by2, bx1, by2), (bx1, by2, bx1, by1)]
    return any(_segments_intersect(segment, edge) for edge in edges)


def _segments_intersect(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    x1, y1, x2, y2 = first
    x3, y3, x4, y4 = second

    def orientation(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def on_segment(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
        return min(ax, cx) <= bx <= max(ax, cx) and min(ay, cy) <= by <= max(ay, cy)

    o1 = orientation(x1, y1, x2, y2, x3, y3)
    o2 = orientation(x1, y1, x2, y2, x4, y4)
    o3 = orientation(x3, y3, x4, y4, x1, y1)
    o4 = orientation(x3, y3, x4, y4, x2, y2)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    eps = 1e-9
    if abs(o1) < eps and on_segment(x1, y1, x3, y3, x2, y2):
        return True
    if abs(o2) < eps and on_segment(x1, y1, x4, y4, x2, y2):
        return True
    if abs(o3) < eps and on_segment(x3, y3, x1, y1, x4, y4):
        return True
    if abs(o4) < eps and on_segment(x3, y3, x2, y2, x4, y4):
        return True
    return False
