from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


PrimitiveKind = Literal[
    "line",
    "arrow",
    "rectangle",
    "circle",
    "ellipse",
    "polygon",
    "text",
    "arc",
]


@dataclass(slots=True)
class DiagramCandidate:
    bbox: tuple[int, int, int, int]
    confidence: float
    reason: str

    @property
    def x(self) -> int:
        return self.bbox[0]

    @property
    def y(self) -> int:
        return self.bbox[1]

    @property
    def w(self) -> int:
        return self.bbox[2]

    @property
    def h(self) -> int:
        return self.bbox[3]


@dataclass(slots=True)
class OcrResult:
    text: str
    confidence: float
    engine: str
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Primitive:
    kind: PrimitiveKind
    data: dict[str, Any]


@dataclass(slots=True)
class DiagramSpec:
    width: int = 900
    height: int = 650
    title: str = ""
    primitives: list[Primitive] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DiagramSpec":
        width = int(payload.get("width", 900))
        height = int(payload.get("height", 650))
        title = str(payload.get("title", ""))
        primitives: list[Primitive] = []
        for raw in payload.get("primitives", []):
            if not isinstance(raw, dict):
                continue
            kind = raw.get("kind")
            data = raw.get("data", {})
            if kind in {
                "line",
                "arrow",
                "rectangle",
                "circle",
                "ellipse",
                "polygon",
                "text",
                "arc",
            } and isinstance(data, dict):
                primitives.append(Primitive(kind=kind, data=data))
        return cls(width=width, height=height, title=title, primitives=primitives)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "title": self.title,
            "primitives": [
                {"kind": primitive.kind, "data": primitive.data}
                for primitive in self.primitives
            ],
        }


@dataclass(slots=True)
class PipelineResult:
    mode: Literal["recovered", "generated", "augmented"]
    output_dir: Path
    files: dict[str, Path]
    confidence: float
    notes: list[str] = field(default_factory=list)
