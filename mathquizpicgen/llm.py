from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

import requests

from .dsl.schema import DslDiagram
from .schemas import DiagramSpec


class DeepSeekClient:
    """Small OpenAI-compatible client for DeepSeek chat endpoints."""

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = "https://api.deepseek.com",
        text_model: str = "deepseek-chat",
        vision_model: str | None = None,
        timeout_s: int = 45,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.text_model = text_model
        self.vision_model = vision_model
        self.timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("DeepSeek API key is not configured.")
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        return response.json()

    def image_to_text(self, image_path: Path) -> str:
        if not self.vision_model:
            return ""
        mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload = {
            "model": self.vision_model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You extract concise math-question text from an image. "
                        "Return only the problem statement and visible labels."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read this simple math question."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{encoded}",
                            },
                        },
                    ],
                },
            ],
        }
        data = self._post_chat(payload)
        return data["choices"][0]["message"]["content"].strip()

    def clean_problem_text(self, raw_text: str) -> str:
        if not raw_text.strip():
            return ""
        payload = {
            "model": self.text_model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You clean OCR text from math-question screenshots. "
                        "Remove unrelated headers, footers, watermarks, ads, names, page numbers, "
                        "answers, and explanations. Return only the actual problem statement."
                    ),
                },
                {"role": "user", "content": raw_text.strip()},
            ],
        }
        data = self._post_chat(payload)
        return data["choices"][0]["message"]["content"].strip()

    def text_to_spec(self, problem_text: str) -> DiagramSpec | None:
        if not problem_text.strip():
            return None
        prompt = _SPEC_PROMPT.replace("{problem_text}", problem_text.strip())
        payload = {
            "model": self.text_model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You convert elementary math word problems into clean diagram JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        data = self._post_chat(payload)
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json(content)
        if not parsed:
            return None
        return DiagramSpec.from_dict(parsed)

    def text_to_dsl(self, problem_text: str) -> DslDiagram | None:
        if not problem_text.strip():
            return None
        payload = {
            "model": self.text_model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You convert elementary math word problems into concise diagram DSL JSON.",
                },
                {"role": "user", "content": _DSL_PROMPT.replace("{problem_text}", problem_text.strip())},
            ],
        }
        data = self._post_chat(payload)
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json(content)
        if not parsed:
            return None
        diagram = DslDiagram.from_dict(parsed)
        diagram.source = "llm"
        return diagram if diagram.entities else None


def _extract_json(text: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None


_SPEC_PROMPT = """Given an elementary math question, produce a drawable JSON diagram.

Problem:
{problem_text}

Return only JSON with this schema:
{
  "width": 900,
  "height": 650,
  "title": "short optional title",
  "primitives": [
    {"kind": "line", "data": {"xy": [x1,y1,x2,y2], "stroke": "#111111", "width": 3}},
    {"kind": "arrow", "data": {"xy": [x1,y1,x2,y2], "stroke": "#111111", "width": 3}},
    {"kind": "rectangle", "data": {"xy": [x1,y1,x2,y2], "outline": "#111111", "fill": "#ffffff", "width": 3}},
    {"kind": "circle", "data": {"center": [cx,cy], "radius": 80, "outline": "#111111", "fill": "#ffffff", "width": 3}},
    {"kind": "ellipse", "data": {"xy": [x1,y1,x2,y2], "outline": "#111111", "fill": "#ffffff", "width": 3}},
    {"kind": "polygon", "data": {"points": [[x,y],[x,y],[x,y]], "outline": "#111111", "fill": "#ffffff", "width": 3}},
    {"kind": "arc", "data": {"xy": [x1,y1,x2,y2], "start": 0, "end": 90, "stroke": "#111111", "width": 3}},
    {"kind": "text", "data": {"xy": [x,y], "text": "A", "fill": "#111111", "size": 32}}
  ]
}

Use a white background and simple textbook-style geometry. Put labels and known values
near the shapes but offset them outside edges, not directly on top of lines. Prefer
coordinates between 40 and width-40 / height-40.
"""


_DSL_PROMPT = """Given an elementary math question, produce high-level diagram DSL JSON.

Problem:
{problem_text}

Return only JSON with this schema:
{
  "intent": "draw_rectangle | cut_rectangle_into_squares | draw_triangle | draw_circle | draw_number_line | draw_fraction_bar | draw_clock",
  "entities": [
    {"id": "R", "kind": "rectangle", "attrs": {"length": 4.2, "width": 2.4, "unit": "cm"}}
  ],
  "measurements": [
    {"kind": "side", "target": "AB", "value": 5, "unit": ""},
    {"kind": "area", "target": "ABC", "value": 10, "unit": ""},
    {"kind": "unknown_side", "target": "BC", "value": null, "unit": ""}
  ],
  "operations": [
    {"kind": "cut_into_squares", "target": "R", "params": {"side": 1, "unit": "cm"}}
  ],
  "display": ["grid", "remainders", "count", "dimensions"]
}

Use DSL semantics, not pixel coordinates. For cutting a rectangle into full equal
squares, express the operation as cut_into_squares and keep the original rectangle
dimensions and square side. For geometry, put each numeric fact into measurements
with its semantic kind, such as side, angle, area, perimeter, radius, diameter, or
unknown_side. Never put area or perimeter values into side labels. Do not calculate
drawing coordinates.
"""
