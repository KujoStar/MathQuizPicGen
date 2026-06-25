from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .schemas import OcrResult


@dataclass(slots=True)
class TextFilterResult:
    text: str
    raw_text: str
    kept_lines: list[str] = field(default_factory=list)
    removed_lines: list[str] = field(default_factory=list)
    reason: str = "local_heuristic"


class ProblemTextFilter:
    """Keep likely math-problem text and drop headers, footers, watermarks, ads, etc."""

    def clean(self, ocr_result: OcrResult) -> TextFilterResult:
        raw_text = ocr_result.text.strip()
        lines = ocr_result.lines or raw_text.splitlines()
        normalized = [_normalize_line(line) for line in lines]
        normalized = [line for line in normalized if line]
        if not normalized:
            return TextFilterResult(text="", raw_text=raw_text)

        scored = [(line, _score_line(line)) for line in normalized]
        kept = [line for line, score in scored if score >= 1.0]
        removed = [line for line, score in scored if score < 1.0]

        if not kept:
            best_line, best_score = max(scored, key=lambda item: item[1])
            if best_score > -1.0:
                kept = [best_line]
                removed = [line for line in normalized if line != best_line]

        kept = _merge_question_context(kept, normalized)
        removed = [line for line in normalized if line not in kept]
        text = "\n".join(kept).strip()
        return TextFilterResult(
            text=text or raw_text,
            raw_text=raw_text,
            kept_lines=kept,
            removed_lines=removed,
            reason="local_heuristic",
        )

    def write_artifacts(self, result: TextFilterResult, output_dir: Path) -> dict[str, Path]:
        raw_path = output_dir / "raw_ocr.txt"
        metadata_path = output_dir / "text_filter_metadata.json"
        raw_path.write_text(result.raw_text, encoding="utf-8")
        metadata_path.write_text(
            json.dumps(
                {
                    "reason": result.reason,
                    "kept_lines": result.kept_lines,
                    "removed_lines": result.removed_lines,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"raw_ocr": raw_path, "text_filter_metadata": metadata_path}


def _normalize_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"\s+", " ", line)
    line = re.sub(r"^[|:;,.，。！？、\-\s]+", "", line)
    return line.strip()


def _score_line(line: str) -> float:
    lower = line.lower()
    score = 0.0
    if re.search(r"\d", line):
        score += 1.2
    if re.search(r"[+\-×x*/÷=<>≤≥≈∠°π%]", line):
        score += 1.1
    if re.search(r"[？?]", line):
        score += 1.0
    if _has_any(lower, _MATH_WORDS):
        score += 1.4
    if _has_any(lower, _QUESTION_WORDS):
        score += 1.0
    if _has_any(lower, _SHAPE_WORDS):
        score += 1.2
    if _has_any(lower, _NOISE_WORDS):
        score -= 3.2
    if re.search(r"(http|www\.|\.com|\.cn|@)", lower):
        score -= 3.0
    if re.fullmatch(r"\d+\s*/\s*\d+|第?\s*\d+\s*页", line):
        score -= 2.2
    if len(line) <= 2 and not re.search(r"\d|[a-zA-Z]", line):
        score -= 1.5
    if len(line) > 90 and not _has_any(lower, _MATH_WORDS + _QUESTION_WORDS):
        score -= 0.8
    return score


def _merge_question_context(kept: list[str], all_lines: list[str]) -> list[str]:
    kept_set = set(kept)
    expanded: list[str] = []
    for index, line in enumerate(all_lines):
        if line in kept_set:
            if index > 0 and _is_continuation(all_lines[index - 1]) and all_lines[index - 1] not in expanded:
                expanded.append(all_lines[index - 1])
            expanded.append(line)
            if index + 1 < len(all_lines) and _is_continuation(all_lines[index + 1]):
                expanded.append(all_lines[index + 1])
    deduped: list[str] = []
    for line in expanded:
        if line not in deduped and _score_line(line) > -2.0:
            deduped.append(line)
    return deduped


def _is_continuation(line: str) -> bool:
    lower = line.lower()
    if _has_any(lower, _NOISE_WORDS):
        return False
    return bool(
        re.search(r"\d|[a-zA-Z]{2,}|[，,。.；;：:]", line)
        or _has_any(lower, _MATH_WORDS + _QUESTION_WORDS + _SHAPE_WORDS)
    )


def _has_any(text: str, words: list[str]) -> bool:
    return any(word in text for word in words)


_MATH_WORDS = [
    "求",
    "计算",
    "解答",
    "面积",
    "周长",
    "体积",
    "角",
    "边",
    "长",
    "宽",
    "高",
    "半径",
    "直径",
    "厘米",
    "米",
    "cm",
    "m",
    "perimeter",
    "area",
    "length",
    "width",
    "height",
    "radius",
    "diameter",
]

_QUESTION_WORDS = [
    "已知",
    "如图",
    "如果",
    "若",
    "问",
    "多少",
    "几",
    "find",
    "draw",
    "calculate",
    "what",
    "how many",
]

_SHAPE_WORDS = [
    "三角形",
    "长方形",
    "矩形",
    "正方形",
    "圆",
    "数轴",
    "钟",
    "triangle",
    "rectangle",
    "square",
    "circle",
    "number line",
    "clock",
]

_NOISE_WORDS = [
    "答案",
    "解析",
    "参考答案",
    "扫一扫",
    "扫描",
    "水印",
    "公众号",
    "微信",
    "qq",
    "班级",
    "姓名",
    "学校",
    "日期",
    "版权所有",
    "仅供",
    "下载",
    "拍照",
    "cam scanner",
    "camscanner",
    "page",
    "copyright",
    "answer",
    "solution",
]
