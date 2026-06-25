from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    project_root: Path
    api_key_path: Path
    deepseek_base_url: str = "https://api.deepseek.com"
    text_model: str = "deepseek-chat"
    vision_model: str | None = None
    diagram_confidence_threshold: float = 0.42
    use_llm: bool = True

    @classmethod
    def from_project_root(
        cls,
        project_root: Path,
        *,
        text_model: str | None = None,
        vision_model: str | None = None,
        use_llm: bool = True,
    ) -> "AppConfig":
        return cls(
            project_root=project_root,
            api_key_path=project_root / "apikey.txt",
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            text_model=text_model or os.getenv("DEEPSEEK_TEXT_MODEL", "deepseek-chat"),
            vision_model=vision_model or os.getenv("DEEPSEEK_VISION_MODEL") or None,
            use_llm=use_llm,
        )

    def read_api_key(self) -> str | None:
        if not self.api_key_path.exists():
            return None
        key = self.api_key_path.read_text(encoding="utf-8").strip()
        return key or None
