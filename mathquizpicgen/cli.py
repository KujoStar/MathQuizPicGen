from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .config import AppConfig
from .pipeline import MathQuizPicPipeline

app = typer.Typer(help="Recover or generate diagrams for simple math-question images.")
console = Console()


@app.command()
def run(
    image: Path = typer.Argument(..., help="Input image of the math question."),
    out_dir: Path = typer.Option(Path("outputs"), "--out-dir", "-o", help="Output directory."),
    force_generate: bool = typer.Option(False, "--force-generate", help="Skip embedded-diagram recovery and generate from text."),
    no_preprocess: bool = typer.Option(False, "--no-preprocess", help="Disable photo cleanup, deskew, and perspective correction."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Disable DeepSeek calls and use only local CV/OCR/rules."),
    text_model: Optional[str] = typer.Option(None, "--text-model", help="DeepSeek text model name."),
    vision_model: Optional[str] = typer.Option(None, "--vision-model", help="Optional vision model name if your endpoint supports images."),
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    config = AppConfig.from_project_root(
        project_root,
        text_model=text_model,
        vision_model=vision_model,
        use_llm=not no_llm,
    )
    result = MathQuizPicPipeline(config).run(
        image,
        out_dir,
        force_generate=force_generate,
        preprocess=not no_preprocess,
    )

    console.print(f"[bold green]Done[/bold green] mode={result.mode} confidence={result.confidence:.2f}")
    table = Table("Artifact", "Path")
    for name, path in result.files.items():
        table.add_row(name, str(path))
    console.print(table)
    for note in result.notes:
        console.print(f"- {note}")


if __name__ == "__main__":
    app()
