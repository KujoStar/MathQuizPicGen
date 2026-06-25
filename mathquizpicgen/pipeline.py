from __future__ import annotations

import json
from pathlib import Path

from .augmentation import DiagramAugmenter
from .config import AppConfig
from .dsl import DslCompiler, DslParser
from .drawing import DiagramRenderer
from .llm import DeepSeekClient
from .ocr import OcrEngine
from .parser import rule_based_spec
from .preprocess import PhotoPreprocessor
from .schemas import DiagramSpec, PipelineResult
from .text_filter import ProblemTextFilter
from .vision import VisionAnalyzer


class MathQuizPicPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.vision = VisionAnalyzer(config.diagram_confidence_threshold)
        self.preprocessor = PhotoPreprocessor()
        self.ocr = OcrEngine()
        self.text_filter = ProblemTextFilter()
        self.augmenter = DiagramAugmenter()
        self.dsl_parser = DslParser()
        self.dsl_compiler = DslCompiler()
        self.renderer = DiagramRenderer()
        api_key = config.read_api_key() if config.use_llm else None
        self.llm = DeepSeekClient(
            api_key,
            base_url=config.deepseek_base_url,
            text_model=config.text_model,
            vision_model=config.vision_model,
        )

    def run(
        self,
        image_path: Path,
        output_dir: Path,
        *,
        force_generate: bool = False,
        preprocess: bool = True,
    ) -> PipelineResult:
        image_path = image_path.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        notes: list[str] = []
        working_image = image_path
        extra_files: dict[str, Path] = {}

        if preprocess:
            try:
                preprocess_result = self.preprocessor.run(image_path, output_dir)
                working_image = preprocess_result.image_path
                extra_files["preprocessed"] = preprocess_result.image_path
                extra_files["preprocess_metadata"] = preprocess_result.metadata_path
                notes.append("Photo preprocessing applied: " + ", ".join(preprocess_result.steps) + ".")
            except Exception as exc:
                notes.append(f"Photo preprocessing failed; using original image: {exc}")
        else:
            notes.append("Photo preprocessing disabled.")

        candidate = None
        if not force_generate:
            candidate = self.vision.find_embedded_diagram(working_image)
            if candidate:
                notes.append("Detected an embedded diagram; checking problem text for required augmentation.")
            else:
                notes.append("No high-confidence embedded diagram was detected.")

        ocr_result = self.ocr.read(working_image)
        filter_result = self.text_filter.clean(ocr_result)
        extra_files.update(self.text_filter.write_artifacts(filter_result, output_dir))
        problem_text = filter_result.text.strip()
        notes.append(f"OCR engine: {ocr_result.engine}; confidence: {ocr_result.confidence:.2f}.")
        if filter_result.removed_lines:
            notes.append(f"Ignored {len(filter_result.removed_lines)} likely unrelated OCR line(s).")
        if not problem_text and self.llm.available and self.config.vision_model:
            try:
                problem_text = self.llm.image_to_text(working_image).strip()
                if problem_text:
                    notes.append("Problem text extracted with the configured vision model.")
            except Exception as exc:
                notes.append(f"Vision LLM extraction failed: {exc}")
        elif problem_text and self.llm.available:
            try:
                cleaned = self.llm.clean_problem_text(filter_result.raw_text or problem_text)
                if cleaned:
                    problem_text = cleaned
                    notes.append("Problem text cleaned by LLM before diagram generation.")
            except Exception as exc:
                notes.append(f"LLM text cleanup failed; using local filtered text: {exc}")

        if candidate and not force_generate:
            files = self.vision.recover_diagram(working_image, candidate, output_dir)
            files.update(extra_files)
            text_path = output_dir / "extracted_problem.txt"
            text_path.write_text(problem_text, encoding="utf-8")
            files["text"] = text_path
            augmentation = self.augmenter.augment(
                problem_text,
                files["clean_png"],
                output_dir,
            )
            if augmentation:
                files.update(augmentation.files)
                notes.append(augmentation.note)
                return PipelineResult(
                    mode="augmented",
                    output_dir=output_dir,
                    files=files,
                    confidence=candidate.confidence,
                    notes=notes,
                )
            notes.append("No diagram augmentation rule matched; returning recovered embedded diagram.")
            return PipelineResult(
                mode="recovered",
                output_dir=output_dir,
                files=files,
                confidence=candidate.confidence,
                notes=notes,
            )

        spec: DiagramSpec | None = None
        dsl_path: Path | None = None
        dsl_source: str | None = None
        dsl = self.dsl_parser.parse(problem_text)
        if dsl:
            spec = self.dsl_compiler.compile(dsl)
            if spec and spec.primitives:
                dsl_path = output_dir / "generated_dsl.json"
                dsl_path.write_text(json.dumps(dsl.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                dsl_source = dsl.source
                notes.append("Diagram spec compiled from local DSL parser.")
        if (spec is None or not spec.primitives) and problem_text and self.llm.available:
            try:
                dsl = self.llm.text_to_dsl(problem_text)
                if dsl:
                    spec = self.dsl_compiler.compile(dsl)
                    if spec and spec.primitives:
                        dsl_path = output_dir / "generated_dsl.json"
                        dsl_path.write_text(json.dumps(dsl.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                        dsl_source = dsl.source or "llm"
                        notes.append(f"Diagram spec compiled from LLM DSL using {self.config.text_model}.")
            except Exception as exc:
                notes.append(f"LLM DSL generation failed: {exc}")
        if problem_text and self.llm.available:
            if spec is None or not spec.primitives:
                try:
                    spec = self.llm.text_to_spec(problem_text)
                    if spec and spec.primitives:
                        notes.append(f"Diagram spec generated by LLM model {self.config.text_model}.")
                except Exception as exc:
                    notes.append(f"Text LLM diagram generation failed: {exc}")
        if spec is None or not spec.primitives:
            spec = rule_based_spec(problem_text)
            notes.append("Diagram spec generated by local rule-based parser.")

        png_path = output_dir / "generated_diagram.png"
        svg_path = output_dir / "generated_diagram.svg"
        spec_path = output_dir / "generated_spec.json"
        text_path = output_dir / "extracted_problem.txt"
        meta_path = output_dir / "generated_metadata.json"
        self.renderer.render_png(spec, png_path)
        self.renderer.render_svg(spec, svg_path)
        spec_path.write_text(json.dumps(spec.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        text_path.write_text(problem_text, encoding="utf-8")
        meta_path.write_text(
            json.dumps(
                {
                    "strategy": "ocr_dsl_llm_or_rules_to_drawing_spec",
                    "ocr_engine": ocr_result.engine,
                    "ocr_confidence": ocr_result.confidence,
                    "text_filter_reason": filter_result.reason,
                    "ignored_line_count": len(filter_result.removed_lines),
                    "dsl_used": dsl_path is not None,
                    "dsl_source": dsl_source,
                    "llm_enabled": self.llm.available,
                    "notes": notes,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return PipelineResult(
            mode="generated",
            output_dir=output_dir,
            files={
                **extra_files,
                "png": png_path,
                "svg": svg_path,
                "spec": spec_path,
                **({"dsl": dsl_path} if dsl_path else {}),
                "text": text_path,
                "metadata": meta_path,
            },
            confidence=max(0.35, ocr_result.confidence),
            notes=notes,
        )
