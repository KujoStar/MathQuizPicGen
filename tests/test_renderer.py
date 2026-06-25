from pathlib import Path

from PIL import Image

from mathquizpicgen.drawing import DiagramRenderer
from mathquizpicgen.schemas import DiagramSpec, Primitive


def test_renderer_keeps_lines_visible_under_nearby_text(tmp_path: Path) -> None:
    spec = DiagramSpec(
        width=240,
        height=160,
        primitives=[
            Primitive("line", {"xy": [20, 80, 220, 80], "stroke": "#111111", "width": 4}),
            Primitive("text", {"xy": [105, 58], "text": "12", "size": 28}),
        ],
    )
    output = tmp_path / "diagram.png"
    DiagramRenderer().render_png(spec, output)
    assert output.exists()
    assert output.stat().st_size > 0
    image = Image.open(output).convert("RGB")
    assert image.getpixel((120, 80)) == (17, 17, 17)
