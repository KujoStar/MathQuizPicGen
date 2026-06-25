from pathlib import Path

from PIL import Image, ImageDraw

from mathquizpicgen.preprocess import PhotoPreprocessor


def test_preprocessor_writes_artifacts(tmp_path: Path) -> None:
    image_path = tmp_path / "question.png"
    image = Image.new("RGB", (640, 420), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((82, 52, 570, 362), fill="white", outline=(25, 25, 25), width=3)
    draw.line((210, 310, 430, 90, 548, 310, 210, 310), fill=(15, 15, 15), width=4)
    image.save(image_path)

    result = PhotoPreprocessor().run(image_path, tmp_path / "out")

    assert result.image_path.exists()
    assert result.metadata_path.exists()
    assert result.steps
