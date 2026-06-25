from pathlib import Path

from PIL import Image, ImageDraw

from mathquizpicgen.augmentation import DiagramAugmenter
from mathquizpicgen.augmentation import _parse_square_cut_task


def test_square_cut_augmentation_writes_grid(tmp_path: Path) -> None:
    image_path = tmp_path / "rect.png"
    image = Image.new("RGB", (520, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((80, 70, 440, 210), outline="#111111", width=4)
    image.save(image_path)

    result = DiagramAugmenter().augment(
        "A rectangle is 4.2 cm long and 2.4 cm wide. Cut it into 1 cm squares.",
        image_path,
        tmp_path,
    )

    assert result is not None
    assert result.files["augmented_png"].exists()
    assert result.files["augmentation_metadata"].exists()


def test_square_cut_parser_ignores_duplicate_diagram_labels() -> None:
    task = _parse_square_cut_task(
        "\n".join(
            [
                "A rectangle is 4.2 cm long and 2.4 cm wide.",
                "Cut it into 1 cm squares.",
                "2.4cm",
                "4.2cm",
            ]
        )
    )

    assert task is not None
    assert task.columns == 4
    assert task.rows == 2
    assert task.count == 8


def test_square_cut_parser_handles_chinese_problem_text() -> None:
    task = _parse_square_cut_task(
        "5. 下面是一个长为4.2厘米，宽为2.4厘米的长方形纸板，"
        "如果将它剪成边长为1厘米的小正方形整块纸板，最多能剪多少个？"
    )

    assert task is not None
    assert task.columns == 4
    assert task.rows == 2
    assert task.count == 8
