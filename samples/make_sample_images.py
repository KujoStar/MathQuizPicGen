from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]


def font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def make_with_diagram(path: Path) -> None:
    image = Image.new("RGB", (1000, 720), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 55), "Example: In triangle ABC, find angle C.", fill="#111111", font=font(34))
    points = [(505, 190), (290, 560), (750, 560)]
    draw.line(points + [points[0]], fill="#111111", width=5)
    draw.text((488, 142), "A", fill="#111111", font=font(34))
    draw.text((250, 555), "B", fill="#111111", font=font(34))
    draw.text((766, 555), "C", fill="#111111", font=font(34))
    draw.text((370, 344), "8", fill="#111111", font=font(30))
    draw.text((612, 344), "8", fill="#111111", font=font(30))
    image.save(path)


def make_text_only(path: Path) -> None:
    image = Image.new("RGB", (1000, 520), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 70), "Draw a rectangle ABCD with length 12 and width 5.", fill="#111111", font=font(38))
    draw.text((70, 150), "Then find its perimeter.", fill="#111111", font=font(38))
    image.save(path)


def make_text_with_noise(path: Path) -> None:
    image = Image.new("RGB", (1000, 680), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 42), "Math worksheet  Page 12   Name: ______", fill="#777777", font=font(28))
    draw.text((70, 128), "Draw a rectangle ABCD with length 12 and width 5.", fill="#111111", font=font(38))
    draw.text((70, 208), "Then find its perimeter.", fill="#111111", font=font(38))
    draw.text((70, 500), "Answer: 34    Scan with CamScanner", fill="#888888", font=font(28))
    draw.text((70, 556), "www.example.com  For reference only", fill="#999999", font=font(24))
    image.save(path)


def make_cut_rectangle_with_diagram(path: Path) -> None:
    image = Image.new("RGB", (1100, 620), (248, 248, 248))
    draw = ImageDraw.Draw(image)
    draw.text((55, 40), "A rectangle is 4.2 cm long and 2.4 cm wide.", fill="#111111", font=font(34))
    draw.text((55, 105), "Cut it into 1 cm squares. Draw first, then calculate.", fill="#111111", font=font(34))
    rect = (505, 205, 870, 350)
    draw.rectangle(rect, outline="#111111", width=3)
    draw.text((632, 365), "4.2 cm", fill="#111111", font=font(28))
    draw.text((885, 262), "2.4 cm", fill="#111111", font=font(28))
    image.save(path)


def make_photo_like(source_path: Path, path: Path) -> None:
    source = cv2.imread(str(source_path))
    height, width = source.shape[:2]
    canvas = np.full((900, 1250, 3), 226, dtype=np.uint8)
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    dst = np.float32([[165, 82], [1065, 150], [1000, 792], [235, 735]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(source, matrix, (canvas.shape[1], canvas.shape[0]), borderValue=(226, 226, 226))
    mask = cv2.warpPerspective(np.full((height, width), 255, dtype=np.uint8), matrix, (canvas.shape[1], canvas.shape[0]))
    canvas[mask > 0] = warped[mask > 0]
    yy, xx = np.indices(canvas.shape[:2])
    shadow = 0.72 + 0.28 * ((xx + yy) / (canvas.shape[0] + canvas.shape[1]))
    canvas = np.clip(canvas.astype(np.float32) * shadow[..., None], 0, 255).astype(np.uint8)
    noise = np.random.default_rng(7).normal(0, 3.5, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.35)
    cv2.imwrite(str(path), canvas)


if __name__ == "__main__":
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    make_with_diagram(out / "sample_with_diagram.png")
    make_text_only(out / "sample_text_only.png")
    make_text_with_noise(out / "sample_text_with_noise.png")
    make_cut_rectangle_with_diagram(out / "sample_cut_rectangle_with_diagram.png")
    make_photo_like(out / "sample_with_diagram.png", out / "sample_photo_with_diagram.png")
    print(out)
