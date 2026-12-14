#!/usr/bin/env python3
"""Write the image set the real-pack vision checks use.

Two drawn images large enough to give the tower and M-RoPE real work
(``photo.png``, 640 x 480: 300 rows; ``chart.png``, 800 x 500: 400 rows), and
three of mtplx-vision's decode fixtures (a 40 x 30 PNG, an EXIF-rotated JPEG
and a CMYK JPEG). Pillow draws the same bytes on every run of one Pillow
version; ``--out`` gets a ``sha256.txt`` to record which bytes were used.

    PYTHONPATH=$PWD python rust/tools/vision/make_image_set.py --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

FIXTURES = Path(__file__).resolve().parents[2] / "crates/mtplx-vision/tests/fixtures/decode"
COPIED = ("rgb.png", "orient6.jpg", "cmyk.jpg")


def photo() -> Image.Image:
    image = Image.new("RGB", (640, 480))
    draw = ImageDraw.Draw(image)
    for y in range(300):
        draw.line([(0, y), (639, y)], fill=(90 + y // 4, 150 + y // 6, 235))
    draw.ellipse([500, 40, 580, 120], fill=(255, 210, 60))
    draw.polygon([(0, 300), (200, 250), (420, 290), (639, 240), (639, 479), (0, 479)], fill=(70, 150, 60))
    draw.rectangle([150, 230, 330, 380], fill=(190, 50, 40))
    draw.polygon([(135, 235), (240, 160), (345, 235)], fill=(110, 60, 40))
    draw.rectangle([220, 310, 260, 380], fill=(80, 50, 30))
    draw.rectangle([170, 260, 205, 295], fill=(200, 230, 250))
    draw.rectangle([275, 260, 310, 295], fill=(200, 230, 250))
    draw.rectangle([450, 260, 470, 380], fill=(100, 70, 40))
    draw.ellipse([410, 180, 510, 290], fill=(40, 120, 50))
    draw.text((20, 440), "MTPLX house, 2026", fill=(255, 255, 255))
    return image


def chart() -> Image.Image:
    image = Image.new("RGB", (800, 500), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.line([(80, 440), (760, 440)], fill=(0, 0, 0), width=2)
    draw.line([(80, 60), (80, 440)], fill=(0, 0, 0), width=2)
    values = [("Q1", 120, (66, 133, 244)), ("Q2", 260, (219, 68, 55)),
              ("Q3", 190, (244, 180, 0)), ("Q4", 330, (15, 157, 88))]
    for i, (label, value, color) in enumerate(values):
        x = 140 + i * 160
        draw.rectangle([x, 440 - value, x + 90, 440], fill=color)
        draw.text((x + 35, 450), label, fill=(0, 0, 0))
        draw.text((x + 30, 425 - value), str(value), fill=(0, 0, 0))
    draw.text((320, 20), "Sales by quarter", fill=(0, 0, 0))
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    photo().save(args.out / "photo.png", optimize=False)
    chart().save(args.out / "chart.png", optimize=False)
    for name in COPIED:
        shutil.copyfile(FIXTURES / name, args.out / name)
    lines = []
    for path in sorted(args.out.iterdir()):
        if path.suffix in (".png", ".jpg"):
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (args.out / "sha256.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
