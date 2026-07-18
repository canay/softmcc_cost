"""Crop near-white outer margins from manuscript PNG figures.

This is a presentation-only post-processing step. It does not alter result
values, plot elements, captions, or analysis files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def direct_bbox(image: Image.Image, threshold: int) -> tuple[int, int, int, int] | None:
    rgba = image.convert("RGBA")
    pixels = rgba.load()
    width, height = rgba.size
    left, top, right, bottom = width, height, -1, -1

    for y in range(height):
        for x in range(width):
            r, g, b, a = pixels[x, y]
            if a > 10 and min(r, g, b) < threshold:
                left = min(left, x)
                top = min(top, y)
                right = max(right, x)
                bottom = max(bottom, y)

    if right < left or bottom < top:
        return None
    return left, top, right + 1, bottom + 1


def crop_file(path: Path, threshold: int, pad: int) -> tuple[tuple[int, int], tuple[int, int], bool]:
    image = Image.open(path)
    original_size = image.size
    bbox = direct_bbox(image, threshold)
    if bbox is None:
        return original_size, original_size, False

    left, top, right, bottom = bbox
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(original_size[0], right + pad)
    bottom = min(original_size[1], bottom + pad)

    if (left, top, right, bottom) == (0, 0, original_size[0], original_size[1]):
        return original_size, original_size, False

    cropped = image.crop((left, top, right, bottom))
    cropped.save(path)
    return original_size, cropped.size, True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="PNG files or glob patterns to crop")
    parser.add_argument("--threshold", type=int, default=250)
    parser.add_argument("--pad", type=int, default=8)
    args = parser.parse_args()

    files: list[Path] = []
    for item in args.paths:
        matched = sorted(Path().glob(item))
        files.extend(matched if matched else [Path(item)])

    for path in files:
        before, after, changed = crop_file(path, args.threshold, args.pad)
        status = "cropped" if changed else "unchanged"
        print(f"{path}: {status}; {before[0]}x{before[1]} -> {after[0]}x{after[1]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
