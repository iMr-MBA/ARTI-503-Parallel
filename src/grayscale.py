"""Sequential grayscale conversion (Stage 1 baseline).

The conversion is written as an explicit nested Python loop over every pixel so
that it represents genuine sequential work. Each output pixel uses the
ITU-R BT.601 luma formula:  Gray = 0.299 R + 0.587 G + 0.114 B
"""

from __future__ import annotations

import os

import numpy as np

from . import image_utils

# ITU-R BT.601 luma coefficients.
WEIGHT_R = 0.299
WEIGHT_G = 0.587
WEIGHT_B = 0.114


def _gray_value(r: int, g: int, b: int) -> int:
    """Compute the weighted grayscale value for one pixel."""
    value = int(WEIGHT_R * r + WEIGHT_G * g + WEIGHT_B * b + 0.5)
    if value < 0:
        return 0
    if value > 255:
        return 255
    return value


def convert_sequential(img: np.ndarray) -> np.ndarray:
    """Convert a ``(H, W, 3)`` uint8 RGB image to a ``(H, W)`` uint8 grayscale image."""
    h, w = img.shape[0], img.shape[1]
    out = np.empty((h, w), dtype=np.uint8)
    pixels = img.tolist()                      # NumPy array -> Python lists
    for y in range(h):                         # loop over rows
        row = pixels[y]
        out_row = out[y]
        for x in range(w):                     # loop over columns
            r, g, b = row[x]
            out_row[x] = _gray_value(r, g, b)
    return out


def convert_batch_sequential(paths: list[str], out_dir: str) -> list[str]:
    """Load, convert and save each image one after another."""
    os.makedirs(out_dir, exist_ok=True)
    output_paths: list[str] = []
    for path in paths:
        img = image_utils.load_image(path)
        gray = convert_sequential(img)
        out_path = os.path.join(out_dir, "gray_" + os.path.basename(path))
        image_utils.save_gray_image(out_path, gray)
        output_paths.append(out_path)
    return output_paths
