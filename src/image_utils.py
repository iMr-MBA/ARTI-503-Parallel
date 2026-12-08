"""Image generation, loading, and saving utilities.

Only depends on the standard library, NumPy, and Pillow.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PIL import Image

# Supported image file extensions for batch discovery.
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def generate_image(width: int, height: int, seed: Optional[int] = None) -> np.ndarray:
    """Return a random uint8 ``(H, W, 3)`` RGB image.

    If ``seed`` is provided a fresh ``numpy.random.default_rng(seed)`` is used so
    that calls are reproducible; otherwise the global random state is used.
    """
    rng = np.random.default_rng(seed) if seed is not None else np.random
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def generate_and_save(
    sizes: list[tuple[int, int]],
    count_per_size: int,
    out_dir: str,
    seed: int = 42,
) -> list[str]:
    """Generate and save ``count_per_size`` images for each ``(w, h)`` size.

    Images are saved as ``out_dir/{w}x{h}/img_{w}x{h}_{i:03d}.png`` with the
    size subfolder created as needed. Returns the sorted list of absolute paths.
    """
    rng = np.random.default_rng(seed)
    paths: list[str] = []

    for width, height in sizes:
        subdir = os.path.join(out_dir, f"{width}x{height}")
        os.makedirs(subdir, exist_ok=True)
        for i in range(count_per_size):
            img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            name = f"img_{width}x{height}_{i:03d}.png"
            path = os.path.join(subdir, name)
            Image.fromarray(img, mode="RGB").save(path)
            paths.append(os.path.abspath(path))

    return sorted(paths)


def load_image(path: str) -> np.ndarray:
    """Load an image as a uint8 ``(H, W, 3)`` RGB NumPy array.

    Grayscale (``L``) and ``RGBA`` images are converted to RGB so callers always
    receive a three-channel array.
    """
    with Image.open(path) as im:
        if im.mode not in ("RGB",):
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def save_gray_image(path: str, gray: np.ndarray) -> None:
    """Save a ``(H, W)`` uint8 array as a grayscale (``L``) PNG."""
    Image.fromarray(gray.astype(np.uint8, copy=False), mode="L").save(path)


def list_image_files(directory: str) -> list[str]:
    """Return sorted absolute paths of supported image files in ``directory``.

    Only files directly inside ``directory`` (non-recursive) with a ``.png``,
    ``.jpg``, ``.jpeg``, or ``.bmp`` extension are returned.
    """
    paths: list[str] = []
    for entry in sorted(os.listdir(directory)):
        full = os.path.join(directory, entry)
        if os.path.isfile(full) and entry.lower().endswith(_IMAGE_EXTENSIONS):
            paths.append(os.path.abspath(full))
    return paths
