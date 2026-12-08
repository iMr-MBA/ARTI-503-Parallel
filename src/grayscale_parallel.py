"""Parallel grayscale conversion (Stage 3).

Two ways of splitting the work over worker processes are provided:

1. Row blocks of one image (data parallelism). The image is cut into one
   horizontal block of rows per worker. Every worker runs the same
   ``convert_sequential`` function from Stage 1 on its own block, so the
   output is identical to the sequential version.

   * ``method="copy"``: each block is sent to its worker through Pool.map
     (pickled and copied), and the grey blocks are sent back and stacked.
   * ``method="shm"``: the RGB image and the output image live in
     ``multiprocessing.shared_memory``. Workers only receive the block's row
     range and write their rows straight into the shared output, so no pixel
     data is copied between processes.

2. Whole images of a batch (task parallelism). Each worker loads, converts
   and saves complete images, one image per task.

No two workers ever write to the same output row, so no locks are needed.
Functions that run inside workers are defined at module level so that they
also work with the "spawn" start method used on Windows and macOS.
"""

from __future__ import annotations

import os
from multiprocessing import shared_memory
from multiprocessing.pool import Pool
from typing import List, Tuple

import numpy as np

from . import image_utils
from .grayscale import convert_sequential


# ---------------------------------------------------------------------------
# Splitting the rows
# ---------------------------------------------------------------------------

def row_ranges(height: int, parts: int) -> List[Tuple[int, int]]:
    """Split ``height`` rows into ``parts`` contiguous (start, end) ranges.

    The first ``height % parts`` blocks get one extra row, so block sizes
    differ by at most one row.
    """
    parts = max(1, min(parts, height))
    base, extra = divmod(height, parts)
    ranges, start = [], 0
    for i in range(parts):
        end = start + base + (1 if i < extra else 0)
        ranges.append((start, end))
        start = end
    return ranges


# ---------------------------------------------------------------------------
# Method 1: copy blocks through Pool.map
# ---------------------------------------------------------------------------

def _convert_block(block: np.ndarray) -> np.ndarray:
    """Worker: convert one block of rows (same code as the sequential version)."""
    return convert_sequential(block)


def convert_parallel_copy(img: np.ndarray, pool: Pool, workers: int) -> np.ndarray:
    """Row-block conversion where blocks are copied to and from the workers."""
    blocks = [img[s:e] for s, e in row_ranges(img.shape[0], workers)]
    gray_blocks = pool.map(_convert_block, blocks, chunksize=1)
    return np.vstack(gray_blocks)


# ---------------------------------------------------------------------------
# Method 2: shared memory
# ---------------------------------------------------------------------------

def _attach(name: str) -> shared_memory.SharedMemory:
    """Attach to an existing shared block without registering it in this worker.

    Only the main process, which created the block, should free it.
    Python 3.13+ has ``track=False`` for this. On older versions the
    registration call is switched off while attaching, so the resource
    tracker never sees the worker's handle (this avoids KeyError noise on
    macOS and Linux with Python 3.10-3.12).
    """
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:
        from multiprocessing import resource_tracker
        original = resource_tracker.register
        resource_tracker.register = lambda *args, **kwargs: None
        try:
            return shared_memory.SharedMemory(name=name)
        finally:
            resource_tracker.register = original


def _convert_block_shm(task: Tuple[str, str, Tuple[int, int, int], int, int]) -> int:
    """Worker: attach to the shared images and convert rows ``start:end``."""
    in_name, out_name, shape, start, end = task
    shm_in = _attach(in_name)
    shm_out = _attach(out_name)
    try:
        rgb = np.ndarray(shape, dtype=np.uint8, buffer=shm_in.buf)
        gray = np.ndarray(shape[:2], dtype=np.uint8, buffer=shm_out.buf)
        gray[start:end] = convert_sequential(rgb[start:end])
        del rgb, gray                      # release the views before closing
    finally:
        shm_in.close()
        shm_out.close()
    return end - start


def convert_parallel_shm(img: np.ndarray, pool: Pool, workers: int) -> np.ndarray:
    """Row-block conversion where workers read and write shared memory."""
    h, w = img.shape[0], img.shape[1]
    shm_in = shared_memory.SharedMemory(create=True, size=img.nbytes)
    shm_out = shared_memory.SharedMemory(create=True, size=h * w)
    try:
        rgb = np.ndarray(img.shape, dtype=np.uint8, buffer=shm_in.buf)
        rgb[:] = img                       # one copy into shared memory
        tasks = [(shm_in.name, shm_out.name, img.shape, s, e)
                 for s, e in row_ranges(h, workers)]
        pool.map(_convert_block_shm, tasks, chunksize=1)
        gray = np.ndarray((h, w), dtype=np.uint8, buffer=shm_out.buf).copy()
        del rgb
        return gray
    finally:
        shm_in.close()
        shm_in.unlink()
        shm_out.close()
        shm_out.unlink()


def convert_parallel(img: np.ndarray, pool: Pool, workers: int,
                     method: str = "copy") -> np.ndarray:
    """Convert one image with ``workers`` processes using ``method``."""
    if method == "copy":
        return convert_parallel_copy(img, pool, workers)
    if method == "shm":
        return convert_parallel_shm(img, pool, workers)
    raise ValueError(f"unknown method: {method}")


# ---------------------------------------------------------------------------
# Batch: one image per task
# ---------------------------------------------------------------------------

def _process_one(task: Tuple[str, str]) -> str:
    """Worker: load, convert and save one image."""
    path, out_dir = task
    img = image_utils.load_image(path)
    gray = convert_sequential(img)
    out_path = os.path.join(out_dir, "gray_" + os.path.basename(path))
    image_utils.save_gray_image(out_path, gray)
    return out_path


def convert_batch_parallel(paths: List[str], out_dir: str, pool: Pool) -> List[str]:
    """Process a batch with one whole image per task (dynamic hand-out)."""
    os.makedirs(out_dir, exist_ok=True)
    return pool.map(_process_one, [(p, out_dir) for p in paths], chunksize=1)
