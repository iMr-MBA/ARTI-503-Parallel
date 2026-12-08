"""Identify the most time-consuming parts of the sequential conversion.

1. Runs cProfile on one image.
2. Times each stage of convert_sequential separately (mean of several runs),
   because cProfile adds overhead to every Python function call.

It also times the three steps of the batch workflow (load, convert, save).

Usage:
    python -m src.profile_sequential --resolution 2048 --runs 3
"""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import tempfile
import pstats
import statistics
import time

import numpy as np

from .benchmark import cpu_info
from .grayscale import _gray_value, convert_sequential
from .image_utils import generate_and_save, generate_image, load_image, save_gray_image


def stage_times(img: np.ndarray):
    h, w = img.shape[0], img.shape[1]
    t0 = time.perf_counter()
    pixels = img.tolist()
    t1 = time.perf_counter()
    # loop + unpacking only
    for y in range(h):
        row = pixels[y]
        for x in range(w):
            r, g, b = row[x]
    t2 = time.perf_counter()
    # loop + unpacking + kernel
    for y in range(h):
        row = pixels[y]
        for x in range(w):
            r, g, b = row[x]
            _gray_value(r, g, b)
    t3 = time.perf_counter()
    # full loop (loop + kernel + store)
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):
        row = pixels[y]
        out_row = out[y]
        for x in range(w):
            r, g, b = row[x]
            out_row[x] = _gray_value(r, g, b)
    t4 = time.perf_counter()
    loop, calc, full = t2 - t1, t3 - t2, t4 - t3
    return {"tolist": t1 - t0, "loop_and_unpack": loop,
            "gray_kernel": calc - loop, "store_result": full - calc}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--resolution", type=int, default=2048)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--batch-images", type=int, default=5,
                   help="Images used for the batch step timing (default: 5).")
    args = p.parse_args(argv)

    info = cpu_info()
    print(f"CPU   : {info['cpu_model']}")
    print(f"Cores : {info['physical_cores']} physical / {info['logical_cpus']} logical"
          f" @ {info['cpu_clock_mhz']} MHz")
    print(f"RAM   : {info['total_ram']} | Python {info['python_version']}\n")

    img = generate_image(args.resolution, args.resolution, seed=42)

    prof = cProfile.Profile()
    prof.enable()
    convert_sequential(img)
    prof.disable()
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(6)
    print(s.getvalue())

    runs = [stage_times(img) for _ in range(args.runs)]
    means = {k: statistics.mean(r[k] for r in runs) for k in runs[0]}
    total = sum(means.values())
    print(f"Stage breakdown ({args.resolution}x{args.resolution}, mean of {args.runs} runs):")
    for k, v in sorted(means.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<16} {v:8.4f} s  {100 * v / total:5.1f} %")

    # Batch workflow: load -> convert -> save, per image
    with tempfile.TemporaryDirectory() as tmp:
        paths = generate_and_save([(args.resolution, args.resolution)], args.batch_images, tmp, seed=42)
        load_t, conv_t, save_t = [], [], []
        for path in paths:
            t0 = time.perf_counter()
            img2 = load_image(path)
            t1 = time.perf_counter()
            gray = convert_sequential(img2)
            t2 = time.perf_counter()
            save_gray_image(os.path.join(tmp, "gray_out.png"), gray)
            t3 = time.perf_counter()
            load_t.append(t1 - t0); conv_t.append(t2 - t1); save_t.append(t3 - t2)
    steps = {"load": statistics.mean(load_t), "convert": statistics.mean(conv_t),
             "save": statistics.mean(save_t)}
    total = sum(steps.values())
    print(f"\nBatch steps per image ({args.batch_images} images, {args.resolution}x{args.resolution}):")
    for k, v in steps.items():
        print(f"  {k:<16} {v:8.4f} s  {100 * v / total:5.1f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
