"""Stage 3 benchmark: sequential vs parallel grayscale conversion.

One command runs everything and writes the results to one folder:

    python -m src.benchmark_parallel --name "Your Name"

It measures
  * one image at several sizes, split into row blocks
    (method "copy" = blocks copied through Pool.map,
     method "shm"  = blocks read and written in shared memory);
  * batches of images, one whole image per task;
for 1, 2, 4, 8 and 16 worker processes. Each case is repeated and reported as
mean and standard deviation. For every case it also checks that the parallel
output is exactly the same as the sequential output (pixel by pixel).

Derived measures (see the report):
  speed-up      S(p) = T_seq / T_par(p)
  efficiency    E(p) = S(p) / p
  Karp-Flatt e  e(p) = (1/S - 1/p) / (1 - 1/p)   (experimentally determined
                serial fraction; only defined for p > 1)
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import shutil
import statistics
import sys
import time
from typing import Dict, List

import numpy as np

from .benchmark import cpu_info
from .grayscale import convert_batch_sequential, convert_sequential
from .grayscale_parallel import convert_batch_parallel, convert_parallel
from .image_utils import generate_and_save, generate_image, list_image_files, load_image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _timed(func):
    """Run ``func`` once and return (seconds, result)."""
    start = time.perf_counter()
    result = func()
    return time.perf_counter() - start, result


def _stats(times: List[float]) -> Dict[str, float]:
    return {"mean": statistics.mean(times),
            "std": statistics.pstdev(times) if len(times) > 1 else 0.0}


def _derived(t_seq: float, t_par: float, p: int) -> Dict[str, object]:
    s = t_seq / t_par if t_par > 0 else float("nan")
    e = s / p
    kf = (1 / s - 1 / p) / (1 - 1 / p) if p > 1 else ""
    return {"speedup": round(s, 4), "efficiency": round(e, 4),
            "karp_flatt": round(kf, 4) if kf != "" else ""}


def _write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()) or "member"


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def bench_single(resolutions, workers_list, methods, runs, logical) -> tuple:
    """Sequential and row-block parallel timing for one image per size."""
    images, seq_rows, ref = {}, {}, {}
    print("\n[1/2] One image, row blocks")
    for res in resolutions:
        img = generate_image(res, res, seed=42)
        images[res] = img
        convert_sequential(img[:8])                      # warm-up, not timed
        times, out = [], None
        for _ in range(runs):
            t, out = _timed(lambda: convert_sequential(img))
            times.append(t)
        ref[res] = out
        seq_rows[res] = _stats(times)
        print(f"  {res}x{res}  sequential           {seq_rows[res]['mean']:8.3f} s")

    rows, startup = [], []
    for p in workers_list:
        t0 = time.perf_counter()
        with mp.Pool(processes=p) as pool:
            pool.map(abs, range(p))                      # make sure workers are up
            startup.append({"workers": p,
                            "pool_startup_s": round(time.perf_counter() - t0, 4)})
            for res in resolutions:
                img = images[res]
                for method in methods:
                    convert_parallel(img[:8], pool, p, method)   # warm-up, not timed
                    times, correct = [], True
                    for _ in range(runs):
                        t, out = _timed(lambda: convert_parallel(img, pool, p, method))
                        times.append(t)
                        correct = correct and bool(np.array_equal(out, ref[res]))
                    st = _stats(times)
                    row = {"resolution": f"{res}x{res}", "method": method, "workers": p,
                           "runs": runs, "seq_mean_s": round(seq_rows[res]["mean"], 6),
                           "seq_std_s": round(seq_rows[res]["std"], 6),
                           "par_mean_s": round(st["mean"], 6),
                           "par_std_s": round(st["std"], 6)}
                    row.update(_derived(seq_rows[res]["mean"], st["mean"], p))
                    row["same_as_sequential"] = correct
                    row["oversubscribed"] = p > logical
                    rows.append(row)
                    print(f"  {res}x{res}  {method:4s} p={p:<2d}  {st['mean']:8.3f} s"
                          f"  S={row['speedup']:5.2f}  E={row['efficiency']:4.2f}"
                          f"  {'OK' if correct else 'MISMATCH'}")
    return rows, startup


def bench_batch(batch_sizes, resolution, workers_list, runs, data_dir, work_dir) -> list:
    """Sequential and one-image-per-task parallel timing for batches."""
    print(f"\n[2/2] Batches of {resolution}x{resolution} images, one image per task")
    size_dir = os.path.join(data_dir, f"{resolution}x{resolution}")
    need = max(batch_sizes)
    have = list_image_files(size_dir) if os.path.isdir(size_dir) else []
    if len(have) < need:
        print(f"  generating {need} test images (only the first time) ...")
        generate_and_save([(resolution, resolution)], need, data_dir, seed=42)
    all_paths = list_image_files(size_dir)

    rows = []
    for batch in batch_sizes:
        paths = all_paths[:batch]
        seq_dir = os.path.join(work_dir, "seq")
        times = []
        for _ in range(runs):
            t, _ = _timed(lambda: convert_batch_sequential(paths, seq_dir))
            times.append(t)
        seq = _stats(times)
        print(f"  batch {batch:<3d} sequential           {seq['mean']:8.3f} s")
        ref = {os.path.basename(f): load_image_gray(os.path.join(seq_dir, f))
               for f in os.listdir(seq_dir)}

        for p in workers_list:
            par_dir = os.path.join(work_dir, f"par_{p}")
            with mp.Pool(processes=p) as pool:
                pool.map(abs, range(p))
                times = []
                for _ in range(runs):
                    t, outs = _timed(lambda: convert_batch_parallel(paths, par_dir, pool))
                    times.append(t)
            correct = all(np.array_equal(load_image_gray(o), ref[os.path.basename(o)])
                          for o in outs)
            st = _stats(times)
            row = {"batch_size": batch, "resolution": f"{resolution}x{resolution}",
                   "workers": p, "runs": runs,
                   "seq_mean_s": round(seq["mean"], 6), "seq_std_s": round(seq["std"], 6),
                   "par_mean_s": round(st["mean"], 6), "par_std_s": round(st["std"], 6)}
            row.update(_derived(seq["mean"], st["mean"], p))
            row["same_as_sequential"] = correct
            rows.append(row)
            print(f"  batch {batch:<3d} p={p:<2d}               {st['mean']:8.3f} s"
                  f"  S={row['speedup']:5.2f}  E={row['efficiency']:4.2f}"
                  f"  {'OK' if correct else 'MISMATCH'}")
    return rows


def load_image_gray(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _charts(single_rows, batch_rows, workers_list, out_dir) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colors = ["#2a78d6", "#e07b39", "#3a9a5b", "#8e5bb5"]

    def speedup_chart(groups, title, path):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for i, (label, rows) in enumerate(groups.items()):
            xs = [r["workers"] for r in rows]
            axes[0].plot(xs, [r["speedup"] for r in rows], marker="o",
                         color=colors[i % 4], label=label)
            axes[1].plot(xs, [r["efficiency"] for r in rows], marker="o",
                         color=colors[i % 4], label=label)
        axes[0].plot(workers_list, workers_list, ls="--", color="grey", label="ideal")
        axes[0].set_ylabel("Speed-up")
        axes[0].set_ylim(bottom=0)
        axes[1].axhline(1.0, ls="--", color="grey")
        axes[1].set_ylim(0, max(1.1, axes[1].get_ylim()[1]))
        axes[1].set_ylabel("Efficiency")
        for ax in axes:
            ax.set_xscale("log", base=2)
            ax.set_xticks(workers_list)
            ax.set_xticklabels([str(w) for w in workers_list])
            ax.set_xlabel("Worker processes")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    for method in sorted({r["method"] for r in single_rows}):
        groups = {}
        for r in single_rows:
            if r["method"] == method:
                groups.setdefault(r["resolution"], []).append(r)
        speedup_chart(groups, f"One image, row blocks ({method})",
                      os.path.join(out_dir, f"speedup_single_{method}.png"))
    if batch_rows:
        groups = {}
        for r in batch_rows:
            groups.setdefault(f"{r['batch_size']} images", []).append(r)
        speedup_chart(groups, "Batch, one image per task",
                      os.path.join(out_dir, "speedup_batch.png"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3: sequential vs parallel benchmark.")
    p.add_argument("--name", required=True, help="Your name, used for the results folder.")
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--resolutions", type=int, nargs="+", default=[512, 2048, 4096])
    p.add_argument("--methods", nargs="+", choices=["copy", "shm"], default=["copy", "shm"])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[10, 30])
    p.add_argument("--batch-resolution", type=int, default=2048)
    p.add_argument("--runs", type=int, default=3, help="Repetitions for one image.")
    p.add_argument("--batch-runs", type=int, default=2, help="Repetitions for batches.")
    p.add_argument("--skip-batch", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="Short test: sizes 512 and 2048, batch of 10, fewer runs.")
    p.add_argument("--data-dir", default="data/")
    p.add_argument("--output-dir", default="results_stage3/")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.quick:
        args.resolutions, args.batch_sizes = [512, 2048], [10]
        args.runs, args.batch_runs = 2, 1

    name = _safe_name(args.name)
    out_dir = os.path.join(args.output_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    work_dir = os.path.join(args.data_dir, "_batch_out")

    info = cpu_info()
    info["member"] = args.name
    print(f"Member: {args.name}")
    print(f"CPU   : {info['cpu_model']}")
    print(f"Cores : {info['physical_cores']} physical / {info['logical_cpus']} logical")
    print(f"RAM   : {info['total_ram']} | Python {info['python_version']}"
          f" | start method: {mp.get_start_method()}")
    logical = info["logical_cpus"] or 1

    t_all = time.perf_counter()
    single_rows, startup = bench_single(args.resolutions, args.workers, args.methods,
                                        args.runs, logical)
    batch_rows = []
    if not args.skip_batch:
        batch_rows = bench_batch(args.batch_sizes, args.batch_resolution, args.workers,
                                 args.batch_runs, args.data_dir, work_dir)
        shutil.rmtree(work_dir, ignore_errors=True)

    _write_csv(os.path.join(out_dir, "stage3_single.csv"), single_rows)
    _write_csv(os.path.join(out_dir, "stage3_batch.csv"), batch_rows)
    _write_csv(os.path.join(out_dir, "pool_startup.csv"), startup)
    info["start_method"] = mp.get_start_method()
    info["total_benchmark_s"] = round(time.perf_counter() - t_all, 1)
    info["all_outputs_match_sequential"] = all(
        r["same_as_sequential"] for r in single_rows + batch_rows)
    with open(os.path.join(out_dir, "cpu_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    _charts(single_rows, batch_rows, args.workers, out_dir)

    zip_path = shutil.make_archive(os.path.join(args.output_dir, f"stage3_{name}"),
                                   "zip", out_dir)
    print(f"\nAll parallel outputs identical to sequential: "
          f"{info['all_outputs_match_sequential']}")
    print(f"Total time: {info['total_benchmark_s']} s")
    print(f"Send this file to the group leader: {os.path.abspath(zip_path)}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
