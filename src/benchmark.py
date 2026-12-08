"""Sequential benchmark for Stage 1.

Measures the execution time of the sequential grayscale conversion for
different image sizes and batch sizes, repeating each measurement several
times and reporting the mean and standard deviation.

Examples
--------
    python -m src.benchmark --mode single --resolutions 2048 --runs 3
    python -m src.benchmark --mode single --resolutions 512 2048 4096 --runs 3
    python -m src.benchmark --mode batch --batch-sizes 10 50 100 --runs 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Dict, List

from .grayscale import convert_batch_sequential, convert_sequential
from .image_utils import generate_and_save, generate_image, list_image_files


# ---------------------------------------------------------------------------
# CPU information (Linux, Windows and macOS)
# ---------------------------------------------------------------------------

def _run(cmd: List[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def cpu_info() -> Dict[str, object]:
    """Collect CPU model, clock, core counts, RAM and software versions."""
    model, clock_mhz, physical, ram = "Unknown", "Unknown", "Unknown", "Unknown"
    system = platform.system()

    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                cores = set()
                phys_id = "0"
                for line in fh:
                    key, _, val = line.partition(":")
                    key, val = key.strip(), val.strip()
                    if key == "model name" and model == "Unknown":
                        model = val
                    elif key == "cpu MHz" and clock_mhz == "Unknown":
                        clock_mhz = val
                    elif key == "physical id":
                        phys_id = val
                    elif key == "core id":
                        cores.add((phys_id, val))
                if cores:
                    physical = len(cores)
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal"):
                        ram = f"{int(line.split()[1]) / 1024 ** 2:.1f} GB"
                        break
        except OSError:
            pass
    elif system == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
            clock_mhz = winreg.QueryValueEx(key, "~MHz")[0]
        except OSError:
            model = platform.processor() or "Unknown"
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum;"
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        parts = out.split()
        if len(parts) >= 2:
            physical = int(parts[0])
            ram = f"{int(parts[1]) / 1024 ** 3:.1f} GB"
    elif system == "Darwin":
        model = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Unknown"
        freq = _run(["sysctl", "-n", "hw.cpufrequency"])
        if freq.isdigit():
            clock_mhz = int(freq) // 1_000_000
        phys = _run(["sysctl", "-n", "hw.physicalcpu"])
        if phys.isdigit():
            physical = int(phys)
        mem = _run(["sysctl", "-n", "hw.memsize"])
        if mem.isdigit():
            ram = f"{int(mem) / 1024 ** 3:.1f} GB"

    return {
        "cpu_model": model,
        "cpu_clock_mhz": clock_mhz,
        "physical_cores": physical,
        "logical_cpus": os.cpu_count(),
        "total_ram": ram,
        "os_platform": platform.platform(),
        "python_version": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

def _time_call(func) -> float:
    """Time one call of ``func`` with time.perf_counter()."""
    start = time.perf_counter()
    func()
    return time.perf_counter() - start


def _stats(times: List[float]) -> Dict[str, float]:
    return {"mean": statistics.mean(times),
            "std": statistics.pstdev(times) if len(times) > 1 else 0.0}


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def benchmark_single(resolutions: List[int], runs: int) -> List[Dict[str, object]]:
    """Time the sequential conversion of one image per resolution."""
    rows = []
    for res in resolutions:
        img = generate_image(res, res, seed=42)
        times = [_time_call(lambda: convert_sequential(img)) for _ in range(runs)]
        s = _stats(times)
        rows.append({"resolution": f"{res}x{res}", "runs": runs,
                     "seq_mean_s": s["mean"], "seq_std_s": s["std"]})
        print(f"  single {res}x{res}: seq={s['mean']:.4f}s (std {s['std']:.4f}s, {runs} runs)")
    return rows


def benchmark_batch(batch_sizes: List[int], resolution: int, runs: int,
                    data_dir: str, output_dir: str) -> List[Dict[str, object]]:
    """Time the sequential load -> convert -> save loop over a batch of images."""
    size_dir = os.path.join(data_dir, f"{resolution}x{resolution}")
    out_dir = os.path.join(output_dir, "batch_gray_seq")
    rows = []
    for batch in batch_sizes:
        paths = list_image_files(size_dir) if os.path.isdir(size_dir) else []
        if len(paths) < batch:
            print(f"  generating {batch} images at {resolution}x{resolution} ...")
            generate_and_save([(resolution, resolution)], batch, data_dir, seed=42)
            paths = list_image_files(size_dir)
        paths = paths[:batch]
        times = [_time_call(lambda: convert_batch_sequential(paths, out_dir)) for _ in range(runs)]
        s = _stats(times)
        rows.append({"batch_size": batch, "resolution": f"{resolution}x{resolution}",
                     "runs": runs, "seq_mean_s": s["mean"], "seq_std_s": s["std"]})
        print(f"  batch {batch} x {resolution}x{resolution}: seq={s['mean']:.4f}s "
              f"(std {s['std']:.4f}s, {runs} runs)")
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: List[Dict[str, object]], xkey: str, xlabel: str, path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    xs = [str(r[xkey]) for r in rows]
    ys = [r["seq_mean_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(xs, ys, marker="o", color="#2a78d6")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Sequential time (s)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sequential grayscale benchmark (Stage 1).")
    p.add_argument("--mode", choices=["single", "batch", "both"], default="single")
    p.add_argument("--resolutions", type=int, nargs="+", default=[512, 2048, 4096])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[10, 50, 100])
    p.add_argument("--batch-resolution", type=int, default=2048)
    p.add_argument("--runs", type=int, default=3, help="Repetitions per configuration.")
    p.add_argument("--data-dir", default="data/")
    p.add_argument("--output-dir", default="results/")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    info = cpu_info()
    print(f"CPU   : {info['cpu_model']}")
    print(f"Cores : {info['physical_cores']} physical / {info['logical_cpus']} logical"
          f" @ {info['cpu_clock_mhz']} MHz")
    print(f"RAM   : {info['total_ram']} | Python {info['python_version']}")

    if args.mode in ("single", "both"):
        rows = benchmark_single(args.resolutions, args.runs)
        _write_csv(os.path.join(args.output_dir, "benchmark_single.csv"), rows)
        _plot(rows, "resolution", "Image resolution",
              os.path.join(args.output_dir, "sequential_single.png"))

    if args.mode in ("batch", "both"):
        rows = benchmark_batch(args.batch_sizes, args.batch_resolution, args.runs,
                               args.data_dir, args.output_dir)
        _write_csv(os.path.join(args.output_dir, "benchmark_batch.csv"), rows)
        _plot(rows, "batch_size", "Batch size (images)",
              os.path.join(args.output_dir, "sequential_batch.png"))

    with open(os.path.join(args.output_dir, "cpu_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)

    print(f"Results written to {os.path.abspath(args.output_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
