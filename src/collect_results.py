"""Combine the Stage 3 results of all group members.

Each member's results can be a ``stage3_<Name>.zip`` or the unzipped
``stage3_<Name>/`` folder (as uploaded to results_stage3/ on GitHub). Run:

    python -m src.collect_results --input results_stage3/ --output results_stage3/combined/

It writes
  * all_single.csv / all_batch.csv : every member's rows with CPU details;
  * machines.csv                   : one row per member (CPU, cores, RAM, OS);
  * best_speedup.csv               : best speed-up per member and case;
  * charts comparing the machines (speed-up of the 4096x4096 image and of the
    largest batch against the number of workers).
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys
import zipfile
from typing import Dict, List


def _read_zip(path: str) -> Dict[str, object]:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()

        def rows(name):
            if name not in names:
                return []
            text = z.read(name).decode("utf-8")
            return list(csv.DictReader(io.StringIO(text)))

        info = json.loads(z.read("cpu_info.json").decode("utf-8"))
        return {"info": info, "single": rows("stage3_single.csv"),
                "batch": rows("stage3_batch.csv")}


def _read_dir(path: str) -> Dict[str, object]:
    def rows(name):
        f = os.path.join(path, name)
        if not os.path.exists(f):
            return []
        with open(f, encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    with open(os.path.join(path, "cpu_info.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    return {"info": info, "single": rows("stage3_single.csv"),
            "batch": rows("stage3_batch.csv")}


def _write(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Combine members' Stage 3 results.")
    ap.add_argument("--input", required=True, help="Folder with stage3_* zips or folders.")
    ap.add_argument("--output", default="combined/")
    args = ap.parse_args(argv)
    os.makedirs(args.output, exist_ok=True)

    zips = sorted(p for p in glob.glob(os.path.join(args.input, "stage3_*"))
                  if p.endswith(".zip")
                  or os.path.exists(os.path.join(p, "cpu_info.json")))
    if not zips:
        print("No stage3_* results found.")
        return 1

    machines, all_single, all_batch, best = [], [], [], []
    for zp in zips:
        d = _read_zip(zp) if zp.endswith(".zip") else _read_dir(zp)
        info = d["info"]
        member = info.get("member", os.path.basename(zp))
        cpu = {"member": member, "cpu_model": info.get("cpu_model"),
               "physical_cores": info.get("physical_cores"),
               "logical_cpus": info.get("logical_cpus"),
               "total_ram": info.get("total_ram"), "os_platform": info.get("os_platform"),
               "python_version": info.get("python_version"),
               "start_method": info.get("start_method"),
               "all_outputs_match_sequential": info.get("all_outputs_match_sequential")}
        machines.append(cpu)
        for r in d["single"]:
            all_single.append({"member": member, "cpu_model": cpu["cpu_model"], **r})
        for r in d["batch"]:
            all_batch.append({"member": member, "cpu_model": cpu["cpu_model"], **r})

        groups: Dict[str, List[Dict[str, str]]] = {}
        for r in d["single"]:
            groups.setdefault(f"single {r['resolution']} {r['method']}", []).append(r)
        for r in d["batch"]:
            groups.setdefault(f"batch {r['batch_size']} images", []).append(r)
        for case, rows in groups.items():
            top = max(rows, key=lambda r: float(r["speedup"]))
            best.append({"member": member, "cpu_model": cpu["cpu_model"],
                         "logical_cpus": cpu["logical_cpus"], "case": case,
                         "best_workers": top["workers"], "best_speedup": top["speedup"],
                         "efficiency_at_best": top["efficiency"],
                         "seq_mean_s": top["seq_mean_s"], "par_mean_s": top["par_mean_s"]})

    _write(os.path.join(args.output, "machines.csv"), machines)
    _write(os.path.join(args.output, "all_single.csv"), all_single)
    _write(os.path.join(args.output, "all_batch.csv"), all_batch)
    _write(os.path.join(args.output, "best_speedup.csv"), best)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def chart(rows, title, path):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            by_member: Dict[str, List[Dict[str, str]]] = {}
            for r in rows:
                by_member.setdefault(r["member"], []).append(r)
            xs_all = sorted({int(r["workers"]) for r in rows})
            for m, rs in by_member.items():
                rs = sorted(rs, key=lambda r: int(r["workers"]))
                ax.plot([int(r["workers"]) for r in rs], [float(r["speedup"]) for r in rs],
                        marker="o", lw=1.2, label=m)
            ax.plot(xs_all, xs_all, ls="--", color="grey", label="ideal")
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs_all)
            ax.set_xticklabels([str(x) for x in xs_all])
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Worker processes")
            ax.set_ylabel("Speed-up")
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)

        res = max((r["resolution"] for r in all_single), default=None,
                  key=lambda s: int(s.split("x")[0]))
        for method in sorted({r["method"] for r in all_single}):
            rows = [r for r in all_single if r["resolution"] == res and r["method"] == method]
            chart(rows, f"One {res} image, row blocks ({method}), all machines",
                  os.path.join(args.output, f"machines_single_{method}.png"))
        if all_batch:
            big = max(int(r["batch_size"]) for r in all_batch)
            rows = [r for r in all_batch if int(r["batch_size"]) == big]
            chart(rows, f"Batch of {big} images, all machines",
                  os.path.join(args.output, "machines_batch.png"))
    except ImportError:
        pass

    print(f"Combined {len(zips)} members into {os.path.abspath(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
