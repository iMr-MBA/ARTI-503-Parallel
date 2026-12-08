# ARTI 503: Parallel Grayscale Conversion for Large-Scale Image Batches

ARTI 503 Parallel Architecture and Programming, Term 1 2026/2027 (Dr Yasir Alguwaifli)
College of Computer Science and Information Technology, Imam Abdulrahman Bin Faisal University
Group G1, Section 9MS02: Mohammed Abdullah Alkhalifah (leader), Abdulaziz Balobaid,
Abdulsalam Alessa, Ali Alhashem, Ali Alzayer, Hassan Al-Dhamen, Hassan AlShaqran,
Mahdy Alabdulbaqi, Mohammed Almuallem, Mohammed Alqaffas, Saeid Alshomali

Each pixel is converted with the ITU-R BT.601 formula `Gray = 0.299 R + 0.587 G + 0.114 B`.

* **Stage 1**: sequential baseline, an explicit nested Python loop over all pixels.
* **Stage 3**: parallel version with Python `multiprocessing`, built on the same
  per-pixel function, so the parallel output is identical to the sequential one.

## Files

| File | Purpose |
| --- | --- |
| `src/grayscale.py` | Stage 1 sequential conversion (`convert_sequential`, `convert_batch_sequential`) |
| `src/grayscale_parallel.py` | Stage 3 parallel conversion: row blocks (`copy` and `shm`) and one image per task for batches |
| `src/benchmark_parallel.py` | Stage 3 benchmark: sequential vs parallel, speed-up, efficiency, Karp-Flatt, correctness check |
| `src/collect_results.py` | Combines the results of all members into tables and charts |
| `src/benchmark.py` | Stage 1 sequential benchmark and CPU information |
| `src/profile_sequential.py` | Stage 1 profiling of the most time-consuming parts |
| `src/image_utils.py` | Generate (seeded), load and save images |

## How the parallel version works

1. **One image, row blocks (data parallelism).** The image is split into one block of
   rows per worker (`row_ranges`). Every worker runs `convert_sequential` on its block.
   * `copy`: blocks are sent to the workers with `Pool.map` and the grey blocks are
     sent back and stacked.
   * `shm`: the RGB image and the output live in `multiprocessing.shared_memory`;
     workers get only their row range and write their rows directly into the output.
2. **Batches (task parallelism).** Each worker loads, converts and saves whole images,
   one image per task (`chunksize=1`).

No two workers write the same output row, so no locks are needed.

## Stage 3: what every member runs

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m src.benchmark_parallel --name "Your Name"
```

This tests 1, 2, 4, 8 and 16 worker processes on one image (512, 2048, 4096) and on
batches of 10 and 30 images (2048×2048). It takes about 10–20 minutes. At the end it
prints the path of `results_stage3/stage3_<Your_Name>.zip`. Unzip it and upload the
folder into `results_stage3/` in this repository (Add file > Upload files).

If your computer is slow, run a short version instead:

```bash
python -m src.benchmark_parallel --name "Your Name" --quick
```

Keep the laptop plugged in and close other programs while it runs.

### Output (inside the zip)

| File | Contents |
| --- | --- |
| `stage3_single.csv` | One image: sequential and parallel time (mean, std), speed-up, efficiency, Karp-Flatt serial fraction, `same_as_sequential` |
| `stage3_batch.csv` | Batches: the same columns |
| `pool_startup.csv` | Time to start the worker pool for each worker count |
| `cpu_info.json` | CPU model, cores, RAM, OS, Python version, start method |
| `speedup_*.png` | Speed-up and efficiency charts |

## Combine everyone's results

```bash
python -m src.collect_results --input results_stage3/ --output results_stage3/combined/
```

## Stage 1 commands (sequential only)

```bash
python -m src.benchmark --mode single --resolutions 512 2048 4096 --runs 3
python -m src.benchmark --mode batch --batch-sizes 10 50 100 --runs 3
python -m src.profile_sequential --resolution 2048 --runs 3
```

## External libraries

NumPy (arrays), Pillow (image files) and matplotlib (charts). The grayscale logic, the
parallel version and the benchmark code were written by the group.
