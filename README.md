# ARTI 503: Parallel Grayscale Conversion for Large-Scale Image Batches

> This repository is coursework for ARTI 503 at Imam Abdulrahman Bin Faisal University (Section 9MS2, Group G1). You may read it and learn from it, but please do not submit it as your own work.

| | |
|---|---|
| **Course** | ARTI 503 Parallel Architecture and Programming |
| **Section** | 9MS2 |
| **Group** | G1 |
| **Instructor** | Dr Yasir Alguwaifli |
| **Term** | Term 1, 2026/2027 |
| **College** | College of Computer Science and Information Technology, Imam Abdulrahman Bin Faisal University |

### G1 members

| # | Name | ID |
|---|---|---|
| 1 | Mohammed Abdullah Alkhalifah (Leader) | 2230006323 |
| 2 | Abdulaziz Balobaid | 2240040089 |
| 3 | Abdulsalam Alessa | 2230003739 |
| 4 | Ali Alhashem | 2230007074 |
| 5 | Ali Alzayer | 2230006372 |
| 6 | Hassan Al-Dhamen | 2230002141 |
| 7 | Hassan AlShaqran | 2230005918 |
| 8 | Mahdy Alabdulbaqi | 2230003416 |
| 9 | Mohammed Almuallem | 2230002043 |
| 10 | Mohammed Alqaffas | 2230004260 |
| 11 | Saeid Alshomali | 2230006066 |

Each pixel is converted with the ITU-R BT.601 formula `Gray = 0.299 R + 0.587 G + 0.114 B`.

* **Stage 1**: sequential baseline, an explicit nested Python loop over all pixels.
* **Stage 3**: parallel version with Python `multiprocessing`, built on the same
  per-pixel function, so the parallel output is identical to the sequential one.

## Results in short

We ran the same benchmark on 13 machines (Intel and AMD x86-64, Apple ARM64; Windows, macOS and Linux).

* On all 13 machines the parallel output was identical to the sequential output.
* One 4096 × 4096 image, shared memory: median speed-up 3.08× with 4 processes and 5.56× with 16 (efficiency 0.35).
* Best result: 9.13× with 64 processes on a 64-vCPU Xeon virtual machine (8.29× with shared memory). The server has two Xeon E5-2673 v4 processors with 40 real cores in total.
* Two Intel laptops (i7-12700H and i7-13620H) stayed at 2.0× to 3.4×.
* Batch of 30 images: median speed-up 5.11× with 16 processes.

The full numbers are in `results_stage3/combined/`, and the details are in our Stage 3 paper (submitted on Blackboard).
Assignment 3 video: https://youtu.be/D4h-nUMnzsw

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

## Result folders

| Folder | Stage | Contents |
|---|---|---|
| `results/` | Stage 1 | Sequential timings on machine 1 (AMD Ryzen 7 7700, Linux) |
| `results_machine2/` | Stage 1 | Sequential timings on machine 2 (64-vCPU Linux virtual machine on a server with two Intel Xeon E5-2673 v4) |
| `results_stage3/` | Stage 3 | One folder per member's machine with the parallel results |
| `assignment2_race_condition/` | Assignment 2 | C++/OpenMP race-condition and sorting code, with the results of all 11 members |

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
batches of 10 and 30 images (2048×2048). It takes about 10 to 20 minutes. At the end it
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
