# Assignment 4 – Distributed Multiplication

Research question: *How does a distributed matrix multiplication scale with the number of workers when the problem
size is fixed (strong scaling), and how much of its time goes to distributing data, computing and collecting the
result, compared with the sequential and shared-memory parallel versions?*

The report is [`report/Assignment04_AlvarezGonzalez_Report.pdf`](report/Assignment04_AlvarezGonzalez_Report.pdf).

**Environment:** a single laptop. The workers are separate processes of a local Dask cluster that communicate
through TCP on localhost; the study therefore measures the framework and process overheads, not the performance of
a network between machines or the memory capacity of several machines.

## Reuse of earlier assignments

- The kernel of every task is the blocked kernel of Assignments 2–3 (`src/panel_kernel.c`, compiled as a shared
  library), so the distributed result is bit-identical to the sequential method.
- The inputs are the dense matrices of Assignments 1–3 (`numpy.random.default_rng(42 + n)`).
- The baselines are the sequential and parallel methods of Assignment 3 (`assignment3/src/parallel.c`), measured
  again in the same session.

## Distributed design

| Step | What happens |
|---|---|
| Partitioning | A is split into 8 row panels A_i and B into 8 column panels B_j (`panels` in `config.json`) |
| Distribution | `client.scatter` sends the 16 panels to the workers (round-robin) |
| Computation | 64 tasks; task (i, j) computes C_ij = A_i · B_j with the compiled kernel on the worker that runs it; Dask moves the panels each task needs between workers |
| Collection | `client.gather` returns the 64 blocks to the client, which assembles C |

Measured per multiplication: distribute, compute (with the worker-to-worker transfers, which overlap with
computation) and collect times, end-to-end time, summed kernel time of the tasks, bytes scattered, gathered and
transferred between workers (Dask transfer log), and the peak working set of every worker. The cluster start-up
time is measured separately for every configuration.

## Contents

| Path | Description |
|---|---|
| `src/panel_kernel.c` | Blocked kernel used by the tasks (shared library) |
| `scripts/dist_matmul.py` | Partitioning, Dask tasks and phase measurement |
| `scripts/common.py` | Configuration, builds, inputs, local cluster |
| `scripts/verify.py` | Correctness tests → `results/correctness.csv` |
| `scripts/run_experiment.py` | Benchmark (random order) → `results/raw_measurements.csv`, `results/runs.csv` |
| `scripts/analyze.py` | Strong scaling, phases, data, memory → `results/summary.csv`, `results/fig*.png` |

## Requirements

Python 3.13 with `requirements.txt` (Dask and Distributed 2026.11.0), GCC 16.2.0 (MinGW-w64), Windows 11 (CPU
affinity and peak memory through psutil). The reported run used AC power and the *Best performance* mode.

## How to reproduce

From the `assignment4` folder (the inputs are created by `assignment2/scripts/generate_inputs.py`):

```bash
cd scripts
pip install -r ../requirements.txt
python verify.py
python run_experiment.py       # about 20 minutes; refuses to start on battery
python analyze.py
```
