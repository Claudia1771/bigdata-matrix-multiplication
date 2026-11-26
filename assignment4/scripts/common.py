"""Shared helpers for Assignment 4: configuration, builds, inputs and the Dask cluster."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
BUILD = ROOT / "build"
RESULTS = ROOT / "results"
A3 = ROOT.parent / "assignment3"
EXE = ".exe" if os.name == "nt" else ""


def load_config():
    with open(ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def data_dir(config):
    return Path(config["data_dir"]).expanduser()


def load_inputs(config, n):
    d = data_dir(config)
    A = np.fromfile(d / f"A_{n}.bin", dtype="<f8").reshape(n, n)
    B = np.fromfile(d / f"B_{n}.bin", dtype="<f8").reshape(n, n)
    return A, B


def build(config):
    """Compile the kernel library used by the Dask tasks and the Assignment 3 program used as baseline."""
    if not shutil.which("gcc"):
        sys.exit("'gcc' not found in PATH")
    BUILD.mkdir(exist_ok=True)
    lib = BUILD / ("panel_kernel.dll" if os.name == "nt" else "panel_kernel.so")
    subprocess.run(["gcc", *config["c_flags"], "-shared", "-o", str(lib), str(SRC / "panel_kernel.c")], check=True)
    a3 = BUILD / f"parallel{EXE}"
    subprocess.run(["gcc", "-O2", "-std=c11", "-fopenmp", "-o", str(a3), str(A3 / "src" / "parallel.c")], check=True)
    return {"kernel": str(lib), "a3": str(a3)}


def start_cluster(workers, threads_per_worker=1):
    """Local Dask cluster: `workers` separate processes that communicate through TCP on localhost."""
    from distributed import Client, LocalCluster

    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["OMP_NUM_THREADS"] = "1"
    cluster = LocalCluster(n_workers=workers, threads_per_worker=threads_per_worker, processes=True,
                           dashboard_address=None, silence_logs=40)
    client = Client(cluster)
    client.wait_for_workers(workers)
    return cluster, client
