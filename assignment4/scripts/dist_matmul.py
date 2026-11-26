"""Distributed blocked matrix multiplication with Dask (Assignment 4).

Partitioning: A is split into `panels` row panels A_i and B into `panels` column panels B_j. Task (i, j) computes the
block C_ij = A_i @ B_j with the compiled blocked kernel of Assignments 2-3 (src/panel_kernel.c), so every element of C
adds its products in the same order as the sequential method and the assembled result is bit-identical to it.

Phases measured by `distributed_multiply` (monotonic timer in the client process):
  distribute  client.scatter of every panel to the workers (round-robin), until all are stored
  compute     submission of the panels*panels tasks until all have finished; includes the worker-to-worker
              transfers of the panels each task needs, which overlap with computation
  collect     gather of the C blocks to the client and assembly of C
The end-to-end time is distribute + compute + collect; starting the cluster and reading the input files are
measured separately (see run_experiment.py).
"""
import ctypes
import os
import time
from pathlib import Path

import numpy as np

KERNEL = Path(__file__).resolve().parent.parent / "build" / ("panel_kernel.dll" if os.name == "nt" else "panel_kernel.so")
_lib = None


def _kernel():
    """Load the compiled kernel once per process (client or worker)."""
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(KERNEL))
        p = ctypes.POINTER(ctypes.c_double)
        _lib.panel_product.argtypes = [p, p, p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _lib.panel_product.restype = None
    return _lib


def panel_product(a_panel, b_panel, block):
    """C block = a_panel (m x k) @ b_panel (k x p). Returns (block, seconds spent in the kernel)."""
    lib = _kernel()
    a = np.ascontiguousarray(a_panel, dtype=np.float64)
    b = np.ascontiguousarray(b_panel, dtype=np.float64)
    m, k = a.shape
    p = b.shape[1]
    c = np.zeros((m, p), dtype=np.float64)
    ptr = ctypes.POINTER(ctypes.c_double)
    start = time.perf_counter()
    lib.panel_product(a.ctypes.data_as(ptr), b.ctypes.data_as(ptr), c.ctypes.data_as(ptr), m, k, p, block)
    return c, time.perf_counter() - start


def local_multiply(A, B, block):
    """The whole product in one call of the kernel (= the sequential method of Assignment 3)."""
    return panel_product(A, B, block)[0]


def split_bounds(n, parts):
    """Boundaries of `parts` panels of n rows/columns (sizes differ by at most one)."""
    return np.linspace(0, n, parts + 1).round().astype(int)


def incoming_bytes(client):
    """Total bytes each worker has received from other workers so far (Dask transfer log)."""
    def worker_bytes(dask_worker):
        log = getattr(dask_worker, "transfer_incoming_log", None)
        if log is None:
            log = getattr(getattr(dask_worker, "state", None), "transfer_incoming_log", [])
        return int(sum(entry.get("total", 0) for entry in log))
    return sum(client.run(worker_bytes).values())


def distributed_multiply(client, A, B, panels, block, tag=""):
    """Multiply A @ B on the Dask cluster of `client`. Returns (C, phase timings and data volumes)."""
    from distributed import wait

    n = A.shape[0]
    bounds = split_bounds(n, panels)
    a_panels = [np.ascontiguousarray(A[bounds[i]:bounds[i + 1], :]) for i in range(panels)]
    b_panels = [np.ascontiguousarray(B[:, bounds[j]:bounds[j + 1]]) for j in range(panels)]
    bytes_before = incoming_bytes(client)

    t0 = time.perf_counter()
    # hash=False: a new key for every scatter, so identical panels of different runs never share a key
    fa = client.scatter(a_panels, hash=False)
    fb = client.scatter(b_panels, hash=False)
    wait(fa + fb)
    t1 = time.perf_counter()
    tasks = [client.submit(panel_product, fa[i], fb[j], block, key=f"C-{tag}-{i}-{j}", pure=False)
             for i in range(panels) for j in range(panels)]
    wait(tasks)
    t2 = time.perf_counter()
    results = client.gather(tasks)
    C = np.empty((n, n), dtype=np.float64)
    for idx, (block_c, _) in enumerate(results):
        i, j = divmod(idx, panels)
        C[bounds[i]:bounds[i + 1], bounds[j]:bounds[j + 1]] = block_c
    t3 = time.perf_counter()

    info = {"distribute_s": t1 - t0, "compute_s": t2 - t1, "collect_s": t3 - t2, "end_to_end_s": t3 - t0,
            "kernel_sum_s": float(sum(s for _, s in results)),
            "scatter_bytes": int(sum(p.nbytes for p in a_panels + b_panels)),
            "worker_to_worker_bytes": incoming_bytes(client) - bytes_before,
            "gather_bytes": int(C.nbytes), "tasks": panels * panels}
    del fa, fb, tasks, results
    return C, info


def checksum_bits(C):
    """Sequential row-major sum of C as the raw bits of a double (same as the C programs)."""
    total = 0.0
    for row in C:
        for x in row.tolist():
            total += x
    return int(np.array([total], dtype=np.float64).view(np.int64)[0])
