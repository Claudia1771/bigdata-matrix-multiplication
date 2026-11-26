"""Run the Assignment 4 experiment: distributed (Dask) multiplication versus the sequential and parallel versions.

Configurations (config.json), executed in a random order (seed order_seed), each after an idle period:
  - distributed: for every size and number of workers, a fresh local Dask cluster (one process and one thread per
    worker); the cluster start-up time is recorded, then 1 warm-up and `reps` measured multiplications, each with
    its distribute / compute / collect phases, the bytes moved and the summed kernel time of the tasks;
  - baselines (same session): the sequential method and the parallel method of Assignment 3 with 6 and 22 threads.
Placement: worker k is pinned to one logical processor of a performance core, in the order of the Assignment 3
affinity plan (12, 0, 10, 14, 16, 18, then the hyper-thread siblings 13, 1, 11, 15, 17, 19); the client process
(scatter, gather, assembly) is pinned to the efficient cores 2-9. The baselines use the Assignment 3 masks.
Memory: peak working set of every worker process and of the client. Power and load are recorded as before.
Outputs: results/raw_measurements.csv, results/runs.csv, results/environment.json
"""
import csv
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import psutil

from common import RESULTS, build, data_dir, load_config, load_inputs, start_cluster
from dist_matmul import checksum_bits, distributed_multiply

WORKER_CPUS = [12, 0, 10, 14, 16, 18, 13, 1, 11, 15, 17, 19]
CLIENT_CPUS = list(range(2, 10))
BASELINE_MASKS = {("seq", 1): [12], ("par", 6): [12, 0, 10, 14, 16, 18], ("par", 22): list(range(22))}


def on_ac_power():
    battery = psutil.sensors_battery()
    return True if battery is None else bool(battery.power_plugged)


def pin_workers(client):
    """Pin each worker process to its own logical processor; returns {address: cpu}."""
    addresses = sorted(client.scheduler_info()["workers"])
    placement = {}
    for addr, cpu in zip(addresses, WORKER_CPUS):
        client.run(lambda c=cpu: psutil.Process().cpu_affinity([c]), workers=[addr])
        placement[addr] = cpu
    return placement


def worker_peaks_mb(client):
    return client.run(lambda: psutil.Process().memory_info().peak_wset / 2**20)


def run_distributed(config, n, workers, A, B, tag):
    t0 = time.perf_counter()
    cluster, client = start_cluster(workers, config["threads_per_worker"])
    setup_s = time.perf_counter() - t0
    try:
        pin_workers(client)
        measurements = []
        for r in range(config["warmups"] + config["reps"]):
            C, info = distributed_multiply(client, A, B, config["panels"], config["block"], tag=f"{tag}-{r}")
            info["checksum_bits"] = checksum_bits(C)
            info["kind"] = "warmup" if r < config["warmups"] else "rep"
            measurements.append(info)
            del C
        peaks = worker_peaks_mb(client)
    finally:
        client.close()
        cluster.close()
    return setup_s, measurements, peaks


def run_baseline(config, exe, method, n, threads):
    mask = BASELINE_MASKS[(method, threads)]
    me = psutil.Process()
    original = me.cpu_affinity()
    me.cpu_affinity(mask)
    try:
        out = subprocess.run([exe, "bench", method, str(n), str(threads), str(config["warmups"]), str(config["reps"]),
                              str(data_dir(config)), str(config["block"]), "dynamic"],
                             capture_output=True, text=True, check=True,
                             creationflags=subprocess.HIGH_PRIORITY_CLASS if sys.platform == "win32" else 0).stdout
    finally:
        me.cpu_affinity(original)
    return [{"kind": p[0], "time_s": float(p[1]), "checksum_bits": int(p[2])} for p in (l.split() for l in out.splitlines())]


def save(rows, name):
    if rows:
        fields = []
        for row in rows:
            fields += [k for k in row if k not in fields]
        with open(RESULTS / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def main():
    config = load_config()
    if config.get("require_ac_power") and not on_ac_power():
        raise SystemExit("The laptop is running on battery: connect the charger before benchmarking.")
    programs = build(config)
    RESULTS.mkdir(exist_ok=True)
    import dask
    import distributed
    env = {"date": datetime.now().isoformat(timespec="seconds"),
           "cpu": subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True).stdout.strip(),
           "physical_cores": psutil.cpu_count(logical=False), "logical_processors": psutil.cpu_count(),
           "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
           "os": f"{platform.system()} {platform.release()} ({platform.version()})",
           "python": platform.python_version(), "numpy": np.__version__, "dask": dask.__version__,
           "distributed": distributed.__version__,
           "gcc": subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
           "environment": "single machine: local Dask cluster, workers communicate through TCP on localhost",
           "worker_cpus": WORKER_CPUS, "client_cpus": CLIENT_CPUS, "config": config}
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2))

    cfgs = [("dist", n, w) for n in config["sizes"] for w in config["workers"]]
    cfgs += [("seq", n, 1) for n in config["sizes"]]
    cfgs += [("par", n, p) for n in config["sizes"] for p in config["baselines"]["parallel_threads"]]
    random.Random(config["order_seed"]).shuffle(cfgs)

    psutil.Process().cpu_affinity(CLIENT_CPUS)
    inputs = {n: load_inputs(config, n) for n in config["sizes"]}
    raw, runs = [], []
    for order, (method, n, count) in enumerate(cfgs):
        time.sleep(config["cooldown_s"])
        psutil.cpu_percent()
        ac = on_ac_power()
        start = datetime.now()
        label = {"order": order, "method": method, "n": n, "workers_or_threads": count}
        if method == "dist":
            A, B = inputs[n]
            setup_s, measurements, peaks = run_distributed(config, n, count, A, B, tag=f"{order}")
            for i, m in enumerate(measurements):
                raw.append({**label, "index": i - config["warmups"] if m["kind"] == "rep" else i, **m})
            reps = [m for m in measurements if m["kind"] == "rep"]
            summary = {"setup_s": round(setup_s, 3), "worker_peak_max_mb": round(max(peaks.values()), 1),
                       "worker_peak_sum_mb": round(sum(peaks.values()), 1),
                       "client_rss_mb": round(psutil.Process().memory_info().rss / 2**20, 1)}
            median = statistics.median(m["end_to_end_s"] for m in reps)
        else:
            measurements = run_baseline(config, programs["a3"], method, n, count)
            for i, m in enumerate(measurements):
                raw.append({**label, "index": i - config["warmups"] if m["kind"] == "rep" else i,
                            "end_to_end_s": m["time_s"], "compute_s": m["time_s"], "kind": m["kind"],
                            "checksum_bits": m["checksum_bits"]})
            summary = {}
            median = statistics.median(m["time_s"] for m in measurements if m["kind"] == "rep")
        ac &= on_ac_power()
        runs.append({**label, "start_time": start.isoformat(timespec="seconds"),
                     "end_time": datetime.now().isoformat(timespec="seconds"), "on_ac_power": ac,
                     "system_cpu_pct": psutil.cpu_percent(), **summary})
        print(f"{order:2d} {method:4s} n={n} count={count:2d} median={median:8.3f} s {summary}", flush=True)
        if not ac:
            print("WARNING: the laptop was not on AC power during this configuration", flush=True)
        save(raw, "raw_measurements.csv")
        save(runs, "runs.csv")
    print(f"\nResults saved in {RESULTS}")


if __name__ == "__main__":
    main()
