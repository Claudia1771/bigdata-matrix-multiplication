"""Summarise the Assignment 4 measurements and produce the tables and figures of the report.

Strong scaling: the problem size n is fixed while the number of workers w grows.
  S_w = T_dist(1 worker) / T_dist(w workers) and E_w = S_w / w (end-to-end medians), and the speedup over the
  sequential baseline T_seq / T_dist(w).
Phases (medians): distribute, compute (includes worker-to-worker transfers, which overlap with computation),
collect. They do not overlap with each other, so they add up to the end-to-end time.
Outputs: results/summary.csv and fig1_time.png, fig2_scaling.png, fig3_phases.png, fig4_data.png, fig5_memory.png
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, load_config

SIZE_STYLE = {2048: ("#d9822b", "s"), 4096: ("#2a9d5c", "^")}
PHASES = [("distribute_s", "distribute (scatter)", "#9DB8DE"), ("compute_s", "compute (+ worker transfers)", "#3b6fb6"),
          ("collect_s", "collect (gather + assembly)", "#E3A86B")]


def q(x, p):
    return np.percentile(x, p)


def main():
    config = load_config()
    raw = pd.read_csv(RESULTS / "raw_measurements.csv")
    runs = pd.read_csv(RESULTS / "runs.csv")
    reps = raw[raw["kind"] == "rep"]
    keys = ["method", "n", "workers_or_threads"]
    agg = {"end_to_end_s": ["median", lambda x: q(x, 25), lambda x: q(x, 75), "count"]}
    for col in ("distribute_s", "compute_s", "collect_s", "kernel_sum_s", "scatter_bytes", "worker_to_worker_bytes",
                "gather_bytes"):
        if col in reps:
            agg[col] = ["median"]
    stats = reps.groupby(keys).agg(agg)
    stats.columns = ["median", "q1", "q3", "reps"] + [c for c, _ in list(agg.items())[1:]]
    stats = stats.reset_index()
    stats["iqr_pct_of_median"] = 100 * (stats["q3"] - stats["q1"]) / stats["median"]
    stats["checksums"] = stats.apply(lambda r: reps[(reps["n"] == r["n"])]["checksum_bits"].nunique(), axis=1)
    summary = runs.merge(stats, on=keys, how="left")

    seq = summary[summary["method"] == "seq"].set_index("n")["median"]
    dist = summary[summary["method"] == "dist"].copy().sort_values(["n", "workers_or_threads"])
    one = dist[dist["workers_or_threads"] == 1].set_index("n")["median"]
    dist["speedup_vs_1_worker"] = dist["n"].map(one) / dist["median"]
    dist["efficiency"] = dist["speedup_vs_1_worker"] / dist["workers_or_threads"]
    dist["speedup_vs_seq"] = dist["n"].map(seq) / dist["median"]
    dist["compute_speedup_vs_seq"] = dist["n"].map(seq) / dist["compute_s"]
    dist["comm_fraction"] = (dist["distribute_s"] + dist["collect_s"]) / dist["median"]
    dist["kernel_utilisation"] = dist["kernel_sum_s"] / (dist["compute_s"] * dist["workers_or_threads"])
    summary = summary.merge(dist[keys + ["speedup_vs_1_worker", "efficiency", "speedup_vs_seq",
                                         "compute_speedup_vs_seq", "comm_fraction", "kernel_utilisation"]],
                            on=keys, how="left")
    summary.to_csv(RESULTS / "summary.csv", index=False, float_format="%.6g")
    workers = sorted(dist["workers_or_threads"].unique())

    # Figure 1: end-to-end time vs workers, with the baselines of Assignment 3
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for n, g in dist.groupby("n"):
        color, marker = SIZE_STYLE[n]
        ax.errorbar(g["workers_or_threads"], g["median"], yerr=[g["median"] - g["q1"], g["q3"] - g["median"]],
                    marker=marker, color=color, capsize=3, label=f"distributed (Dask), n = {n}")
        base = summary[(summary["n"] == n) & (summary["method"] != "dist")]
        for _, b in base.iterrows():
            ls = {"seq": ":", "par": "--"}[b["method"]]
            name = "sequential" if b["method"] == "seq" else f"parallel A3, p = {b['workers_or_threads']}"
            ax.axhline(b["median"], color=color, ls=ls, lw=1 if b["workers_or_threads"] != 22 else 0.8,
                       alpha=0.9 if b["workers_or_threads"] != 22 else 0.5, label=f"{name}, n = {n}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(workers)
    ax.set_xticklabels(workers)
    ax.set_xlabel("Workers w (one process and one thread each)")
    ax.set_ylabel("Median end-to-end time (s)")
    ax.set_title("Distributed multiplication versus the sequential and parallel versions")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig1_time.png", dpi=170)

    # Figure 2: strong scaling (speedup over 1 worker) and efficiency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.plot(workers, workers, "k--", lw=0.8, label="ideal")
    for n, g in dist.groupby("n"):
        color, marker = SIZE_STYLE[n]
        ax1.plot(g["workers_or_threads"], g["speedup_vs_1_worker"], marker=marker, color=color, label=f"n = {n}")
        ax2.plot(g["workers_or_threads"], g["efficiency"], marker=marker, color=color, label=f"n = {n}")
    for ax in (ax1, ax2):
        ax.set_xticks(workers)
        ax.set_xlabel("Workers w")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    ax1.set_ylabel("Speedup over 1 worker (end-to-end)")
    ax1.set_title("(a) Strong scaling")
    ax2.set_ylabel("Efficiency = speedup / w")
    ax2.set_ylim(0, 1.1)
    ax2.set_title("(b) Efficiency")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig2_scaling.png", dpi=170)

    # Figure 3: phases (stacked medians)
    fig, axes = plt.subplots(1, len(config["sizes"]), figsize=(11, 4.4))
    for ax, n in zip(np.atleast_1d(axes), config["sizes"]):
        g = dist[dist["n"] == n]
        x = np.arange(len(g))
        bottom = np.zeros(len(g))
        for col, label, color in PHASES:
            ax.bar(x, g[col], bottom=bottom, color=color, label=label)
            bottom += g[col].values
        ax.set_xticks(x)
        ax.set_xticklabels(g["workers_or_threads"])
        ax.set_xlabel("Workers w")
        ax.set_ylabel("Median time (s)")
        ax.set_title(f"n = {n}")
        ax.grid(True, axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("End-to-end time split into phases")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig3_phases.png", dpi=170)

    # Figure 4: data moved per multiplication
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for n, g in dist.groupby("n"):
        color, marker = SIZE_STYLE[n]
        ax.plot(g["workers_or_threads"], g["worker_to_worker_bytes"] / 2**20, marker=marker, color=color,
                label=f"worker to worker, n = {n}")
        ax.plot(g["workers_or_threads"], (g["scatter_bytes"] + g["gather_bytes"]) / 2**20, marker=marker, color=color,
                ls=":", label=f"client ↔ workers, n = {n}")
    ax.set_xticks(workers)
    ax.set_xlabel("Workers w")
    ax.set_ylabel("MiB moved per multiplication")
    ax.set_title("Data transferred (Dask transfer log and message sizes)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig4_data.png", dpi=170)

    # Figure 5: memory per worker and in total
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for n, g in dist.groupby("n"):
        color, marker = SIZE_STYLE[n]
        ax.plot(g["workers_or_threads"], g["worker_peak_max_mb"], marker=marker, color=color, label=f"largest worker, n = {n}")
        ax.plot(g["workers_or_threads"], g["worker_peak_sum_mb"], marker=marker, color=color, ls="--",
                label=f"all workers, n = {n}")
        ax.axhline(24 * n * n / 2**20, color=color, ls=":", lw=0.8)
    ax.set_xticks(workers)
    ax.set_yscale("log")
    ax.set_xlabel("Workers w")
    ax.set_ylabel("Peak working set (MiB)")
    ax.set_title("Memory per worker and in total (dotted: three n × n matrices)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig5_memory.png", dpi=170)

    pd.set_option("display.width", 250)
    print("Baselines:\n", summary[summary["method"] != "dist"][keys + ["median", "iqr_pct_of_median"]].to_string(index=False))
    print(dist[["n", "workers_or_threads", "setup_s", "median", "iqr_pct_of_median", "distribute_s", "compute_s",
                "collect_s", "comm_fraction", "kernel_utilisation", "speedup_vs_1_worker", "efficiency",
                "speedup_vs_seq", "worker_to_worker_bytes", "worker_peak_max_mb", "worker_peak_sum_mb"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("Sizes with more than one checksum:", int((summary["checksums"] > 1).sum()))
    print("Configurations not on AC power:", int((~summary["on_ac_power"].astype(bool)).sum()), "of", len(summary))


if __name__ == "__main__":
    main()
