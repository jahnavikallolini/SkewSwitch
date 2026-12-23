#!/usr/bin/env python3
"""Summarise `skewswitch cpubench` CSVs (CPU-only; no GPU). Produces results/tables/cpu_*.csv and results/figures/cpu_*.png.
What these data support: host-side cost of the selector/preprocessing stages relative to a sequential CPU apply, and CPU-baseline timings on ONE vCPU.
What they do NOT support: any GPU claim, OpenMP speedup (T=1 on 1 vCPU), or break-even versus GPU kernels."""
import sys, os, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
paths = sys.argv[1:] or ["results/raw/cpu_bench_ins.csv", "results/raw/cpu_bench_mixed.csv"]
df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
df["selector_host_ms"] = df.count_ms + df.features_ms           # counts-only selector path (histogram + features)
df["hybrid_prep_ms"] = df.count_ms + df.partition_ms + 0       # count + partition (group of warm/hot parts not included here)
key = ["workload", "insert_fraction", "batch_size"]
g = df.groupby(key).agg(n=("seq_apply_ms", "size"), count_ms=("count_ms", "median"), features_ms=("features_ms", "median"), group_ms=("group_ms", "median"),
                        partition_ms=("partition_ms", "median"), seq_apply_ms=("seq_apply_ms", "median"), omp_apply_ms=("omp_apply_ms", "median"),
                        contention_est=("contention_est", "median"), max_per_source=("max_per_source", "median")).reset_index()
g["selector_over_seqapply"] = (g.count_ms + g.features_ms) / g.seq_apply_ms
g["omp_over_seq_T1"] = g.omp_apply_ms / g.seq_apply_ms
os.makedirs("results/tables", exist_ok=True); os.makedirs("results/figures", exist_ok=True)
g.to_csv("results/tables/cpu_stage_costs.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(g.round(3).to_string(index=False))
# figure: host selector cost vs batch size, by workload (insert-only)
fig, ax = plt.subplots(figsize=(7, 4)); gi = g[g.insert_fraction == 1.0]
for w, q in gi.groupby("workload"): ax.plot(q.batch_size, q.count_ms + q.features_ms, marker="o", label=w)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Batch size [updates]"); ax.set_ylabel("Median host selector cost [ms]\n(histogram + features, OpenMP T=1)")
ax.set_title("CPU-only: counts-based selector cost (1 vCPU Xeon)"); ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("results/figures/cpu_selector_cost.png", dpi=150)
fig, ax = plt.subplots(figsize=(7, 4))
for w, q in gi.groupby("workload"): ax.plot(q.batch_size, q.seq_apply_ms, marker="s", label=w)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Batch size [updates]"); ax.set_ylabel("Median sequential CPU apply time [ms]")
ax.set_title("CPU-only: sequential sorted-vector delta apply (1 vCPU Xeon)"); ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("results/figures/cpu_seq_apply.png", dpi=150)
