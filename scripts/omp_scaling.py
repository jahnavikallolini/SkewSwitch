#!/usr/bin/env python3
"""OpenMP scaling of the CPU baselines from bench CSVs produced with different --threads values (grid custom).
  python3 scripts/omp_scaling.py results/raw/omp_t1.csv results/raw/omp_t2.csv
speedup(T) = median cpu_seq total_ms (T=1 file) / median cpu_omp total_ms (T);  efficiency = speedup / T.
Note: group_by_source/count_by_source are part of cpu_omp; cpu_seq is the true sequential baseline."""
import sys, pandas as pd
df = pd.concat([pd.read_csv(p) for p in sys.argv[1:]], ignore_index=True)
seq = df[df.strategy == "cpu_seq"].groupby(["workload", "batch_size"]).total_ms.median().rename("seq_ms")
omp = df[df.strategy == "cpu_omp"].groupby(["workload", "batch_size", "threads"]).total_ms.median().rename("omp_ms").reset_index()
out = omp.merge(seq.reset_index(), on=["workload", "batch_size"]); out["speedup"] = out.seq_ms / out.omp_ms; out["efficiency"] = out.speedup / out.threads
print(out.to_string(index=False)); out.to_csv("results/tables/omp_scaling.csv", index=False)
print("\nCaveat: Colab typically exposes 2 vCPUs, so only T in {1,2} is meaningful; do not extrapolate.")
