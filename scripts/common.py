"""Shared helpers for SkewSwitch analysis. Pure pandas/numpy; no GPU needed."""
import hashlib, sys
import numpy as np, pandas as pd

KEY = ["workload", "hot", "hot_fraction", "zipf", "insert_fraction", "batch_size", "trial", "batch_idx"]
CASE = ["workload", "hot", "hot_fraction", "zipf", "insert_fraction", "batch_size"]
FIXED = ["thread", "warp", "block"]          # candidate single-kernel strategies (oracle candidates)
FEATS = ["batch_size", "distinct_sources", "max_per_source", "gini", "contention_est", "mean_base_degree"]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def load(paths, want_split, allow_synthetic=False):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    bad = df[df["split"] != want_split]
    if len(bad):
        sys.exit(f"ERROR: expected only split='{want_split}' but found {sorted(bad['split'].unique())}. "
                 "Calibration must use train rows only; reporting must use eval rows only.")
    synth = df["gpu"].astype(str).str.contains("SYNTHETIC").any()
    if synth and not allow_synthetic:
        sys.exit("ERROR: input contains SYNTHETIC fixture data; pass --allow-synthetic to test the scripts "
                 "(outputs will be stamped SYNTHETIC and must never be used as results).")
    return df, synth

def phi(row):
    """Must match CostModel::phi in include/selector.hpp."""
    lg = lambda x: np.log(max(float(x), 1.0))
    return np.array([1.0, lg(row["batch_size"]), lg(row["contention_est"]), lg(row["max_per_source"]),
                     float(row["gini"]), lg(row["distinct_sources"]), np.log1p(float(row["mean_base_degree"]))])

def per_batch_table(df):
    """One row per (case, trial, batch): fixed-strategy total_ms + features."""
    fx = df[df["strategy"].isin(FIXED)]
    t = fx.pivot_table(index=KEY, columns="strategy", values="total_ms", aggfunc="first").reset_index()
    f = fx.drop_duplicates(KEY)[KEY + ["distinct_sources", "max_per_source", "gini", "contention_est", "mean_base_degree"]]
    out = t.merge(f, on=KEY)
    return out.dropna(subset=[s for s in FIXED if s in out.columns])
