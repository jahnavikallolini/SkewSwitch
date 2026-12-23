#!/usr/bin/env python3
"""Analysis of EVAL-split benchmark CSVs: tables + figures, all derived from the recorded rows.

  python3 scripts/analyze.py --eval results/raw/eval.csv [--model config/cost_model.cfg] [--out results]

Headline numbers use eval rows only. Definitions (docs/methodology.md Sec. 6):
  throughput = batch_size / total_ms * 1000 [updates/s];  speedup(X over Y) = median total(Y) / median total(X)
  oracle (OFFLINE reference, not deployable) = per-batch min total_ms over the fixed kernels {thread,warp,block},
     measured separately per kernel, selector overhead = 0;  oracle gap = total/oracle - 1
  selection accuracy = fraction of batches where `chosen` equals the oracle kernel
Percentiles: p95/p99 are only reported with the sample count; p99 is flagged unreliable below 100 samples.
"""
import argparse, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *

def case_label(r):
    w = r["workload"]
    if w == "hotspot": return f"hotspot h={int(r['hot'])} p={r['hot_fraction']}"
    if w == "mixed": return f"mixed h={int(r['hot'])} p={r['hot_fraction']}"
    if w == "powerlaw": return f"powerlaw s={r['zipf']}"
    if w in ("moving", "burst", "alternating"): return f"{w} h={int(r['hot'])} p={r['hot_fraction']}"
    if w == "community": return f"community size={int(r['hot'])} p={r['hot_fraction']}"
    return w

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", nargs="+", required=True); ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="results"); ap.add_argument("--allow-synthetic", action="store_true"); a = ap.parse_args()
    df, synth = load(a.eval, "eval", a.allow_synthetic)
    tag = "SYNTHETIC_" if synth else ""; mark = "  [SYNTHETIC FIXTURE - NOT RESULTS]" if synth else ""
    for d in ("tables", "figures", "processed"): os.makedirs(os.path.join(a.out, d), exist_ok=True)
    df["case"] = df.apply(case_label, axis=1); df["thr_Mups"] = df["batch_size"] / df["total_ms"] / 1000.0   # M updates/s
    # ---- per-case summary ----
    g = df.groupby(["case", "batch_size", "strategy"])
    summ = g.agg(n=("total_ms", "size"), total_median_ms=("total_ms", "median"), total_p95_ms=("total_ms", lambda x: np.percentile(x, 95)),
                 total_p99_ms=("total_ms", lambda x: np.percentile(x, 99)), kernel_median_ms=("kernel_ms", "median"),
                 selector_median_ms=("selector_ms", "median"), throughput_Mups=("thr_Mups", "median")).reset_index()
    summ["p99_reliable"] = summ["n"] >= 100
    summ.to_csv(os.path.join(a.out, "tables", f"{tag}summary_by_case.csv"), index=False)
    # ---- speedups vs CPU baselines ----
    med = summ.pivot_table(index=["case", "batch_size"], columns="strategy", values="total_median_ms")
    sp = pd.DataFrame(index=med.index)
    for base in ("cpu_seq", "cpu_omp"):
        if base in med: 
            for s in med.columns:
                if s != base: sp[f"{s}_over_{base}"] = med[base] / med[s]
    sp.reset_index().to_csv(os.path.join(a.out, "tables", f"{tag}speedup.csv"), index=False)
    # ---- oracle gap + selection accuracy ----
    pb = per_batch_table(df); pb["oracle_ms"] = pb[FIXED].min(axis=1); pb["oracle_kernel"] = pb[FIXED].idxmin(axis=1)
    m = df.merge(pb[KEY + ["oracle_ms", "oracle_kernel"]], on=KEY); m["oracle_gap"] = m["total_ms"] / m["oracle_ms"] - 1
    cand = [s for s in m["strategy"].unique() if s not in ("cpu_seq", "cpu_omp") and not s.startswith("hybrid_w")]
    gap = m[m["strategy"].isin(cand)].groupby(["strategy"])["oracle_gap"].agg(["mean", "median", "max", "count"]).reset_index()
    gap.to_csv(os.path.join(a.out, "tables", f"{tag}oracle_gap.csv"), index=False)
    gap_case = m[m["strategy"].isin(cand)].groupby(["case", "batch_size", "strategy"])["oracle_gap"].median().reset_index()
    gap_case.to_csv(os.path.join(a.out, "tables", f"{tag}oracle_gap_by_case.csv"), index=False)
    sel = m[m["strategy"].isin(["fixed_thr", "rule", "model"])].copy(); sel["correct"] = sel["chosen"] == sel["oracle_kernel"]
    acc = sel.groupby("strategy").agg(accuracy=("correct", "mean"), n=("correct", "size"), median_selector_ms=("selector_ms", "median")).reset_index()
    acc.to_csv(os.path.join(a.out, "tables", f"{tag}selection_accuracy.csv"), index=False)
    # ---- cost-model prediction error on eval (weights come from the TRAIN-fitted cfg) ----
    pred_rows = []
    if a.model and os.path.exists(a.model):
        W = {}
        for line in open(a.model):
            if line.startswith("w_"): k, v = line.split("="); W[k.strip()[2:]] = np.array([float(x) for x in v.split()])
        for k in FIXED:
            if k not in W: continue
            p = np.exp(np.array([phi(r) @ W[k] for _, r in pb.iterrows()])); act = pb[k].values
            pred_rows.append({"kernel": k, "n": len(pb), "MAPE": float(np.mean(np.abs(p - act) / act)), "median_abs_log_error": float(np.median(np.abs(np.log(p) - np.log(act))))})
        pd.DataFrame(pred_rows).to_csv(os.path.join(a.out, "tables", f"{tag}cost_model_error.csv"), index=False)
    # ---- ablation: single-kernel vs hybrid vs adaptive single-kernel ----
    abl = m[m["strategy"].isin(["thread", "warp", "block", "fixed_thr", "rule", "model", "hybrid"])].groupby(["case", "batch_size", "strategy"])["total_ms"].median().unstack()
    abl.reset_index().to_csv(os.path.join(a.out, "tables", f"{tag}ablation_single_vs_hybrid.csv"), index=False)
    # ---- figures (source data = the CSVs above) ----
    cases = sorted(summ["case"].unique()); Bmax = summ["batch_size"].max()
    def bars(vals, strategies, ylabel, title, fname, logy=False):
        fig, ax = plt.subplots(figsize=(11, 4.5)); w = 0.8 / max(len(strategies), 1)
        for i, s in enumerate(strategies):
            y = [vals.get((c, s), np.nan) for c in cases]; ax.bar(np.arange(len(cases)) + i * w, y, w, label=s)
        ax.set_xticks(np.arange(len(cases)) + 0.4 - w / 2); ax.set_xticklabels(cases, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title + mark); ax.legend(fontsize=7, ncol=3)
        if logy: ax.set_yscale("log")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "figures", f"{tag}{fname}.png"), dpi=150); plt.close(fig)
    big = summ[summ["batch_size"] == Bmax]
    strat_main = [s for s in ["cpu_seq", "cpu_omp", "thread", "warp", "block", "rule", "model", "hybrid"] if s in set(big["strategy"])]
    thr = {(r["case"], r["strategy"]): r["throughput_Mups"] for _, r in big.iterrows()}
    bars(thr, strat_main, "End-to-end throughput [M updates/s]", f"Throughput by workload (batch size {Bmax})", "fig1_throughput", logy=True)
    gc = gap_case[gap_case["batch_size"] == Bmax]; gd = {(r["case"], r["strategy"]): r["oracle_gap"] for _, r in gc.iterrows()}
    bars(gd, [s for s in ["thread", "warp", "block", "fixed_thr", "rule", "model", "hybrid"] if s in set(gc["strategy"])], "Median gap to offline oracle [total/oracle - 1]", f"Oracle gap (batch size {Bmax})", "fig2_oracle_gap")
    ks = {(r["case"], s): r["kernel_median_ms"] if s == "kernel" else r["total_median_ms"] for _, r in big.iterrows() for s in ("kernel", "total")} if False else None
    fig, ax = plt.subplots(figsize=(11, 4.5)); gb = big[big["strategy"].isin(["thread", "warp", "block"])]
    for i, s in enumerate(["thread", "warp", "block"]):
        q = gb[gb["strategy"] == s].set_index("case").reindex(cases)
        ax.bar(np.arange(len(cases)) + i * 0.27, q["kernel_median_ms"], 0.13, label=f"{s} kernel-only"); ax.bar(np.arange(len(cases)) + i * 0.27 + 0.13, q["total_median_ms"], 0.13, label=f"{s} end-to-end")
    ax.set_xticks(np.arange(len(cases)) + 0.3); ax.set_xticklabels(cases, rotation=35, ha="right", fontsize=8); ax.set_yscale("log")
    ax.set_ylabel("Median time [ms]"); ax.set_title(f"Kernel-only vs end-to-end time (batch size {Bmax})" + mark); ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "figures", f"{tag}fig3_kernel_vs_total.png"), dpi=150); plt.close(fig)
    hy = df[df["strategy"] == "hybrid"].groupby("case")[["n_cold", "n_warm", "n_hot"]].mean()
    if len(hy):
        fig, ax = plt.subplots(figsize=(9, 4)); hy.div(hy.sum(axis=1), axis=0).plot(kind="bar", stacked=True, ax=ax)
        ax.set_ylabel("Share of updates"); ax.set_title("Hybrid decomposition: updates per kernel class" + mark); fig.tight_layout()
        fig.savefig(os.path.join(a.out, "figures", f"{tag}fig4_hybrid_composition.png"), dpi=150); plt.close(fig); hy.reset_index().to_csv(os.path.join(a.out, "tables", f"{tag}hybrid_composition.csv"), index=False)
    # ---- markdown digest (numbers only; interpretation is written by hand against these tables) ----
    with open(os.path.join(a.out, "processed", f"{tag}digest.md"), "w") as f:
        f.write(f"# Eval digest{mark}\n\nrows: {len(df)}; cases: {len(cases)}; GPU: {df['gpu'].iloc[0]}; threads: {sorted(df['threads'].unique())}\n\n")
        f.write("## Oracle gap (mean/median over eval batches)\n" + gap.to_markdown(index=False) + "\n\n## Selection accuracy\n" + acc.to_markdown(index=False) + "\n")
        if pred_rows: f.write("\n## Cost-model error on eval\n" + pd.DataFrame(pred_rows).to_markdown(index=False) + "\n")
    print(open(os.path.join(a.out, "processed", f"{tag}digest.md")).read())

if __name__ == "__main__":
    main()
