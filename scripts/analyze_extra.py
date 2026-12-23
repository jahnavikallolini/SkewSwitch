#!/usr/bin/env python3
"""Extra EVAL-split analyses: stage breakdown (R2), break-even of adaptation (R6), post-hoc threshold sensitivity (R11).

  python3 scripts/analyze_extra.py --eval results/raw/eval.csv --train results/raw/train.csv --calib results/processed/calibration_report.json

Integrity: the default kernel used as the 'no adaptation' reference is chosen from TRAIN rows only (lowest mean total_ms).
The threshold-sensitivity table evaluates the already-fixed candidate grid on eval data as a POST-HOC diagnostic; nothing is selected from it.
Break-even: overhead_budget_ms = T_default - (T_selector - selector_ms): the selector time at which adaptation would stop beating the default.
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from analyze import case_label

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", nargs="+", required=True); ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--calib", required=True); ap.add_argument("--out", default="results"); ap.add_argument("--allow-synthetic", action="store_true"); a = ap.parse_args()
    ev, s1 = load(a.eval, "eval", a.allow_synthetic); tr, s2 = load(a.train, "train", a.allow_synthetic); tag = "SYNTHETIC_" if (s1 or s2) else ""
    for d in ("tables", "figures"): os.makedirs(os.path.join(a.out, d), exist_ok=True)
    ev["case"] = ev.apply(case_label, axis=1)
    # ---- R2: stage breakdown ----
    st = ev.groupby(["case", "batch_size", "strategy"])[["prep_ms", "reserve_ms", "h2d_ms", "kernel_ms", "selector_ms", "total_ms"]].median().reset_index()
    st["other_ms"] = (st.total_ms - st[["prep_ms", "reserve_ms", "h2d_ms", "kernel_ms", "selector_ms"]].sum(axis=1)).clip(lower=0)   # sync + launch + non-overlapped host work
    st["dominant_stage"] = st[["prep_ms", "reserve_ms", "h2d_ms", "kernel_ms", "selector_ms", "other_ms"]].idxmax(axis=1).str.replace("_ms", "")
    st.to_csv(os.path.join(a.out, "tables", f"{tag}stage_breakdown.csv"), index=False)
    # ---- R6: break-even versus the train-chosen default kernel ----
    default = tr[tr.strategy.isin(FIXED)].groupby("strategy").total_ms.mean().idxmin()
    med = ev.groupby(["case", "batch_size", "strategy"])[["total_ms", "selector_ms"]].median().reset_index()
    piv = med.pivot_table(index=["case", "batch_size"], columns="strategy", values="total_ms"); sel = med.pivot_table(index=["case", "batch_size"], columns="strategy", values="selector_ms")
    rows = []
    for s in [x for x in ["fixed_thr", "rule", "model", "hybrid"] if x in piv.columns]:
        q = pd.DataFrame({"T_default_ms": piv[default], "T_strategy_ms": piv[s], "selector_ms": sel[s].fillna(0)}); q["gain_ms"] = q.T_default_ms - q.T_strategy_ms
        q["overhead_budget_ms"] = q.T_default_ms - (q.T_strategy_ms - q.selector_ms); q["overhead_share_of_budget"] = q.selector_ms / q.overhead_budget_ms.where(q.overhead_budget_ms > 0)
        q["beneficial"] = q.gain_ms > 0; q["strategy"] = s; q["default_kernel"] = default; rows.append(q.reset_index())
    be = pd.concat(rows, ignore_index=True); be.to_csv(os.path.join(a.out, "tables", f"{tag}breakeven.csv"), index=False)
    summ = be.groupby(["strategy", "batch_size"]).agg(share_beneficial=("beneficial", "mean"), median_gain_ms=("gain_ms", "median"), cases=("beneficial", "size")).reset_index()
    summ.to_csv(os.path.join(a.out, "tables", f"{tag}breakeven_by_batch_size.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, q in summ.groupby("strategy"): ax.plot(q.batch_size, 100 * q.share_beneficial, marker="o", label=s)
    ax.set_xscale("log"); ax.set_xlabel("Batch size [updates]"); ax.set_ylabel(f"Cases where strategy beats default '{default}' [%]"); ax.set_title("Break-even: share of eval cases with net benefit" + ("  [SYNTHETIC]" if tag else ""))
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(a.out, "figures", f"{tag}fig5_breakeven.png"), dpi=150); plt.close(fig)
    # ---- R11: post-hoc threshold sensitivity (grid fixed by train) ----
    rep = json.load(open(a.calib)); pb = per_batch_table(ev); pb["best"] = pb[FIXED].min(axis=1); c = pb.contention_est.values; out = []
    for cm, ch, r_tr in rep["rule_surface"]:
        cm = np.inf if cm is None else cm; ch = np.inf if ch is None else ch; choice = np.where(c >= ch, "block", np.where(c >= cm, "warp", "thread"))
        tot = np.array([pb.loc[i, s] for i, s in zip(pb.index, choice)]); out.append({"moderate": cm, "hotspot": ch, "train_regret": r_tr, "eval_regret": float(np.mean(tot / pb.best.values - 1))})
    ts = pd.DataFrame(out); ts["chosen_on_train"] = (ts.moderate == (np.inf if rep["rule"]["batch_moderate_contention"] is None else rep["rule"]["batch_moderate_contention"])) & (ts.hotspot == (np.inf if rep["rule"]["batch_hotspot_contention"] is None else rep["rule"]["batch_hotspot_contention"]))
    ts.to_csv(os.path.join(a.out, "tables", f"{tag}threshold_sensitivity.csv"), index=False)
    sw = ev[ev.strategy.str.startswith("hybrid_w")]
    if len(sw):
        m = sw.merge(pb[KEY + ["best"]], on=KEY); m["ratio"] = m.total_ms / m.best; h = m.groupby("strategy").ratio.mean().rename("eval_total_over_oracle").reset_index()
        h["train_total_over_oracle"] = h.strategy.map(rep["hybrid"]["all"]) if rep.get("hybrid") else np.nan; h["chosen_on_train"] = h.strategy == (rep["hybrid"]["best"] if rep.get("hybrid") else None)
        h.to_csv(os.path.join(a.out, "tables", f"{tag}hybrid_threshold_sensitivity.csv"), index=False)
    print(f"default kernel (train): {default}"); print(summ.round(3).to_string(index=False)); print(ts.sort_values("train_regret").head(5).round(3).to_string(index=False))
if __name__ == "__main__":
    main()
