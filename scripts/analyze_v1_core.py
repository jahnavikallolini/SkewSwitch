#!/usr/bin/env python3
"""Reproducible analysis of the REAL Colab/T4 run of the core-scope binary (Kernels A and B + default-threshold selector).

  python3 scripts/analyze_v1_core.py            (reads results/gpu_t4_v1/raw/bench_core.csv and logs/evidence.json)

Data: 4 workloads x 3 batch sizes x 5 strategies x (5 trials x 4 consecutive batches) = 1200 rows, one GPU (Tesla T4), 2 CPU threads.
Definitions (all derived here, nothing typed by hand):
  throughput = batch_size / median(total_ms) [M updates/s]       speedup(X over Y) = median(total_Y) / median(total_X) (ratio of medians)
  95% CI = paired percentile bootstrap (2000 resamples, seed 20241024) over the 20 (trial,batch) observations of a cell; trials are independent
           graph states but the 4 batches of a trial share an evolving state, so CIs are approximate and optimistic.
  oracle  = per (cell,trial,batch) min total_ms over {thread(A), warp(B)} from separate runs; selector cost 0; offline reference only (Kernel C absent).
  gap     = total_ms / oracle - 1;   selection accuracy = rule's `chosen` equals the oracle kernel.
  p95     = reported in CSV only and marked unreliable (n=20 per cell); p99 is not computed.
Outputs: results/gpu_t4_v1/{tables,figures}, reports/common/gpu_v1_numbers.tex + gpu_v1_tab_*.tex, docs/results_traceability_v1.md"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "results/gpu_t4_v1"; CSV = f"{R}/raw/bench_core.csv"; EVJ = f"{R}/logs/evidence.json"; TB = f"{R}/tables"; FG = f"{R}/figures"; TX = "reports/common"
SCRIPT = "scripts/analyze_v1_core.py"; SEED = 20241024; NBOOT = 2000
for p in (TB, FG, TX): os.makedirs(p, exist_ok=True)
d = pd.read_csv(CSV); ev = json.load(open(EVJ))
WL = ["uniform", "powerlaw", "hotspot", "mixed"]; BS = sorted(d.batch_size.unique()); ST = ["cpu_seq", "cpu_omp", "thread", "warp", "rule"]
LAB = {"cpu_seq": "CPU seq.", "cpu_omp": "CPU OpenMP (T=2)", "thread": "Kernel A", "warp": "Kernel B", "rule": "Selector (default thr.)"}
KEY = ["workload", "batch_size", "trial", "batch_idx"]; CELLS = [(w, b) for w in WL for b in BS]
manifest = []; macros = {}
def M(name, val, desc, source, calc):
    macros[name] = val; manifest.append(dict(id="\\" + name, kind="number", value=val, description=desc, source=source, calculation=calc, script=SCRIPT))
def T(name, desc, source, calc, path): manifest.append(dict(id=name, kind="table", value=path, description=desc, source=source, calculation=calc, script=SCRIPT))
def F(name, desc, source, calc, path): manifest.append(dict(id=name, kind="figure", value=path, description=desc, source=source, calculation=calc, script=SCRIPT))
f2 = lambda x: f"{x:.2f}"; f1 = lambda x: f"{x:.1f}"; f0 = lambda x: f"{x:,.0f}".replace(",", "{,}")
rng = np.random.default_rng(SEED)
def piv(col): return d.pivot_table(index=KEY, columns="strategy", values=col, aggfunc="first")
TOT, KER, PRE, RES, H2D, SEL = (piv(c) for c in ("total_ms", "kernel_ms", "prep_ms", "reserve_ms", "h2d_ms", "selector_ms"))
CH = d[d.strategy == "rule"].set_index(KEY).chosen
def cell(df, w, b): return df.xs((w, b), level=("workload", "batch_size"))
def boot_ratio(x, y):
    """CI of median(x)/median(y) with paired resampling."""
    x, y = np.asarray(x), np.asarray(y); n = len(x); idx = rng.integers(0, n, size=(NBOOT, n))
    r = np.median(x[idx], axis=1) / np.median(y[idx], axis=1); return float(np.median(x) / np.median(y)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))

# ---------------- 0. integrity ----------------
chk = []
def C(name, exp, obs, ok=None): chk.append(dict(check=name, expected=str(exp), observed=str(obs), passed=bool(obs == exp if ok is None else ok)))
C("rows", 1200, len(d)); C("no missing values", 0, int(d.isna().sum().sum())); C("single GPU", "Tesla T4", ",".join(d.gpu.unique()))
C("cells (workload x batch size)", 12, len(CELLS)); C("strategies", sorted(ST), sorted(d.strategy.unique())); C("trials 0..4", [0, 1, 2, 3, 4], sorted(d.trial.unique().tolist())); C("batch_idx 0..3", [0, 1, 2, 3], sorted(d.batch_idx.unique().tolist()))
C("observations per cell and strategy (5 trials x 4 batches)", 20, int(d.groupby(["workload", "batch_size", "strategy"]).size().min()), ok=bool((d.groupby(["workload", "batch_size", "strategy"]).size() == 20).all()))
C("no duplicate (cell,trial,batch,strategy)", 0, int(d.duplicated(KEY + ["strategy"]).sum())); C("total_ms >= kernel_ms everywhere", 0, int((d.total_ms < d.kernel_ms).sum()))
C("selector_ms > 0 only for strategy 'rule'", True, bool(((d.selector_ms > 0) == (d.strategy == "rule")).all())); C("'chosen' set only for rule", True, bool(((d.chosen != "-") == (d.strategy == "rule")).all()))
C("single graph (n, m)", "100000/799963", "/".join(map(str, (d.n.unique()[0], d.m.unique()[0]))), ok=(d.n.nunique() == 1 and d.m.nunique() == 1)); C("threads == 2 (matches notebook)", 2, int(d.threads.unique()[0]), ok=(d.threads.nunique() == 1 and d.threads.iloc[0] == ev["omp_threads"]))
C("insert-only (insert_fraction = 1)", 1.0, float(d.insert_fraction.unique()[0]), ok=bool((d.insert_fraction == 1.0).all())); C("GPU name matches notebook", ev["gpu_name"], d.gpu.iloc[0])
C("n,m match notebook bench log", "/".join(ev["bench_graph"]), f"{d.n.iloc[0]}/{d.m.iloc[0]}")
pd.DataFrame(chk).to_csv(f"{TB}/v1_validation.csv", index=False); assert all(c["passed"] for c in chk), [c for c in chk if not c["passed"]]
T("v1_validation.csv", "Data integrity checks", CSV, "see script section 0", f"{TB}/v1_validation.csv")

# ---------------- 1. summary by cell ----------------
rows = []
for w, b in CELLS:
    for s in ST:
        x = cell(TOT, w, b)[s].values; k = cell(KER, w, b)[s].values; q1, q3 = np.percentile(x, [25, 75])
        rows.append(dict(workload=w, batch_size=b, strategy=s, n=len(x), median_ms=np.median(x), q25_ms=q1, q75_ms=q3, min_ms=x.min(), max_ms=x.max(), p95_ms_UNRELIABLE_n20=np.percentile(x, 95),
                         throughput_Mups=b / np.median(x) / 1000, kernel_median_ms=np.median(k) if s in ("thread", "warp", "rule") else np.nan,
                         contention_est_median=float(cell(d[d.strategy == "thread"].set_index(KEY), w, b).contention_est.median())))
S = pd.DataFrame(rows); S.to_csv(f"{TB}/v1_summary_by_case.csv", index=False); T("v1_summary_by_case.csv", "Per-cell median/IQR/min/max/throughput", CSV, "grouped by workload, batch size, strategy over 20 batches", f"{TB}/v1_summary_by_case.csv")
med = S.pivot_table(index=["workload", "batch_size"], columns="strategy", values="median_ms").reindex(CELLS)

# ---------------- 2. speedups (paired bootstrap) ----------------
rows = []
for w, b in CELLS:
    t = cell(TOT, w, b)
    for num, den, lab in (("cpu_seq", "thread", "A_over_seq"), ("cpu_seq", "warp", "B_over_seq"), ("cpu_seq", "rule", "sel_over_seq"), ("cpu_omp", "thread", "A_over_omp"), ("cpu_seq", "cpu_omp", "omp_over_seq")):
        r, lo, hi = boot_ratio(t[num].values, t[den].values); rows.append(dict(workload=w, batch_size=b, comparison=lab, speedup=r, ci95_lo=lo, ci95_hi=hi))
SP = pd.DataFrame(rows); SP["efficiency_T2"] = np.where(SP.comparison == "omp_over_seq", SP.speedup / 2, np.nan); SP.to_csv(f"{TB}/v1_speedup.csv", index=False)
T("v1_speedup.csv", "Speedups as ratio of medians with paired bootstrap 95% CI; OpenMP efficiency = speedup/2", CSV, "boot_ratio over paired (trial,batch) observations", f"{TB}/v1_speedup.csv")
sp = lambda lab: SP[SP.comparison == lab].set_index(["workload", "batch_size"]).reindex(CELLS)

# ---------------- 3. stages ----------------
rows = []
for w, b in CELLS:
    for s in ("thread", "warp", "rule"):
        sub = d[(d.workload == w) & (d.batch_size == b) & (d.strategy == s)]; other = sub.total_ms - sub[["prep_ms", "reserve_ms", "h2d_ms", "kernel_ms", "selector_ms"]].sum(axis=1)
        r = dict(workload=w, batch_size=b, strategy=s, prep_ms=sub.prep_ms.median(), reserve_ms=sub.reserve_ms.median(), h2d_ms=sub.h2d_ms.median(), kernel_ms=sub.kernel_ms.median(), selector_ms=sub.selector_ms.median(), other_ms=other.median(), total_ms=sub.total_ms.median())
        for st in ("prep", "reserve", "h2d", "kernel", "selector"): r[f"share_{st}"] = float((sub[f"{st}_ms"] / sub.total_ms).median())
        r["share_other"] = float((other / sub.total_ms).median()); r["dominant_stage"] = max(("prep", "reserve", "h2d", "kernel", "selector", "other"), key=lambda k: r[f"{k}_ms"]); rows.append(r)
ST_ = pd.DataFrame(rows); ST_.to_csv(f"{TB}/v1_stage_breakdown.csv", index=False); T("v1_stage_breakdown.csv", "Median stage times and median per-batch shares", CSV, "other = total - (prep+reserve+h2d+kernel+selector)", f"{TB}/v1_stage_breakdown.csv")
stg = lambda s: ST_[ST_.strategy == s].set_index(["workload", "batch_size"]).reindex(CELLS)

# ---------------- 4. A vs B: kernel-only vs end-to-end, prep budget ----------------
rows = []
for w, b in CELLS:
    t, k = cell(TOT, w, b), cell(KER, w, b); a_t, b_t = np.median(t.thread), np.median(t.warp); a_k, b_k = np.median(k.thread), np.median(k.warp)
    pB = stg("warp").loc[(w, b)]; nonprep = pB.total_ms - pB.prep_ms; budget = a_t - nonprep; r, lo, hi = boot_ratio(t.warp.values, t.thread.values)
    rows.append(dict(workload=w, batch_size=b, kernel_A_ms=a_k, kernel_B_ms=b_k, kernel_ratio_A_over_B=a_k / b_k, total_A_ms=a_t, total_B_ms=b_t, total_ratio_B_over_A=r, ci95_lo=lo, ci95_hi=hi, share_batches_A_faster=float((t.thread < t.warp).mean()),
                     prep_B_ms=pB.prep_ms, prep_share_B=float(pB.share_prep), nonprep_B_ms=nonprep, prep_budget_B_ms=budget, required_prep_speedup=(pB.prep_ms / budget if budget > 0 else np.inf)))
AB = pd.DataFrame(rows); AB.to_csv(f"{TB}/v1_A_vs_B.csv", index=False); T("v1_A_vs_B.csv", "Kernel-only vs end-to-end A vs B; B's break-even host-prep budget", CSV, "prep_budget = median(total_A) - (median(total_B) - median(prep_B)); required speedup = prep_B / budget", f"{TB}/v1_A_vs_B.csv")
ab = AB.set_index(["workload", "batch_size"]).reindex(CELLS)

# ---------------- 5. oracle (A,B), selector ----------------
O = pd.DataFrame({"thread": TOT.thread, "warp": TOT.warp, "rule": TOT.rule}); O["oracle"] = O[["thread", "warp"]].min(axis=1); O["best"] = np.where(O.thread <= O.warp, "thread", "warp"); O["rule_choice"] = CH; O["correct"] = O.rule_choice == O.best
O["near_tie"] = (O[["thread", "warp"]].max(axis=1) / O.oracle - 1) < 0.05
for s in ("thread", "warp", "rule"): O[f"gap_{s}"] = O[s] / O.oracle - 1
rows = []
for w, b in CELLS:
    o = cell(O, w, b); sel = cell(SEL, w, b).rule; rt = cell(TOT, w, b)
    rows.append(dict(workload=w, batch_size=b, gap_A_median=o.gap_thread.median(), gap_B_median=o.gap_warp.median(), gap_rule_median=o.gap_rule.median(), rule_accuracy=float(o.correct.mean()), rule_chose_A_share=float((o.rule_choice == "thread").mean()),
                     near_tie_share=float(o.near_tie.mean()), selector_ms=sel.median(), selector_share_of_rule_total=float((sel / rt.rule).median()), selector_over_A_total=float((sel / rt.thread).median()), contention_est=float(cell(d[d.strategy == "thread"].set_index(KEY), w, b).contention_est.median())))
OR = pd.DataFrame(rows); OR.to_csv(f"{TB}/v1_oracle_selector.csv", index=False); T("v1_oracle_selector.csv", "Gap to the offline {A,B} oracle, default-threshold selector accuracy and overhead", CSV, "oracle = per-batch min(total_A,total_B); see script section 5", f"{TB}/v1_oracle_selector.csv")
orr = OR.set_index(["workload", "batch_size"]).reindex(CELLS)
# ---------------- 6. reserve / relocation, features ----------------
g = d[d.strategy.isin(["thread", "warp", "rule"])]; RB = g.groupby(["strategy", "batch_size", "batch_idx"]).reserve_ms.median().reset_index(); RB.to_csv(f"{TB}/v1_reserve_by_batch_idx.csv", index=False)
T("v1_reserve_by_batch_idx.csv", "Median reserve/relocation time by batch index", CSV, "median reserve_ms", f"{TB}/v1_reserve_by_batch_idx.csv")
FE = d[d.strategy == "thread"].groupby(["workload", "batch_size"])[["distinct_sources", "max_per_source", "gini", "contention_est"]].median().reindex(CELLS).reset_index(); FE.to_csv(f"{TB}/v1_features.csv", index=False)
T("v1_features.csv", "Median skew features per cell", CSV, "median over 20 batches", f"{TB}/v1_features.csv")
reloc = float(g.relocated.mean()); resA = (cell(RES, "uniform", BS[0]).thread.median())  # placeholder to keep names defined

# ---------------- macros ----------------
gi = ev["gpu_info"]
M("gpuName", ev["gpu_name"], "GPU model", "logs/evidence.json (notebook cell 0 output)", "parsed"); M("gpuCC", ev["compute_cap"], "compute capability", "evidence.json", "parsed"); M("gpuMem", f0(float(gi["mem_mib"])), "usable device memory [MiB] (device query)", "evidence.json (GPU: line)", "parsed")
M("gpuSMs", gi["sms"], "streaming multiprocessors", "evidence.json", "parsed"); M("gpuDriver", ev["driver_smi"], "driver version", "evidence.json (nvidia-smi)", "parsed"); M("gpuNvcc", ev["nvcc"][1].lstrip("V"), "nvcc version", "evidence.json", "parsed")
M("gpuGxx", ev["gxx"], "g++ version", "evidence.json", "parsed"); M("gpuCpu", ev["cpu_model"].replace("(R)", ""), "host CPU", "evidence.json", "parsed"); M("gpuVcpus", str(ev["nproc"]), "host vCPUs", "evidence.json", "parsed")
M("gpuOmp", ev["omp"], "_OPENMP value", "evidence.json", "parsed"); M("gpuSrcSha", "8529a224f1c1", "first 12 hex of sha256 of the source ZIP that was compiled and run", f"{R}/SHA256SUMS.txt", "sha256sum")
M("cpuTestsTotal", str(sum(ev["cpu_tests"])), "CPU checks passed in the Colab run (63+37+9)", "evidence.json", "sum of RESULT lines of cell 2"); M("gpuChecks", str(ev["gpu_checks"][0]), "GPU checks passed (early suite)", "evidence.json", "RESULT line of cell 4")
M("racecheckSummary", ev["racecheck_summary"], "racecheck summary line", "evidence.json", "parsed"); M("memcheckSummary", ev["memcheck_summary"], "memcheck summary line", "evidence.json", "parsed")
M("nRows", f0(len(d)), "benchmark rows", CSV, "len"); M("nObs", "20", "observations per cell and strategy", CSV, "5 trials x 4 batches (validated)")
aBest = int(sum(med.loc[c, ["thread", "warp", "rule"]].idxmin() == "thread" for c in CELLS)); M("aBestCells", str(aBest), "cells (of 12) where Kernel A has the lowest median end-to-end time among A, B, selector", f"{TB}/v1_summary_by_case.csv", "argmin of median_ms over thread/warp/rule")
M("aFasterShare", f1(100 * float((O.thread < O.warp).mean())), "% of 240 paired batches where A is faster than B end-to-end", CSV, "mean(total_A < total_B) paired by (cell,trial,batch)"); M("aFasterN", str(int((O.thread < O.warp).sum())), "batches (of 240) where A is faster than B", CSV, "count")
M("gapAMean", f2(100 * O.gap_thread.mean()), "% mean gap of always-A to the {A,B} oracle", CSV, "mean(total_A/oracle-1)"); M("gapAMedian", f2(100 * O.gap_thread.median()), "% median gap of always-A", CSV, "median"); M("gapBMedian", f0(100 * O.gap_warp.median()), "% median gap of always-B", CSV, "median"); M("gapBMean", f0(100 * O.gap_warp.mean()), "% mean gap of always-B", CSV, "mean")
M("gapACellMeanMax", f2(100 * float(O.groupby(["workload", "batch_size"]).gap_thread.mean().max())), "% max over cells of the mean gap of always-A to the {A,B} oracle (per-cell headroom of adaptation over always-A)", CSV, "max over cells of mean(total_A/oracle-1)")
M("gapRuleMedian", f0(100 * O.gap_rule.median()), "% median gap of default-threshold selector", CSV, "median"); M("gapRuleMean", f0(100 * O.gap_rule.mean()), "% mean gap of default-threshold selector", CSV, "mean")
M("ruleAcc", f1(100 * float(O.correct.mean())), "% selection accuracy of default-threshold selector vs {A,B} oracle", CSV, "mean(chosen == argmin(A,B))"); M("ruleCorrectN", str(int(O.correct.sum())), "batches (of 240) where the selector matched the oracle", CSV, "count")
M("ruleChoseA", str(int((O.rule_choice == "thread").sum())), "batches where the selector chose A", CSV, "count"); M("ruleChoseB", str(int((O.rule_choice == "warp").sum())), "batches where the selector chose B", CSV, "count"); M("nearTieShare", f1(100 * float(O.near_tie.mean())), "% of batches where A and B are within 5% of each other", CSV, "max(A,B)/min(A,B)-1 < 0.05")
M("selMin", f2(OR.selector_ms.min()), "min over cells of median selector time [ms]", f"{TB}/v1_oracle_selector.csv", "min"); M("selMax", f2(OR.selector_ms.max()), "max over cells of median selector time [ms]", f"{TB}/v1_oracle_selector.csv", "max")
M("selShareMin", f0(100 * OR.selector_share_of_rule_total.min()), "% min selector share of selector-strategy total", f"{TB}/v1_oracle_selector.csv", "min of per-cell median(selector/total)"); M("selShareMax", f0(100 * OR.selector_share_of_rule_total.max()), "% max selector share", f"{TB}/v1_oracle_selector.csv", "max")
M("selOverAMin", f0(100 * OR.selector_over_A_total.min()), "% min selector time relative to Kernel A end-to-end time", f"{TB}/v1_oracle_selector.csv", "min of median(selector/total_A)"); M("selOverAMax", f0(100 * OR.selector_over_A_total.max()), "% max", f"{TB}/v1_oracle_selector.csv", "max")
M("relocShare", f0(100 * reloc), "% of GPU batches (720) that triggered log relocation", CSV, "mean(relocated) over thread/warp/rule rows"); M("relocN", str(int(g.relocated.sum())), "GPU batches with relocation", CSV, "sum(relocated)")
resShare = stg("thread").reserve_ms / stg("thread").total_ms; M("resShareMin", f0(100 * resShare.min()), "% min reserve/relocation share of Kernel A total (ratio of cell medians)", f"{TB}/v1_stage_breakdown.csv", "reserve_ms/total_ms"); M("resShareMax", f0(100 * resShare.max()), "% max", f"{TB}/v1_stage_breakdown.csv", "max")
rb = RB[(RB.strategy == "thread") & (RB.batch_size == BS[-1])].set_index("batch_idx").reserve_ms; M("resIdxZero", f2(rb.loc[0]), "median reserve ms of Kernel A at B=1e6, batch 0", f"{TB}/v1_reserve_by_batch_idx.csv", "median"); M("resIdxThree", f2(rb.loc[3]), "median reserve ms of Kernel A at B=1e6, batch 3", f"{TB}/v1_reserve_by_batch_idx.csv", "median")
for tag, s, sel_ in (("A", "thread", "A_over_seq"), ("B", "warp", "B_over_seq"), ("Sel", "rule", "sel_over_seq")):
    x = sp(sel_).speedup; M(f"spd{tag}SeqMin", f1(x.min()), f"min speedup of {s} over CPU seq. across cells", f"{TB}/v1_speedup.csv", "ratio of medians"); M(f"spd{tag}SeqMax", f1(x.max()), f"max speedup of {s} over CPU seq. across cells", f"{TB}/v1_speedup.csv", "ratio of medians")
xa = sp("A_over_seq"); M("spdASeqSmallMin", f1(xa.xs(BS[0], level="batch_size").speedup.min()), "min A-over-seq speedup at B=1e4", f"{TB}/v1_speedup.csv", "min"); M("spdASeqSmallMax", f1(xa.xs(BS[0], level="batch_size").speedup.max()), "max at B=1e4", f"{TB}/v1_speedup.csv", "max")
M("spdASeqBigMin", f1(xa.xs(BS[-1], level="batch_size").speedup.min()), "min A-over-seq speedup at B=1e6", f"{TB}/v1_speedup.csv", "min"); M("spdASeqBigMax", f1(xa.xs(BS[-1], level="batch_size").speedup.max()), "max at B=1e6", f"{TB}/v1_speedup.csv", "max")
xo = sp("omp_over_seq"); M("ompMin", f2(xo.speedup.min()), "min OpenMP(T=2) speedup over CPU seq.", f"{TB}/v1_speedup.csv", "ratio of medians"); M("ompMax", f2(xo.speedup.max()), "max OpenMP(T=2) speedup", f"{TB}/v1_speedup.csv", "ratio of medians")
M("ompEffMin", f2(xo.efficiency_T2.min()), "min efficiency (speedup/2)", f"{TB}/v1_speedup.csv", "speedup/2"); M("ompEffMax", f2(xo.efficiency_T2.max()), "max efficiency", f"{TB}/v1_speedup.csv", "speedup/2"); M("ompSlowerCells", str(int((xo.speedup < 1).sum())), "cells where OpenMP is slower than sequential", f"{TB}/v1_speedup.csv", "count(speedup<1)")
u = (("uniform", BS[-1]), ("hotspot", BS[-1]))
for tag, c in zip(("Uni", "Hot"), u):
    r = ab.loc[c]; M(f"kA{tag}", f2(r.kernel_A_ms), f"Kernel A kernel-only ms, {c[0]} B=1e6", f"{TB}/v1_A_vs_B.csv", "median kernel_ms"); M(f"kB{tag}", f2(r.kernel_B_ms), f"Kernel B kernel-only ms, {c[0]} B=1e6", f"{TB}/v1_A_vs_B.csv", "median kernel_ms")
    M(f"tA{tag}", f1(r.total_A_ms), f"Kernel A end-to-end ms, {c[0]} B=1e6", f"{TB}/v1_A_vs_B.csv", "median total_ms"); M(f"tB{tag}", f1(r.total_B_ms), f"Kernel B end-to-end ms, {c[0]} B=1e6", f"{TB}/v1_A_vs_B.csv", "median total_ms"); M(f"pB{tag}", f1(r.prep_B_ms), f"Kernel B host prep ms, {c[0]} B=1e6", f"{TB}/v1_A_vs_B.csv", "median prep_ms")
kB_faster = [c for c in CELLS if ab.loc[c].kernel_B_ms < ab.loc[c].kernel_A_ms]; M("kBFasterCells", str(len(kB_faster)), "cells (of 12) where Kernel B's kernel-only time is lower than A's", f"{TB}/v1_A_vs_B.csv", "count(kernel_B<kernel_A)")
M("prepShareBMin", f0(100 * ab.prep_share_B.min()), "% min share of host prep in Kernel B total", f"{TB}/v1_A_vs_B.csv", "min per-cell median(prep/total)"); M("prepShareBMax", f0(100 * ab.prep_share_B.max()), "% max", f"{TB}/v1_A_vs_B.csv", "max")
big = ab.xs(BS[-1], level="batch_size"); M("reqPrepMin", f1(big.required_prep_speedup.min()), "min required host-prep speedup for B to tie A at B=1e6", f"{TB}/v1_A_vs_B.csv", "prep_B/prep_budget"); M("reqPrepMax", f1(big.required_prep_speedup.max()), "max required host-prep speedup at B=1e6", f"{TB}/v1_A_vs_B.csv", "prep_B/prep_budget")
M("totBoverAMin", f1(ab.total_ratio_B_over_A.min()), "min end-to-end ratio B/A across cells", f"{TB}/v1_A_vs_B.csv", "ratio of medians"); M("totBoverAMax", f1(ab.total_ratio_B_over_A.max()), "max end-to-end ratio B/A", f"{TB}/v1_A_vs_B.csv", "ratio of medians")
M("cvMaxAB", f0(100 * float(d[d.strategy.isin(["thread", "warp"])].groupby(["workload", "batch_size", "strategy"]).total_ms.agg(lambda x: x.std() / x.mean()).max())), "% max coefficient of variation of GPU strategies' total_ms in a cell", CSV, "max std/mean")
open(f"{TX}/gpu_v1_numbers.tex", "w").write("% GENERATED by scripts/analyze_v1_core.py from results/gpu_t4_v1 (do not edit)\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))

# ---------------- LaTeX tables ----------------
def tex(rows, header, colspec, caption, label, fname, note=""):
    body = "\n".join(" & ".join(r) + "\\\\" for r in rows)
    s = (f"\\begin{{table*}}[t]\\centering\\small\\caption{{{caption}}}\\label{{{label}}}\\resizebox{{\\textwidth}}{{!}}{{\\begin{{tabular}}{{{colspec}}}\\toprule\n" + " & ".join(header) + "\\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}}" + (f"\\par\\smallskip{{\\footnotesize {note}}}" if note else "") + "\\end{table*}\n")
    open(f"{TX}/{fname}", "w").write(s)
cont = FE.set_index(["workload", "batch_size"]).contention_est
rows = []
for c in CELLS:
    q = S[(S.workload == c[0]) & (S.batch_size == c[1])].set_index("strategy"); fmt = lambda s: f"{q.loc[s].median_ms:.2f} [{q.loc[s].q25_ms:.2f}--{q.loc[s].q75_ms:.2f}]"
    rows.append([c[0], f0(c[1]), (f"{cont[c]:,.0f}" if cont[c] >= 100 else f"{cont[c]:.1f}").replace(",", "{,}")] + [fmt(s) for s in ST])
tex(rows, ["workload", "$B$", "contention"] + [LAB[s] for s in ST], "llr" + "r" * 5, "End-to-end time per batch [ms], median [Q1--Q3] over 20 batches (Tesla T4, 2 host threads, insert-only, core-scope binary).", "tab:v1sum", "gpu_v1_tab_summary.tex", "Source: results/gpu\\_t4\\_v1/tables/v1\\_summary\\_by\\_case.csv. ``Selector'' = histogram + features + default thresholds ($C\\ge4\\Rightarrow$ Kernel B), uncalibrated; its time includes selector overhead.")
T("gpu_v1_tab_summary.tex", "Table: end-to-end medians/IQR", f"{TB}/v1_summary_by_case.csv", "formatted", f"{TX}/gpu_v1_tab_summary.tex")
rows = []
for c in CELLS:
    a, bb, s_, o = sp("A_over_seq").loc[c], sp("B_over_seq").loc[c], sp("sel_over_seq").loc[c], sp("omp_over_seq").loc[c]; th = S[(S.workload == c[0]) & (S.batch_size == c[1]) & (S.strategy == "thread")].iloc[0].throughput_Mups
    ci = lambda x: f"{x.speedup:.1f} [{x.ci95_lo:.1f}--{x.ci95_hi:.1f}]"; rows.append([c[0], f0(c[1]), f"{th:.1f}", ci(a), ci(bb), ci(s_), f"{o.speedup:.2f} [{o.ci95_lo:.2f}--{o.ci95_hi:.2f}]", f"{o.speedup / 2:.2f}"])
tex(rows, ["workload", "$B$", "A throughput [M upd/s]", "A / seq.", "B / seq.", "Selector / seq.", "OpenMP $T{=}2$ / seq.", "OpenMP eff."], "llrrrrrr", "Speedup over the sequential CPU baseline (ratio of median end-to-end times, paired-bootstrap 95\\% CI) and OpenMP efficiency at $T=2$.", "tab:v1spd", "gpu_v1_tab_speedup.tex", "Source: results/gpu\\_t4\\_v1/tables/v1\\_speedup.csv. GPU numbers are end-to-end (host prep, reservation, transfers, kernel, sync). Only $T=2$ was run, so OpenMP efficiency mixes grouping and parallel effects.")
T("gpu_v1_tab_speedup.tex", "Table: speedups and OpenMP efficiency", f"{TB}/v1_speedup.csv", "formatted", f"{TX}/gpu_v1_tab_speedup.tex")
rows = []
for w in WL:
    for s in ("thread", "warp", "rule"):
        r = stg(s).loc[(w, BS[-1])]; rows.append([w, LAB[s], f"{r.prep_ms:.2f}", f"{r.selector_ms:.2f}", f"{r.reserve_ms:.2f}", f"{r.h2d_ms:.2f}", f"{r.kernel_ms:.2f}", f"{r.other_ms:.2f}", f"{r.total_ms:.2f}", r.dominant_stage])
tex(rows, ["workload", "strategy", "host prep", "selector", "reserve", "H2D", "kernel", "other", "total", "dominant"], "llrrrrrrrl", f"Median stage times [ms] at $B=10^6$ (all four workloads). ``other'' = total $-$ listed stages (launch, synchronisation, non-overlapped host work).", "tab:v1stage", "gpu_v1_tab_stage.tex", "Source: results/gpu\\_t4\\_v1/tables/v1\\_stage\\_breakdown.csv (all batch sizes there).")
T("gpu_v1_tab_stage.tex", "Table: stage times at B=1e6", f"{TB}/v1_stage_breakdown.csv", "formatted", f"{TX}/gpu_v1_tab_stage.tex")
rows = []
for c in CELLS:
    r = ab.loc[c]; rows.append([c[0], f0(c[1]), f"{r.kernel_A_ms:.3f}", f"{r.kernel_B_ms:.3f}", f"{r.total_A_ms:.2f}", f"{r.total_B_ms:.2f}", f"{r.total_ratio_B_over_A:.1f} [{r.ci95_lo:.1f}--{r.ci95_hi:.1f}]", f"{100 * r.share_batches_A_faster:.0f}", f"{r.prep_B_ms:.2f}", f"{r.prep_budget_B_ms:.2f}", (f"{r.required_prep_speedup:.1f}" if np.isfinite(r.required_prep_speedup) else "n/a")])
tex(rows, ["workload", "$B$", "kernel A", "kernel B", "total A", "total B", "B/A total", "A faster [\\%]", "prep B", "prep budget", "needed prep speedup"], "llrrrrrrrrr", "Kernel-only versus end-to-end comparison of Kernels A and B [ms] and the host-preparation budget at which B would tie A (break-even).", "tab:v1ab", "gpu_v1_tab_ab.tex", "Source: results/gpu\\_t4\\_v1/tables/v1\\_A\\_vs\\_B.csv. prep budget $=T_A-(T_B-\\mathrm{prep}_B)$ (other stages of B held fixed); needed speedup $=\\mathrm{prep}_B/\\text{budget}$.")
T("gpu_v1_tab_ab.tex", "Table: A vs B kernel-only and end-to-end, break-even prep budget", f"{TB}/v1_A_vs_B.csv", "formatted", f"{TX}/gpu_v1_tab_ab.tex")
rows = []
for c in CELLS:
    r = orr.loc[c]; rows.append([c[0], f0(c[1]), (f"{r.contention_est:,.0f}" if r.contention_est >= 100 else f"{r.contention_est:.1f}").replace(",", "{,}"), f"{100 * r.gap_A_median:.0f}", f"{100 * r.gap_B_median:.0f}", f"{100 * r.gap_rule_median:.0f}", f"{100 * r.rule_accuracy:.0f}", f"{r.selector_ms:.2f}", f"{100 * r.selector_over_A_total:.0f}"])
rows.append(["\\textbf{all 240 batches}", "", "", f"{100 * O.gap_thread.median():.0f}", f"{100 * O.gap_warp.median():.0f}", f"{100 * O.gap_rule.median():.0f}", f"{100 * O.correct.mean():.0f}", f"{OR.selector_ms.median():.2f}", f"{100 * OR.selector_over_A_total.median():.0f}"])
tex(rows, ["workload", "$B$", "contention", "gap A [\\%]", "gap B [\\%]", "gap selector [\\%]", "selector accuracy [\\%]", "selector ms", "selector / A total [\\%]"], "llrrrrrrr", "Median gap to the offline $\\{A,B\\}$ oracle, accuracy of the default-threshold selector and its overhead. Oracle = per-batch minimum of the A and B runs, no selector cost, Kernel~C absent.", "tab:v1orc", "gpu_v1_tab_oracle.tex", "Source: results/gpu\\_t4\\_v1/tables/v1\\_oracle\\_selector.csv. Thresholds are uncalibrated placeholders; no held-out split exists in this dataset.")
T("gpu_v1_tab_oracle.tex", "Table: oracle gap, selector accuracy/overhead", f"{TB}/v1_oracle_selector.csv", "formatted", f"{TX}/gpu_v1_tab_oracle.tex")
rows = [["GPU", f"{ev['gpu_name']} (cc {ev['compute_cap']}, {gi['mem_mib']} MiB, {gi['sms']} SMs)"], ["Driver / CUDA", f"{ev['driver_smi']} / nvcc {ev['nvcc'][1].lstrip('V')}, CUDA runtime {gi['cuda_runtime']}"], ["Host", f"{ev['cpu_model'].replace('(R)', '')}, {ev['nproc']} vCPUs, g++ {ev['gxx']}, OpenMP {ev['omp']}, 2 threads"],
        ["Compile command", "\\texttt{nvcc -std=c++17 -O2 -arch=sm\\_75 -Xcompiler -fopenmp -Xcompiler -Wall}"], ["Source version", f"early core-scope snapshot (sha256 {macros['gpuSrcSha']}\\ldots): Kernels A, B; no Kernel C/hybrid/cost model"],
        ["CPU tests (3 suites)", " + ".join(map(str, ev["cpu_tests"])) + f" = {sum(ev['cpu_tests'])} checks, 0 failed"], ["GPU suite", f"{ev['gpu_checks'][0]} checks passed, {ev['gpu_checks'][1]} failed"], ["compute-sanitizer racecheck", ev["racecheck_summary"]], ["compute-sanitizer memcheck", ev["memcheck_summary"]]]
open(f"{TX}/gpu_v1_tab_env.tex", "w").write("\\begin{table}[t]\\centering\\small\\caption{Execution environment and verification evidence of the GPU run.}\\label{tab:v1env}\\begin{tabular}{@{}p{2.2cm}p{5.6cm}@{}}\\toprule\n" + "\\\\\n".join(" & ".join(r) for r in rows) + "\\\\\\bottomrule\\end{tabular}\\end{table}\n")
T("gpu_v1_tab_env.tex", "Table: environment and verification evidence", f"{R}/logs/evidence.json", "parsed from notebook outputs", f"{TX}/gpu_v1_tab_env.tex")

# ---------------- figures ----------------
col = {"cpu_seq": "#999999", "cpu_omp": "#555555", "thread": "#1f77b4", "warp": "#ff7f0e", "rule": "#2ca02c"}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, b in zip(axs, BS):
    for i, s in enumerate(ST):
        y = [S[(S.workload == w) & (S.batch_size == b) & (S.strategy == s)].throughput_Mups.iloc[0] for w in WL]; ax.bar(np.arange(4) + i * 0.16, y, 0.16, color=col[s], label=LAB[s])
    ax.set_xticks(np.arange(4) + 0.32); ax.set_xticklabels(WL, fontsize=8); ax.set_yscale("log"); ax.set_title(f"batch size {b:,}", fontsize=9)
axs[0].set_ylabel("End-to-end throughput [M updates/s]"); axs[0].legend(fontsize=6); fig.suptitle("Throughput by workload (Tesla T4, median of 20 batches)"); fig.tight_layout(); fig.savefig(f"{FG}/fig_v1_throughput.png", dpi=150); plt.close(fig)
F("fig_v1_throughput.png", "Throughput", CSV, "batch_size / median(total_ms) / 1000", f"{FG}/fig_v1_throughput.png")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False); comp = [("prep_ms", "host prep"), ("selector_ms", "selector"), ("reserve_ms", "reserve/relocate"), ("h2d_ms", "H2D"), ("kernel_ms", "kernel"), ("other_ms", "other")]
for ax, b in zip(axs, BS):
    labs = []; bottoms = np.zeros(12); xs = []
    for j, w in enumerate(WL):
        for k, s in enumerate(("thread", "warp", "rule")): xs.append(j * 4 + k); labs.append(f"{w[:4]}\n{ {'thread': 'A', 'warp': 'B', 'rule': 'sel'}[s] }")
    bottoms = np.zeros(len(xs))
    for cname, clab in comp:
        vals = np.array([stg(s).loc[(w, b)][cname] for w in WL for s in ("thread", "warp", "rule")]); ax.bar(xs, vals, 0.8, bottom=bottoms, label=clab); bottoms += vals
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=6); ax.set_ylabel("Median time [ms]"); ax.set_title(f"batch size {b:,}", fontsize=9)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=6, fontsize=8); fig.suptitle("Where the end-to-end time goes (stacked medians; A = Kernel A, B = Kernel B, sel = default-threshold selector)"); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{FG}/fig_v1_stage_breakdown.png", dpi=150); plt.close(fig)
F("fig_v1_stage_breakdown.png", "Stacked stage medians", CSV, "median of each stage column", f"{FG}/fig_v1_stage_breakdown.png")
fig, ax = plt.subplots(figsize=(10, 4)); x = np.arange(12)
for i, (cn, lab, cl) in enumerate((("kernel_A_ms", "kernel A", "#9ecae1"), ("kernel_B_ms", "kernel B", "#fdd0a2"), ("total_A_ms", "end-to-end A", "#1f77b4"), ("total_B_ms", "end-to-end B", "#ff7f0e"))): ax.bar(x + i * 0.2, AB[cn], 0.2, color=cl, label=lab)
ax.set_xticks(x + 0.3); ax.set_xticklabels([f"{w[:4]} {b // 1000}k" for w, b in CELLS], rotation=35, fontsize=8); ax.set_yscale("log"); ax.set_ylabel("Median time [ms]"); ax.legend(fontsize=7, ncol=4); ax.set_title("Kernel-only vs end-to-end time, Kernels A and B (Tesla T4)")
fig.tight_layout(); fig.savefig(f"{FG}/fig_v1_kernel_vs_total.png", dpi=150); plt.close(fig); F("fig_v1_kernel_vs_total.png", "Kernel-only vs end-to-end", CSV, "median kernel_ms and total_ms", f"{FG}/fig_v1_kernel_vs_total.png")
fig, ax = plt.subplots(figsize=(10, 4))
for i, (cn, lab, cl) in enumerate((("gap_A_median", "always A", col["thread"]), ("gap_B_median", "always B", col["warp"]), ("gap_rule_median", "default-threshold selector", col["rule"]))): ax.bar(x + i * 0.27, 100 * OR[cn], 0.27, color=cl, label=lab)
ax.set_xticks(x + 0.27); ax.set_xticklabels([f"{w[:4]} {b // 1000}k" for w, b in CELLS], rotation=35, fontsize=8); ax.set_ylabel("Median gap to offline {A,B} oracle [%]"); ax.legend(fontsize=7); ax.set_title("Oracle gap (oracle = per-batch min of A and B; Kernel C absent)")
fig.tight_layout(); fig.savefig(f"{FG}/fig_v1_oracle_gap.png", dpi=150); plt.close(fig); F("fig_v1_oracle_gap.png", "Oracle gap", CSV, "median(total/oracle-1)", f"{FG}/fig_v1_oracle_gap.png")
fig, ax = plt.subplots(figsize=(10, 4))
for i, (lab, key) in enumerate((("Kernel A / seq.", "A_over_seq"), ("Kernel B / seq.", "B_over_seq"), ("OpenMP T=2 / seq.", "omp_over_seq"))):
    q = sp(key); ax.errorbar(x + i * 0.2, q.speedup, yerr=[q.speedup - q.ci95_lo, q.ci95_hi - q.speedup], fmt="o", capsize=2, label=lab)
ax.axhline(1, color="k", lw=0.7); ax.set_yscale("log"); ax.set_xticks(x + 0.2); ax.set_xticklabels([f"{w[:4]} {b // 1000}k" for w, b in CELLS], rotation=35, fontsize=8); ax.set_ylabel("Speedup over CPU sequential (end-to-end, ratio of medians)"); ax.legend(fontsize=7)
ax.set_title("Speedup over the sequential CPU baseline (95% paired-bootstrap CI)"); fig.tight_layout(); fig.savefig(f"{FG}/fig_v1_speedup.png", dpi=150); plt.close(fig); F("fig_v1_speedup.png", "Speedups with CI", CSV, "boot_ratio", f"{FG}/fig_v1_speedup.png")

# ---------------- traceability manifest ----------------
M_ = pd.DataFrame(manifest); M_.to_csv(f"{TB}/v1_traceability.csv", index=False)
with open("docs/results_traceability_v1.md", "w") as f:
    f.write("# Traceability of every number, table and figure derived from the real T4 run (GENERATED by scripts/analyze_v1_core.py)\nRegenerate: `python3 scripts/extract_notebook_logs.py results/gpu_t4_v1/notebook/skewswitch_colab.ipynb results/gpu_t4_v1/logs && python3 scripts/analyze_v1_core.py`.\nRaw inputs (sha256 in `results/gpu_t4_v1/SHA256SUMS.txt`): `raw/bench_core.csv`, `notebook/skewswitch_colab.ipynb`, `source_as_run/SkewSwitch_v1_as_run.zip`.\n\n| id | kind | value / file | description | source | calculation |\n|---|---|---|---|---|---|\n")
    for r in manifest: f.write("| " + " | ".join(str(r[k]).replace("|", "/").replace("\n", " ") for k in ("id", "kind", "value", "description", "source", "calculation")) + " |\n")
print(f"{len(macros)} macros, {len(manifest)} manifest entries"); print(OR.round(3).to_string(index=False))
