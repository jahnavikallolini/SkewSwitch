#!/usr/bin/env python3
"""Reproducible analysis of the FULL Colab/T4 evaluation of the current repository (train -> calibrate -> held-out eval; insert-only and 60%-insert; OpenMP T=1,2).
  python3 scripts/analyze_v2_eval.py       (reads results/raw/*.csv, config/*.cfg, results/processed/calibration_report*.json, results/tables/*.csv from analyze*.py)
Definitions: throughput = B / median(total_ms) [M updates/s]; speedup = ratio of median end-to-end times, 95% paired percentile bootstrap (2000 resamples, seed 20241025)
over the 20 (trial,batch) observations of a cell (trials independent graph states; 4 batches per trial share an evolving state, so intervals are approximate).
oracle (OFFLINE) = per batch min total_ms over fixed kernels {thread=A, warp=B, block=C} from separate runs, selector cost 0, hybrid excluded; gap = total/oracle-1
(selector strategies INCLUDE their selector time); accuracy = chosen == oracle kernel. default kernel for break-even = argmin mean total over TRAIN rows only.
OpenMP: speedup_T = median(seq_T)/median(omp_T) within the same run; parallel efficiency = median(omp_T1/omp_T2, paired by batch)/2.
Outputs: results/tables/v2_*.csv, results/figures/fig_v2_*.png, reports/common/gpu_v2_numbers.tex + gpu_v2_tab_*.tex, docs/results_traceability_v2.md"""
import json, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "results"; TB = f"{R}/tables"; FG = f"{R}/figures"; TX = "reports/common"; SCRIPT = "scripts/analyze_v2_eval.py"; SEED = 20241025; NB = 2000
for p in (TB, FG, TX): os.makedirs(p, exist_ok=True)
rng = np.random.default_rng(SEED); manifest = []; macros = {}
def M(n, v, desc, src, calc): macros[n] = v; manifest.append(dict(id="\\" + n, kind="number", value=v, description=desc, source=src, calculation=calc, script=SCRIPT))
def TT(n, desc, src, calc, path): manifest.append(dict(id=n, kind="table", value=path, description=desc, source=src, calculation=calc, script=SCRIPT))
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; f0 = lambda x: f"{x:,.0f}".replace(",", "{,}")
KEY = ["workload", "hot", "hot_fraction", "zipf", "insert_fraction", "batch_size", "trial", "batch_idx"]; CASE = ["workload", "hot", "hot_fraction", "zipf", "batch_size"]
FIX = ["thread", "warp", "block"]; SEL = ["fixed_thr", "rule", "model"]; ALL = ["cpu_seq", "cpu_omp", "thread", "warp", "block", "fixed_thr", "rule", "model", "hybrid"]
LAB = {"cpu_seq": "CPU seq.", "cpu_omp": "CPU OpenMP", "thread": "Kernel A", "warp": "Kernel B", "block": "Kernel C", "fixed_thr": "Fixed-thr. selector", "rule": "Calibrated rule", "model": "Cost-model selector", "hybrid": "Hybrid"}
def load(name): return pd.read_csv(f"{R}/raw/{name}.csv")
def label(r):
    w = r.workload
    if w in ("hotspot", "mixed", "moving", "burst", "alternating"): return f"{w} h={int(r.hot)} p={r.hot_fraction:g}"
    if w == "powerlaw": return f"powerlaw a={r.zipf:g}"
    if w == "community": return f"community size={int(r.hot)} p={r.hot_fraction:g}"
    return w
def piv(d, col): return d[d.strategy.isin(ALL)].pivot_table(index=KEY, columns="strategy", values=col, aggfunc="first")
def boot(x, y):
    x, y = np.asarray(x), np.asarray(y); n = len(x); i = rng.integers(0, n, size=(NB, n)); r = np.median(x[i], axis=1) / np.median(y[i], axis=1); return float(np.median(x) / np.median(y)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))
E = load("eval"); EM = load("eval_mixed"); TR = load("train"); TRM = load("train_mixed")
# ---------------- integrity ----------------
chk = []
def C(n, exp, obs, ok=None): chk.append(dict(check=n, expected=str(exp), observed=str(obs), passed=bool(obs == exp if ok is None else ok)))
for nm, d, split, insf, gs, ncase, nB in (("train", TR, "train", 1.0, 1, 18, 3), ("train_mixed", TRM, "train", 0.6, 1, 18, 3), ("eval", E, "eval", 1.0, 2, 18, 2), ("eval_mixed", EM, "eval", 0.6, 2, 18, 2)):
    C(f"{nm}: split", split, ",".join(d.split.unique())); C(f"{nm}: single GPU Tesla T4", "Tesla T4", ",".join(d.gpu.unique())); C(f"{nm}: insert fraction", insf, float(d.insert_fraction.iloc[0]), ok=bool((d.insert_fraction == insf).all()))
    C(f"{nm}: base-graph seed", gs, int(d.graph_seed.iloc[0]), ok=bool((d.graph_seed == gs).all())); C(f"{nm}: cases x batch sizes", ncase * nB, d.groupby(CASE).ngroups); C(f"{nm}: no nulls", 0, int(d.isna().sum().sum())); C(f"{nm}: no duplicate rows", 0, int(d.duplicated(KEY + ["strategy"]).sum()))
    per = d.groupby(KEY).strategy.nunique(); C(f"{nm}: every batch has every strategy", True, bool((per == per.max()).all())); C(f"{nm}: total_ms >= kernel_ms", 0, int((d.total_ms < d.kernel_ms).sum()))
C("eval: 18 strategies x 720 batches", 12960, len(E)); C("eval: 5 trials x 4 batches", [5, 4], [E.trial.nunique(), E.batch_idx.nunique()])
C("train and eval share no base graph / seeds", True, bool(set(TR.graph_seed) .isdisjoint(set(E.graph_seed))))
C("train and eval share no batch sizes", True, bool(set(TR.batch_size).isdisjoint(set(E.batch_size))))
tc = {(r.workload, r.hot, r.hot_fraction, r.zipf) for r in TR[["workload", "hot", "hot_fraction", "zipf"]].drop_duplicates().itertuples()}; ec = {(r.workload, r.hot, r.hot_fraction, r.zipf) for r in E[["workload", "hot", "hot_fraction", "zipf"]].drop_duplicates().itertuples()}
C("train and eval share no workload parameter set (only 'uniform' is shared by construction)", True, len(tc & ec) <= 1, ok=(len(tc & ec) <= 1)); C("eval calibration artefacts stamped trained_on=train", True, "trained_on=train" in open(f"{R}/raw/eval.csv.meta.txt").read() and open(f"{R}/raw/eval.csv.meta.txt").read().count("trained_on=train") == 2)
pd.DataFrame(chk).to_csv(f"{TB}/v2_validation.csv", index=False); assert all(c["passed"] for c in chk), [c for c in chk if not c["passed"]]; TT("v2_validation.csv", "integrity checks", f"{R}/raw/*.csv", "script section integrity", f"{TB}/v2_validation.csv")
# ---------------- core per-batch tables ----------------
def core(d):
    T = piv(d, "total_ms"); o = T[FIX].min(axis=1); best = T[FIX].idxmin(axis=1); ch = {s: d[d.strategy == s].set_index(KEY).chosen.reindex(T.index) for s in SEL}
    return T, o, best, ch
T, O, BEST, CH = core(E); TM, OM, BESTM, CHM = core(EM)
win = BEST.value_counts().to_dict(); nB_ = len(T)
cells = E.groupby(CASE).ngroups; E["case"] = E.apply(label, axis=1)
# summary by cell
rows = []
for c, g in E.groupby(CASE):
    for s in ALL:
        x = g[g.strategy == s].total_ms.values; rows.append(dict(zip(CASE, c), strategy=s, n=len(x), median_ms=np.median(x), q25=np.percentile(x, 25), q75=np.percentile(x, 75), min=x.min(), max=x.max(), throughput_Mups=c[4] / np.median(x) / 1000, kernel_median_ms=g[g.strategy == s].kernel_ms.median(), selector_median_ms=g[g.strategy == s].selector_ms.median()))
S = pd.DataFrame(rows); S.to_csv(f"{TB}/v2_summary_by_cell.csv", index=False); TT("v2_summary_by_cell.csv", "median/IQR per cell and strategy", f"{R}/raw/eval.csv", "grouped medians", f"{TB}/v2_summary_by_cell.csv")
# gaps / accuracy
gap = {s: T[s] / O - 1 for s in FIX + SEL + ["hybrid"]}; acc = {s: float((CH[s] == BEST).mean()) for s in SEL}; accM = {s: float((CHM[s] == BESTM).mean()) for s in SEL}
accA = float((BEST == "thread").mean())
rows = []
for s in FIX + SEL + ["hybrid"]:
    rows.append(dict(strategy=s, gap_median=float(np.median(gap[s])), gap_mean=float(np.mean(gap[s])), gap_max=float(np.max(gap[s])), accuracy=acc.get(s, np.nan), selector_ms_median=float(E[E.strategy == s].selector_ms.median()), share_batches_faster_than_A=float((T[s] < T.thread).mean()) if s != "thread" else np.nan, n=len(T)))
OG = pd.DataFrame(rows); OG.to_csv(f"{TB}/v2_oracle_selector.csv", index=False); TT("v2_oracle_selector.csv", "oracle gap, accuracy, selector time", f"{R}/raw/eval.csv", "oracle=min(A,B,C) per batch; gap=total/oracle-1", f"{TB}/v2_oracle_selector.csv")
# stages (pooled medians per strategy and batch size)
SC = ["prep_ms", "selector_ms", "reserve_ms", "h2d_ms", "kernel_ms"]; rows = []
for B in sorted(E.batch_size.unique()):
    for s in FIX + SEL + ["hybrid"]:
        g = E[(E.batch_size == B) & (E.strategy == s)]; r = dict(batch_size=B, strategy=s, **{c: g[c].median() for c in SC}, total_ms=g.total_ms.median()); r["other_ms"] = r["total_ms"] - sum(r[c] for c in SC); r["dominant"] = max(SC + ["other_ms"], key=lambda k: r[k]).replace("_ms", ""); rows.append(r)
ST = pd.DataFrame(rows); ST.to_csv(f"{TB}/v2_stage_breakdown.csv", index=False); TT("v2_stage_breakdown.csv", "pooled median stage times per strategy and batch size", f"{R}/raw/eval.csv", "median over all 18 cases x 20 batches", f"{TB}/v2_stage_breakdown.csv")
st = ST.set_index(["batch_size", "strategy"]); Bs = sorted(E.batch_size.unique()); b30, b300 = Bs
# kernel-only vs end-to-end winners per cell
medk = E[E.strategy.isin(FIX)].groupby(CASE + ["strategy"]).kernel_ms.median().unstack()[FIX]; medt = E[E.strategy.isin(FIX)].groupby(CASE + ["strategy"]).total_ms.median().unstack()[FIX]
kw = medk.idxmin(axis=1); tw = medt.idxmin(axis=1); mismatch = int((kw != tw).sum())
# break-even vs train default
default = TR[TR.strategy.isin(FIX)].groupby("strategy").total_ms.mean().idxmin(); medc = E.groupby(CASE + ["strategy"])[["total_ms", "selector_ms"]].median().reset_index()
pt = medc.pivot_table(index=CASE, columns="strategy", values="total_ms"); ps = medc.pivot_table(index=CASE, columns="strategy", values="selector_ms"); rows = []
for s in ["fixed_thr", "rule", "model", "hybrid", "warp", "block"]:
    q = pd.DataFrame({"T_default": pt[default], "T_s": pt[s], "sel": ps[s].fillna(0)}); q["gain"] = q.T_default - q.T_s; q["budget"] = q.T_default - (q.T_s - q.sel); q["beneficial"] = q.gain > 0; q["strategy"] = s; rows.append(q.reset_index())
BE = pd.concat(rows); BE.to_csv(f"{TB}/v2_breakeven_by_cell.csv", index=False); BEs = BE.groupby(["strategy", "batch_size"]).agg(cells=("beneficial", "size"), beneficial=("beneficial", "sum"), median_gain_ms=("gain", "median")).reset_index(); BEs.to_csv(f"{TB}/v2_breakeven.csv", index=False)
TT("v2_breakeven.csv", "cells where a strategy beats the train-chosen default kernel", f"{R}/raw/eval.csv, train.csv", "median totals per cell; default=argmin mean total on TRAIN", f"{TB}/v2_breakeven.csv")
# speedups vs CPU
rows = []
for c, g in E.groupby(CASE):
    t = g.pivot_table(index=["trial", "batch_idx"], columns="strategy", values="total_ms")
    for num, den, lab in (("cpu_seq", "thread", "A_over_seq"), ("cpu_omp", "thread", "A_over_omp"), ("cpu_seq", "hybrid", "hyb_over_seq")):
        r, lo, hi = boot(t[num].values, t[den].values); rows.append(dict(zip(CASE, c), comparison=lab, speedup=r, lo=lo, hi=hi))
SP = pd.DataFrame(rows); SP.to_csv(f"{TB}/v2_speedup_vs_cpu.csv", index=False); TT("v2_speedup_vs_cpu.csv", "speedups with paired bootstrap CI", f"{R}/raw/eval.csv", "ratio of medians", f"{TB}/v2_speedup_vs_cpu.csv")
# hybrid composition (eval, calibrated thresholds)
H = E[E.strategy == "hybrid"].groupby(CASE)[["n_cold", "n_warm", "n_hot"]].median(); H["tot"] = H.sum(axis=1)
for k in ("cold", "warm", "hot"): H[f"share_{k}"] = H[f"n_{k}"] / H.tot
H.reset_index().to_csv(f"{TB}/v2_hybrid_composition.csv", index=False); TT("v2_hybrid_composition.csv", "share of updates per class under calibrated hybrid", f"{R}/raw/eval.csv", "median n_cold/n_warm/n_hot over 20 batches / batch size", f"{TB}/v2_hybrid_composition.csv")
# mixed vs insert-only headline
def head(Tm, Om, Bm, CHm, dm):
    return dict(a_wins=int((Bm == "thread").sum()), a_pct=100 * float((Bm == "thread").mean()), hyb_pct=100 * float((Tm.hybrid < Tm[FIX].min(axis=1)).mean()), rule_acc=100 * float((CHm["rule"] == Bm).mean()), model_acc=100 * float((CHm["model"] == Bm).mean()), fixed_acc=100 * float((CHm["fixed_thr"] == Bm).mean()),
                gap_rule=100 * float(np.median(Tm.rule / Om - 1)), gap_model=100 * float(np.median(Tm.model / Om - 1)), gap_hyb=100 * float(np.median(Tm.hybrid / Om - 1)), gap_warp=100 * float(np.median(Tm.warp / Om - 1)), gap_block=100 * float(np.median(Tm.block / Om - 1)), gap_fixed=100 * float(np.median(Tm.fixed_thr / Om - 1)),
                sel_ms=float(dm[dm.strategy == "rule"].selector_ms.median()), n=len(Tm))
HI, HM = head(T, O, BEST, CH, E), head(TM, OM, BESTM, CHM, EM)
pd.DataFrame([dict(stream="insert-only", **HI), dict(stream="60% insert", **HM)]).to_csv(f"{TB}/v2_insert_vs_mixed.csv", index=False); TT("v2_insert_vs_mixed.csv", "headline metrics for both streams", f"{R}/raw/eval.csv, eval_mixed.csv", "same definitions", f"{TB}/v2_insert_vs_mixed.csv")
# OpenMP
o1, o2 = load("omp_t1"), load("omp_t2"); rows = []
for c in sorted({(r.workload, r.batch_size) for r in o1.itertuples()}):
    a = o1[(o1.workload == c[0]) & (o1.batch_size == c[1])]; b = o2[(o2.workload == c[0]) & (o2.batch_size == c[1])]
    A1 = a.pivot_table(index=["trial", "batch_idx"], columns="strategy", values="total_ms"); B2 = b.pivot_table(index=["trial", "batch_idx"], columns="strategy", values="total_ms")
    s1 = boot(A1.cpu_seq.values, A1.cpu_omp.values); s2 = boot(B2.cpu_seq.values, B2.cpu_omp.values); sp = boot(A1.cpu_omp.values, B2.cpu_omp.values)
    rows.append(dict(workload=c[0], batch_size=c[1], speedup_T1_over_seq=s1[0], speedup_T2_over_seq=s2[0], T2_ci_lo=s2[1], T2_ci_hi=s2[2], parallel_speedup_T1_to_T2=sp[0], pspd_lo=sp[1], pspd_hi=sp[2], parallel_efficiency=sp[0] / 2))
OM_ = pd.DataFrame(rows); OM_.to_csv(f"{TB}/v2_openmp.csv", index=False); TT("v2_openmp.csv", "OpenMP speedups/efficiency (T=1,2)", f"{R}/raw/omp_t1.csv, omp_t2.csv", "see docstring", f"{TB}/v2_openmp.csv")
# ---------------- environment / tests ----------------
hw = open(f"{R}/raw/hardware_gpu_host.txt").read(); meta = open(f"{R}/raw/eval.csv.meta.txt").read()
drv = re.search(r"Driver Version\s*:\s*([\d.]+)", hw).group(1); nvcc = re.search(r"release ([\d.]+), V([\d.]+)", hw); gxx = re.search(r"g\+\+ \(.*?\) ([\d.]+)", hw).group(1); cpu = re.search(r"Model name:\s*(.*)", hw).group(1).strip(); gpuline = re.search(r"GPU: (.*?) \| cc ([\d.]+) \| (\d+) MiB \| (\d+) SMs \| CUDA runtime (\d+)", meta)
ct = [int(x) for x in re.findall(r"RESULT: (\d+) checks passed, 0 failed", open(f"{R}/logs/cpu_tests.log").read())]; gt = re.search(r"RESULT: (\d+) GPU checks passed, (\d+) failed", open(f"{R}/logs/gpu_test.log").read()).groups()
rc = re.search(r"RACECHECK SUMMARY: (.*)", open(f"{R}/logs/racecheck.log").read()).group(1); mc = re.search(r"ERROR SUMMARY: (.*)", open(f"{R}/logs/memcheck.log").read()).group(1)
sanq = [int(re.search(r"RESULT: (\d+) GPU checks passed", open(f"{R}/logs/{n}.log").read()).group(1)) for n in ("racecheck", "memcheck")]
# ---------------- macros ----------------
M("vGpu", gpuline.group(1), "GPU", f"{R}/raw/eval.csv.meta.txt", "parsed"); M("vCC", gpuline.group(2), "compute capability", "eval meta", "parsed"); M("vMem", f0(float(gpuline.group(3))), "MiB", "eval meta", "parsed"); M("vSMs", gpuline.group(4), "SMs", "eval meta", "parsed"); M("vDrv", drv, "driver", f"{R}/raw/hardware_gpu_host.txt", "parsed")
M("vNvcc", nvcc.group(2), "nvcc", "hardware_gpu_host.txt", "parsed"); M("vGxx", gxx, "g++", "hardware_gpu_host.txt", "parsed"); M("vCpu", cpu.replace("(R)", ""), "host CPU", "hardware_gpu_host.txt", "parsed"); M("vSrcSha", "see-below", "placeholder", "", "")
M("vCpuTests", str(sum(ct)), "CPU/workflow checks passed on the Colab host (7 suites)", f"{R}/logs/cpu_tests.log", "sum of RESULT lines"); M("vCpuSuites", str(len(ct)), "number of CPU/workflow suites run on the Colab host", f"{R}/logs/cpu_tests.log", "count"); M("vGpuChecks", gt[0], "GPU checks passed (current suite)", f"{R}/logs/gpu_test.log", "RESULT line"); M("vGpuFail", gt[1], "GPU checks failed", f"{R}/logs/gpu_test.log", "RESULT line")
M("vRace", rc, "racecheck summary", f"{R}/logs/racecheck.log", "parsed"); M("vMemchk", mc, "memcheck summary", f"{R}/logs/memcheck.log", "parsed"); M("vSanChecks", str(sanq[0]), "GPU checks that passed while run under each sanitizer (--quick sizes)", f"{R}/logs/racecheck.log, memcheck.log", "RESULT line")
M("vTrainRows", f0(len(TR)), "training rows", f"{R}/raw/train.csv", "len"); M("vEvalRows", f0(len(E)), "evaluation rows", f"{R}/raw/eval.csv", "len"); M("vEvalBatches", str(len(T)), "paired evaluation batches", f"{R}/raw/eval.csv", "unique (case,trial,batch)"); M("vCells", str(cells), "evaluation cells", f"{R}/raw/eval.csv", "unique (case,batch size)")
M("vAWins", str(win.get("thread", 0)), "batches where A is the fastest fixed kernel", f"{R}/raw/eval.csv", "argmin of {A,B,C}"); M("vAWinsPct", f1(100 * accA), "% of batches A fastest", f"{R}/raw/eval.csv", "mean"); M("vBWins", str(win.get("warp", 0)), "batches B fastest", f"{R}/raw/eval.csv", "count"); M("vCWins", str(win.get("block", 0)), "batches C fastest", f"{R}/raw/eval.csv", "count")
M("vHybBestPct", f1(HI["hyb_pct"]), "% of batches where hybrid beats the best fixed kernel", f"{R}/raw/eval.csv", "mean(total_hybrid < oracle)"); M("vHybBestN", str(int((T.hybrid < O).sum())), "batches where hybrid beats the best fixed kernel", f"{R}/raw/eval.csv", "count"); M("vHybBeatsAPct", f1(100 * float((T.hybrid < T.thread).mean())), "% of batches hybrid faster than A", f"{R}/raw/eval.csv", "mean")
for s, k in (("warp", "B"), ("block", "C"), ("fixed_thr", "Fixed"), ("rule", "Rule"), ("model", "Model"), ("hybrid", "Hyb")): M(f"vGap{k}Med", f0(100 * np.median(gap[s])), f"% median gap of {s} to the A/B/C oracle", f"{TB}/v2_oracle_selector.csv", "median(total/oracle-1)")
M("vGapAMean", f2(100 * np.mean(gap["thread"])), "% mean gap of always-A", f"{TB}/v2_oracle_selector.csv", "mean"); M("vGapAMax", f0(100 * np.max(gap["thread"])), "% max single-batch gap of always-A", f"{TB}/v2_oracle_selector.csv", "max")
M("vRuleAcc", f1(100 * acc["rule"]), "% accuracy of calibrated rule", f"{TB}/v2_oracle_selector.csv", "mean(chosen==oracle)"); M("vModelAcc", f1(100 * acc["model"]), "% accuracy of cost-model selector", f"{TB}/v2_oracle_selector.csv", "mean"); M("vFixedAcc", f1(100 * acc["fixed_thr"]), "% accuracy of fixed-threshold selector", f"{TB}/v2_oracle_selector.csv", "mean"); M("vAlwaysAAcc", f1(100 * accA), "% accuracy of constant 'always A'", f"{TB}/v2_oracle_selector.csv", "mean(oracle==A)")
M("vRuleChoseA", str(int((CH["rule"] == "thread").sum())), "batches where calibrated rule chose A", f"{R}/raw/eval.csv", "count"); M("vModelChoseA", str(int((CH["model"] == "thread").sum())), "batches model chose A", f"{R}/raw/eval.csv", "count"); M("vModelChoseC", str(int((CH["model"] == "block").sum())), "batches model chose C", f"{R}/raw/eval.csv", "count")
mskC = CH["model"] == "block"; M("vModelCGap", f0(100 * float(np.median((T.model / O - 1)[mskC]))), "% median gap of the cost-model selector in the batches where it chose Kernel C", f"{R}/raw/eval.csv", "median(total_model/oracle-1) over batches with chosen==block"); M("vModelAGap", f0(100 * float(np.median((T.model / O - 1)[~mskC]))), "% median gap of the cost-model selector in the batches where it chose Kernel A", f"{R}/raw/eval.csv", "median over batches with chosen==thread")
mcc = E[(E.strategy == "model") & (E.chosen == "block")].groupby(["workload", "hot", "hot_fraction", "batch_size"]).size().reset_index(name="n"); mcc.to_csv(f"{TB}/v2_model_chose_C_cases.csv", index=False); M("vModelCCells", str(len(mcc)), "cells containing at least one batch where the model chose Kernel C", f"{TB}/v2_model_chose_C_cases.csv", "count"); M("vModelCBatchSize", f0(float(mcc.batch_size.mode().iloc[0])), "most common batch size among those cells", f"{TB}/v2_model_chose_C_cases.csv", "mode")
M("vModelCHot", str(int(mcc.hot_fraction.ge(0.9).sum())), "of those cells, how many have hot_fraction >= 0.9", f"{TB}/v2_model_chose_C_cases.csv", "count"); TT("v2_model_chose_C_cases.csv", "cells where the cost model chose Kernel C", f"{R}/raw/eval.csv", "group counts", f"{TB}/v2_model_chose_C_cases.csv")
for B, k in ((b30, "Thirty"), (b300, "ThreeHundred")):
    sel = E[(E.strategy == "rule") & (E.batch_size == B)].selector_ms.median(); M(f"vSel{k}", f2(sel), f"median selector ms at B={B}", f"{R}/raw/eval.csv", "median selector_ms of rule rows"); M(f"vA{k}", f2(st.loc[(B, "thread")].total_ms), f"median A end-to-end ms at B={B}", f"{TB}/v2_stage_breakdown.csv", "pooled median")
    sub = T[T.index.get_level_values("batch_size") == B].thread; ra = (E[(E.strategy == "rule") & (E.batch_size == B)].set_index(KEY).selector_ms.reindex(sub.index) / sub).median(); M(f"vSelOverA{k}", f0(100 * ra), f"% selector time relative to A end-to-end at B={B} (median per batch)", f"{R}/raw/eval.csv", "median(selector_ms/total_A)")
    M(f"vRes{k}", f2(st.loc[(B, "thread")].reserve_ms), f"median reserve ms of A at B={B}", f"{TB}/v2_stage_breakdown.csv", "pooled median"); M(f"vResShare{k}", f0(100 * st.loc[(B, "thread")].reserve_ms / st.loc[(B, "thread")].total_ms), f"% reserve share of A at B={B}", f"{TB}/v2_stage_breakdown.csv", "ratio of pooled medians")
    for s, kk in (("warp", "B"), ("block", "C"), ("hybrid", "Hyb")): M(f"v{kk}Tot{k}", f2(st.loc[(B, s)].total_ms), f"median {s} end-to-end ms at B={B}", f"{TB}/v2_stage_breakdown.csv", "pooled median"); M(f"v{kk}Prep{k}", f2(st.loc[(B, s)].prep_ms), f"median {s} host prep ms at B={B}", f"{TB}/v2_stage_breakdown.csv", "pooled median")
    M(f"vKA{k}", f2(st.loc[(B, "thread")].kernel_ms), f"median A kernel-only ms at B={B}", f"{TB}/v2_stage_breakdown.csv", "pooled median"); M(f"vKC{k}", f2(st.loc[(B, "block")].kernel_ms), f"median C kernel-only ms at B={B}", f"{TB}/v2_stage_breakdown.csv", "pooled median")
M("vReloc", f0(100 * float(E[E.strategy.isin(FIX + SEL + ["hybrid"])].relocated.mean())), "% of GPU batches with log relocation (all GPU strategies)", f"{R}/raw/eval.csv", "mean(relocated)")
M("vKernelMismatch", str(mismatch), "cells (of 36) where the kernel-only fastest of A/B/C differs from the end-to-end fastest", f"{R}/raw/eval.csv", "argmin median kernel_ms vs argmin median total_ms"); M("vKBFaster", str(int((medk.warp < medk.thread).sum())), "cells where B's kernel-only median is below A's", f"{R}/raw/eval.csv", "count"); M("vKCFaster", str(int((medk.block < medk.thread).sum())), "cells where C's kernel-only median is below A's", f"{R}/raw/eval.csv", "count")
bs = BEs.set_index(["strategy", "batch_size"]); M("vBenefAdaptive", str(int(bs.loc[[(s, B) for s in ["fixed_thr", "rule", "model", "hybrid"] for B in Bs]].beneficial.sum())), "cells (of 4x36) where an adaptive/hybrid strategy beats the train-chosen default kernel", f"{TB}/v2_breakeven.csv", "sum(beneficial)"); M("vDefaultKernel", {"thread": "Kernel A", "warp": "Kernel B", "block": "Kernel C"}[default], "default kernel chosen on training data", f"{R}/raw/train.csv", "argmin mean total_ms")
M("vBenefB", str(int(bs.loc[[("warp", B) for B in Bs]].beneficial.sum())), "cells where B beats default", f"{TB}/v2_breakeven.csv", "sum"); M("vBenefC", str(int(bs.loc[[("block", B) for B in Bs]].beneficial.sum())), "cells where C beats default", f"{TB}/v2_breakeven.csv", "sum")
for key, lab in (("A_over_seq", "Seq"), ("A_over_omp", "Omp")):
    q = SP[SP.comparison == key]; M(f"vSpdA{lab}MinThirty", f1(q[q.batch_size == b30].speedup.min()), "min speedup at B=3e4", f"{TB}/v2_speedup_vs_cpu.csv", "ratio of medians"); M(f"vSpdA{lab}MaxThirty", f1(q[q.batch_size == b30].speedup.max()), "max at 3e4", f"{TB}/v2_speedup_vs_cpu.csv", "ratio of medians"); M(f"vSpdA{lab}MinThreeHundred", f1(q[q.batch_size == b300].speedup.min()), "min at 3e5", f"{TB}/v2_speedup_vs_cpu.csv", "ratio of medians"); M(f"vSpdA{lab}MaxThreeHundred", f1(q[q.batch_size == b300].speedup.max()), "max at 3e5", f"{TB}/v2_speedup_vs_cpu.csv", "ratio of medians")
cm = pd.read_csv(f"{TB}/cost_model_error.csv"); cal = json.load(open(f"{R}/processed/calibration_report.json")); cfg = {l.split("=")[0].strip(): [float(x) for x in l.split("=")[1].split()] for l in open("config/cost_model.cfg") if l.startswith("w_")}
M("vCMmapeMin", f0(100 * cm.MAPE.min()), "% min held-out MAPE across kernels", f"{TB}/cost_model_error.csv", "min"); M("vCMmapeMax", f0(100 * cm.MAPE.max()), "% max held-out MAPE", f"{TB}/cost_model_error.csv", "max"); M("vCMlogMin", f0(100 * cm.median_abs_log_error.min()), "% min median abs log error", f"{TB}/cost_model_error.csv", "min"); M("vCMlogMax", f0(100 * cm.median_abs_log_error.max()), "% max median abs log error", f"{TB}/cost_model_error.csv", "max")
cvs = [v["cv_mean_abs_log_error"] for v in cal["cost_model"].values()]; trs = [v["train_mean_abs_log_error"] for v in cal["cost_model"].values()]; M("vCVMin", f0(100 * min(cvs)), "% min leave-one-case-out CV abs log error", f"{R}/processed/calibration_report.json", "min"); M("vCVMax", f0(100 * max(cvs)), "% max CV error", f"{R}/processed/calibration_report.json", "max")
M("vBaseDegStd", f"{np.log1p(TR.mean_base_degree).std():.4f}", "std of ln(1+mean base degree) over training rows (feature is nearly constant)", f"{R}/raw/train.csv", "std"); M("vTrainCases", str(cal["n_cases"]), "training (case x size) groups", f"{R}/processed/calibration_report.json", "n_cases"); M("vTrainObs", str(cal["n_batch_observations"]), "training batch observations", f"{R}/processed/calibration_report.json", "n_batch_observations")
M("vRegretTrain", f"{100 * cal['rule']['mean_regret_train']:.2f}", "% mean train regret of calibrated rule", f"{R}/processed/calibration_report.json", "rule.mean_regret_train"); M("vHybBestCfg", cal["hybrid"]["best"].replace("_", "\\_"), "hybrid thresholds chosen on training data", f"{R}/processed/calibration_report.json", "hybrid.best"); M("vHybTrainRatio", f2(cal["hybrid"]["mean_total_over_oracle"]), "training mean total/oracle of chosen hybrid", f"{R}/processed/calibration_report.json", "hybrid.mean_total_over_oracle")
M("vHotCases", str(int((H.n_hot > 0).sum())), "evaluation cells with a non-empty hot class", f"{TB}/v2_hybrid_composition.csv", "count"); M("vWarmCases", str(int((H.n_warm > 0).sum())), "cells with a non-empty warm class", f"{TB}/v2_hybrid_composition.csv", "count"); M("vColdOnlyCases", str(int(((H.n_warm == 0) & (H.n_hot == 0)).sum())), "cells where hybrid put everything in the cold class", f"{TB}/v2_hybrid_composition.csv", "count")
for tag, h in (("", HI), ("Mix", HM)):
    M(f"v{tag}AWinsPct", f1(h["a_pct"]), f"% A fastest ({'mixed' if tag else 'insert-only'})", f"{TB}/v2_insert_vs_mixed.csv", "mean"); M(f"v{tag}HybPct", f1(h["hyb_pct"]), "% hybrid beats best fixed", f"{TB}/v2_insert_vs_mixed.csv", "mean"); M(f"v{tag}RuleAcc", f1(h["rule_acc"]), "% rule accuracy", f"{TB}/v2_insert_vs_mixed.csv", "mean"); M(f"v{tag}ModelAcc", f1(h["model_acc"]), "% model accuracy", f"{TB}/v2_insert_vs_mixed.csv", "mean")
    M(f"v{tag}GapRule", f0(h["gap_rule"]), "% median gap rule", f"{TB}/v2_insert_vs_mixed.csv", "median"); M(f"v{tag}GapHyb", f0(h["gap_hyb"]), "% median gap hybrid", f"{TB}/v2_insert_vs_mixed.csv", "median")
M("vOmpTOneMin", f2(OM_.speedup_T1_over_seq.min()), "min OpenMP(T=1)/seq speedup", f"{TB}/v2_openmp.csv", "ratio of medians"); M("vOmpTOneMax", f2(OM_.speedup_T1_over_seq.max()), "max", f"{TB}/v2_openmp.csv", "ratio of medians"); M("vOmpTTwoMin", f2(OM_.speedup_T2_over_seq.min()), "min OpenMP(T=2)/seq", f"{TB}/v2_openmp.csv", "ratio of medians"); M("vOmpTTwoMax", f2(OM_.speedup_T2_over_seq.max()), "max", f"{TB}/v2_openmp.csv", "ratio of medians")
M("vOmpParMin", f2(OM_.parallel_speedup_T1_to_T2.min()), "min T1->T2 speedup of the same OpenMP code", f"{TB}/v2_openmp.csv", "paired ratio of medians"); M("vOmpParMax", f2(OM_.parallel_speedup_T1_to_T2.max()), "max", f"{TB}/v2_openmp.csv", "paired ratio of medians"); M("vOmpEffMin", f2(OM_.parallel_efficiency.min()), "min parallel efficiency", f"{TB}/v2_openmp.csv", "speedup/2"); M("vOmpEffMax", f2(OM_.parallel_efficiency.max()), "max parallel efficiency", f"{TB}/v2_openmp.csv", "speedup/2")
# ---------------- LaTeX ----------------
def tex(rows, header, spec, cap, lab, fn, note="", star=True):
    env = "table*" if star else "table"; s = f"\\begin{{{env}}}[t]\\centering\\small\\caption{{{cap}}}\\label{{{lab}}}\\resizebox{{{'\\textwidth' if star else '\\columnwidth'}}}{{!}}{{\\begin{{tabular}}{{{spec}}}\\toprule\n" + " & ".join(header) + "\\\\\\midrule\n" + "\n".join(" & ".join(r) + "\\\\" for r in rows) + "\n\\bottomrule\\end{tabular}}" + (f"\\par\\smallskip{{\\footnotesize {note}}}" if note else "") + f"\\end{{{env}}}\n"; open(f"{TX}/{fn}", "w").write(s)
med = S.pivot_table(index=CASE[:-1], columns=["batch_size", "strategy"], values="median_ms")
order = [("uniform", 0, 0.0, 0.0)] + [k for k in med.index if k != ("uniform", 0, 0.0, 0.0)]
rows = []
for k in sorted(med.index, key=lambda x: (["uniform", "powerlaw", "hotspot", "mixed", "moving", "burst", "alternating", "community"].index(x[0]), x[1], x[2], x[3])):
    lab = label(pd.Series(dict(workload=k[0], hot=k[1], hot_fraction=k[2], zipf=k[3]))); rows.append([lab] + [f"{med.loc[k, (B, s)]:.2f}" for B in Bs for s in ("thread", "warp", "block", "hybrid", "rule", "model")])
tex(rows, ["case"] + [f"{t} ({'3e4' if B == b30 else '3e5'})" for B in Bs for t in ("A", "B", "C", "Hyb", "Rule", "Model")], "l" + "r" * 12, "End-to-end time per batch [ms] on the held-out evaluation grid (median of 20 batches; Tesla T4, 2 host threads, insert-only). A, B, C = Kernels A/B/C applied to the whole batch; Hyb = hybrid decomposition; Rule/Model = calibrated single-kernel selectors (selector time included).", "tab:v2sum", "gpu_v2_tab_summary.tex", "Source: results/tables/v2\\_summary\\_by\\_cell.csv (all strategies, IQR, throughput).")
TT("gpu_v2_tab_summary.tex", "per-case medians", f"{TB}/v2_summary_by_cell.csv", "formatted", f"{TX}/gpu_v2_tab_summary.tex")
rows = []
for B in Bs:
    for s in FIX + ["hybrid"] + SEL:
        r = st.loc[(B, s)]; rows.append([f"{B:,}".replace(",", "{,}"), LAB[s], f"{r.prep_ms:.2f}", f"{r.selector_ms:.2f}", f"{r.reserve_ms:.2f}", f"{r.h2d_ms:.2f}", f"{r.kernel_ms:.3f}", f"{r.other_ms:.2f}", f"{r.total_ms:.2f}", r.dominant])
tex(rows, ["$B$", "strategy", "host prep", "selector", "reserve", "H2D", "kernel", "other", "total", "dominant"], "rlrrrrrrrl", "Median stage times [ms] per strategy, pooled over all 18 evaluation cases (20 batches each). ``other'' = total $-$ listed stages.", "tab:v2stage", "gpu_v2_tab_stage.tex", "Source: results/tables/v2\\_stage\\_breakdown.csv.", star=False)
TT("gpu_v2_tab_stage.tex", "stage table", f"{TB}/v2_stage_breakdown.csv", "formatted", f"{TX}/gpu_v2_tab_stage.tex")
rows = []
for s in FIX + ["hybrid"] + SEL:
    r = OG.set_index("strategy").loc[s]; rows.append([LAB[s], f"{100 * r.gap_median:.1f}", f"{100 * r.gap_mean:.1f}", f"{100 * r.gap_max:.0f}", (f"{100 * r.accuracy:.1f}" if s in SEL else "--"), f"{r.selector_ms_median:.2f}", ("--" if s == "thread" else f"{100 * r.share_batches_faster_than_A:.1f}")])
rows.append(["always A (constant)", "--", "--", "--", f"{100 * accA:.1f}", "0", "--"])
tex(rows, ["strategy", "median gap [\\%]", "mean gap [\\%]", "max gap [\\%]", "accuracy [\\%]", "selector ms", "faster than A [\\% of batches]"], "lrrrrrr", "Gap to the offline A/B/C oracle on the held-out evaluation grid (720 batches), selection accuracy and selector time. Selector strategies include their selector time in the gap; the oracle does not.", "tab:v2orc", "gpu_v2_tab_oracle.tex", "Source: results/tables/v2\\_oracle\\_selector.csv. Oracle = per-batch minimum of the A, B, C runs (offline reference, selector cost 0, hybrid excluded).", star=False)
TT("gpu_v2_tab_oracle.tex", "oracle/accuracy table", f"{TB}/v2_oracle_selector.csv", "formatted", f"{TX}/gpu_v2_tab_oracle.tex")
rows = [[c.replace("_", "\\_"), f"{100 * r.share_cold:.0f}", f"{100 * r.share_warm:.0f}", f"{100 * r.share_hot:.0f}", f"{med.loc[(c0)][(b300, 'thread')]:.2f}" if False else "", ""] for c, r, c0 in []]
Hh = H.reset_index(); rows = []
for _, r in Hh[Hh.batch_size == b300].iterrows():
    k = (r.workload, r.hot, r.hot_fraction, r.zipf); rows.append([label(r), f"{100 * r.share_cold:.0f}", f"{100 * r.share_warm:.0f}", f"{100 * r.share_hot:.0f}", f"{med.loc[k, (b300, 'thread')]:.2f}", f"{med.loc[k, (b300, 'hybrid')]:.2f}", f"{med.loc[k, (b300, 'hybrid')] / med.loc[k, (b300, 'thread')]:.1f}"])
tex(rows, ["case ($B=3\\times10^5$)", "cold [\\%]", "moderate [\\%]", "hot [\\%]", "A [ms]", "hybrid [ms]", "hybrid / A"], "lrrrrrr", "Share of updates assigned to each class by the calibrated hybrid thresholds and end-to-end times of hybrid versus Kernel A (medians).", "tab:v2hyb", "gpu_v2_tab_hybrid.tex", "Source: results/tables/v2\\_hybrid\\_composition.csv, v2\\_summary\\_by\\_cell.csv. Calibrated thresholds: " + f"{cal['hybrid']['best']}".replace("_", "\\_") + ".", star=False)
TT("gpu_v2_tab_hybrid.tex", "hybrid composition and time", f"{TB}/v2_hybrid_composition.csv", "formatted", f"{TX}/gpu_v2_tab_hybrid.tex")
rows = []
for k in ("thread", "warp", "block"):
    w = cfg[f"w_{k}"]; e = cm.set_index("kernel").loc[k]; rows.append([LAB[k]] + [f"{x:.3g}" for x in w] + [f"{100 * cal['cost_model'][k]['cv_mean_abs_log_error']:.0f}", f"{100 * e.MAPE:.0f}", f"{100 * e.median_abs_log_error:.0f}"])
tex(rows, ["kernel", "1", "$\\ln B$", "$\\ln C$", "$\\ln\\max c_s$", "Gini", "$\\ln D_s$", "$\\ln(1{+}\\bar d)$", "CV err [\\%]", "held-out MAPE [\\%]", "held-out med. $|\\ln|$ err [\\%]"], "lrrrrrrrrrr", "Cost model fitted on the training split only: weights of $\\widehat T_k=\\exp(w_k^\\top\\phi)$, leave-one-case-out CV error (mean absolute log-time error) and error on the held-out evaluation split.", "tab:v2cm", "gpu_v2_tab_costmodel.tex", "Source: config/cost\\_model.cfg, results/processed/calibration\\_report.json, results/tables/cost\\_model\\_error.csv. The $\\ln(1+\\bar d)$ weight is not identifiable (feature nearly constant).")
TT("gpu_v2_tab_costmodel.tex", "cost model", "config/cost_model.cfg, calibration_report.json, cost_model_error.csv", "formatted", f"{TX}/gpu_v2_tab_costmodel.tex")
rows = []
for s in ["fixed_thr", "rule", "model", "hybrid", "warp", "block"]:
    for B in Bs:
        r = bs.loc[(s, B)]; rows.append([LAB[s], f"{B:,}".replace(",", "{,}"), f"{int(r.beneficial)}/{int(r.cells)}", f"{r.median_gain_ms:.2f}"])
tex(rows, ["strategy", "$B$", "cells beating " + {"thread": "Kernel A", "warp": "Kernel B", "block": "Kernel C"}[default], "median gain [ms]"], "lrrr", "Break-even versus the training-chosen default kernel: number of evaluation cells in which a strategy has a lower median end-to-end time, and the median gain (negative = loss).", "tab:v2be", "gpu_v2_tab_breakeven.tex", "Source: results/tables/v2\\_breakeven.csv. Default kernel = lowest mean time on the training split.", star=False)
TT("gpu_v2_tab_breakeven.tex", "break-even", f"{TB}/v2_breakeven.csv", "formatted", f"{TX}/gpu_v2_tab_breakeven.tex")
rows = [[("insert-only" if i == 0 else "60\\% insert"), f"{h['a_pct']:.1f}", f"{h['hyb_pct']:.1f}", f"{h['fixed_acc']:.1f}", f"{h['rule_acc']:.1f}", f"{h['model_acc']:.1f}", f"{h['gap_fixed']:.0f}", f"{h['gap_rule']:.0f}", f"{h['gap_model']:.0f}", f"{h['gap_hyb']:.0f}", f"{h['gap_warp']:.0f}", f"{h['gap_block']:.0f}"] for i, h in enumerate((HI, HM))]
tex(rows, ["stream", "A fastest [\\%]", "hybrid beats best fixed [\\%]", "fixed-thr acc. [\\%]", "rule acc. [\\%]", "model acc. [\\%]", "gap fixed-thr [\\%]", "gap rule [\\%]", "gap model [\\%]", "gap hybrid [\\%]", "gap B [\\%]", "gap C [\\%]"], "l" + "r" * 11, "Insert-only versus 60\\%-insert streams (each: own training, calibration and held-out evaluation, 720 batches). Gaps are medians relative to the A/B/C oracle.", "tab:v2mix", "gpu_v2_tab_mixed.tex", "Source: results/tables/v2\\_insert\\_vs\\_mixed.csv.")
TT("gpu_v2_tab_mixed.tex", "insert vs mixed", f"{TB}/v2_insert_vs_mixed.csv", "formatted", f"{TX}/gpu_v2_tab_mixed.tex")
rows = [[r.workload, f"{r.batch_size:,}".replace(",", "{,}"), f"{r.speedup_T1_over_seq:.2f}", f"{r.speedup_T2_over_seq:.2f} [{r.T2_ci_lo:.2f}--{r.T2_ci_hi:.2f}]", f"{r.parallel_speedup_T1_to_T2:.2f} [{r.pspd_lo:.2f}--{r.pspd_hi:.2f}]", f"{r.parallel_efficiency:.2f}"] for r in OM_.itertuples()]
tex(rows, ["workload", "$B$", "OMP $T{=}1$ / seq.", "OMP $T{=}2$ / seq. [95\\% CI]", "$T{=}1\\to2$ speedup [95\\% CI]", "parallel efficiency"], "lrrrrr", "OpenMP baseline on the 2-vCPU Colab host: speedup over the sequential baseline and parallel efficiency (same code, $T{=}1$ versus $T{=}2$, paired by batch).", "tab:v2omp", "gpu_v2_tab_openmp.tex", "Source: results/tables/v2\\_openmp.csv.")
TT("gpu_v2_tab_openmp.tex", "OpenMP", f"{TB}/v2_openmp.csv", "formatted", f"{TX}/gpu_v2_tab_openmp.tex")
th = pd.read_csv(f"{TB}/threshold_sensitivity.csv").sort_values("train_regret"); hs = pd.read_csv(f"{TB}/hybrid_threshold_sensitivity.csv").sort_values("train_total_over_oracle")
rows = [[("$\\infty$" if np.isinf(r.moderate) else f"{r.moderate:,.0f}".replace(",", "{,}")), ("$\\infty$" if np.isinf(r.hotspot) else f"{r.hotspot:,.0f}".replace(",", "{,}")), f"{100 * r.train_regret:.2f}", f"{100 * r.eval_regret:.2f}", ("yes" if r.chosen_on_train else "")] for r in th.head(6).itertuples()]
tex(rows, ["$\\theta_m$", "$\\theta_h$", "train regret [\\%]", "eval regret [\\%] (post hoc)", "chosen on train"], "rrrrl", "Rule-threshold sensitivity: lowest-regret candidates on training data (selection criterion) and their post-hoc regret on the evaluation split (diagnostic only; nothing was selected from it; selector time excluded).", "tab:v2thr", "gpu_v2_tab_thr.tex", "Source: results/tables/threshold\\_sensitivity.csv.", star=False)
rows = [[r.strategy.replace("_", "\\_"), f"{r.train_total_over_oracle:.2f}", f"{r.eval_total_over_oracle:.2f}", ("yes" if r.chosen_on_train else "")] for r in hs.itertuples()]
tex(rows, ["hybrid thresholds", "train total/oracle", "eval total/oracle (post hoc)", "chosen on train"], "lrrl", "Hybrid per-source threshold sensitivity ($3\\times3$ sweep): mean end-to-end time relative to the per-batch best fixed kernel on training data (selection criterion) and on the evaluation split (diagnostic only).", "tab:v2hthr", "gpu_v2_tab_hybthr.tex", "Source: results/tables/hybrid\\_threshold\\_sensitivity.csv.", star=False)
TT("gpu_v2_tab_thr.tex", "threshold sensitivity", f"{TB}/threshold_sensitivity.csv", "formatted", f"{TX}/gpu_v2_tab_thr.tex"); TT("gpu_v2_tab_hybthr.tex", "hybrid threshold sensitivity", f"{TB}/hybrid_threshold_sensitivity.csv", "formatted", f"{TX}/gpu_v2_tab_hybthr.tex")
envrows = [["GPU", f"{macros['vGpu']} (cc {macros['vCC']}, {macros['vMem']} MiB, {macros['vSMs']} SMs)"], ["Driver / toolchain", f"{drv} / nvcc {nvcc.group(2)}, g++ {gxx}, OpenMP 4.5"], ["Host", f"{cpu.replace('(R)', '')}, 2 vCPUs, 2 OpenMP threads"], ["Build", "\\texttt{nvcc -std=c++17 -O2 -arch=sm\\_75 -Xcompiler -fopenmp -Xcompiler -Wall}"],
          ["Host/workflow suites", f"{len(ct)} suites: " + " + ".join(map(str, ct)) + f" = {sum(ct)} checks, 0 failed"], ["GPU suite (current repository)", f"{gt[0]} checks passed, {gt[1]} failed"], ["racecheck (suite at reduced sizes)", f"{rc}; {sanq[0]} GPU checks passed under the tool"], ["memcheck (same)", f"{mc}; {sanq[1]} GPU checks passed under the tool"]]
open(f"{TX}/gpu_v2_tab_env.tex", "w").write("\\begin{table}[t]\\centering\\small\\caption{Execution environment and verification evidence of the evaluation run.}\\label{tab:v2env}\\begin{tabular}{@{}p{2.3cm}p{5.5cm}@{}}\\toprule\n" + "\\\\\n".join(" & ".join(r) for r in envrows) + "\\\\\\bottomrule\\end{tabular}\\end{table}\n"); TT("gpu_v2_tab_env.tex", "environment", f"{R}/raw/hardware_gpu_host.txt, logs", "parsed", f"{TX}/gpu_v2_tab_env.tex")
open(f"{TX}/gpu_v2_numbers.tex", "w").write("% GENERATED by scripts/analyze_v2_eval.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items() if k != "vSrcSha"))
# ---------------- figures ----------------
cmap = {"thread": "#1f77b4", "warp": "#ff7f0e", "block": "#d62728", "hybrid": "#9467bd", "rule": "#2ca02c", "model": "#8c564b", "cpu_seq": "#999999", "cpu_omp": "#555555"}
keys = sorted(med.index, key=lambda x: (["uniform", "powerlaw", "hotspot", "mixed", "moving", "burst", "alternating", "community"].index(x[0]), x[1], x[2], x[3])); labs = [label(pd.Series(dict(workload=k[0], hot=k[1], hot_fraction=k[2], zipf=k[3]))) for k in keys]
fig, axs = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
for ax, B in zip(axs, Bs):
    for i, s in enumerate(["cpu_seq", "cpu_omp", "thread", "warp", "block", "hybrid", "rule"]): ax.bar(np.arange(len(keys)) + i * 0.12, [B / med.loc[k, (B, s)] / 1000 for k in keys], 0.12, color=cmap[s], label=LAB[s])
    ax.set_yscale("log"); ax.set_ylabel("Throughput [M updates/s]"); ax.set_title(f"batch size {B:,}", fontsize=9)
axs[0].legend(fontsize=6, ncol=7); axs[1].set_xticks(np.arange(len(keys)) + 0.36); axs[1].set_xticklabels(labs, rotation=45, ha="right", fontsize=7); fig.suptitle("End-to-end throughput, held-out evaluation grid (Tesla T4, median of 20 batches)"); fig.tight_layout(); fig.savefig(f"{FG}/fig_v2_throughput.png", dpi=140); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True); comp = [("prep_ms", "host prep"), ("selector_ms", "selector"), ("reserve_ms", "reserve/relocate"), ("h2d_ms", "H2D"), ("kernel_ms", "kernel"), ("other_ms", "other")]
for ax, B in zip(axs, Bs):
    ss = FIX + ["hybrid", "rule", "model"]; bot = np.zeros(len(ss))
    for c, l in comp: v = np.array([max(st.loc[(B, s)][c], 0) for s in ss]); ax.bar(range(len(ss)), v, bottom=bot, label=l); bot += v
    ax.set_xticks(range(len(ss))); ax.set_xticklabels(["A", "B", "C", "Hybrid", "Rule", "Model"]); ax.set_title(f"batch size {B:,} (pooled medians)", fontsize=9)
axs[0].set_ylim(0, 1.1 * max(sum(max(st.loc[(B, s_)][c], 0) for c, _ in comp) for B in Bs for s_ in FIX + ["hybrid", "rule", "model"])); axs[0].set_ylabel("Median time [ms]"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=6, fontsize=8); fig.suptitle("Where the end-to-end time goes (held-out evaluation grid)"); fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{FG}/fig_v2_stage_breakdown.png", dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(11, 4)); x = np.arange(len(keys)); idx = [(k) for k in keys]
for i, (s, kind) in enumerate((("thread", "kernel"), ("warp", "kernel"), ("block", "kernel"), ("thread", "total"), ("warp", "total"), ("block", "total"))):
    vals = [S[(S.workload == k[0]) & (S.hot == k[1]) & (S.hot_fraction == k[2]) & (S.zipf == k[3]) & (S.batch_size == b300) & (S.strategy == s)][("kernel_median_ms" if kind == "kernel" else "median_ms")].iloc[0] for k in keys]
    ax.bar(x + i * 0.14, vals, 0.14, color=cmap[s], alpha=0.45 if kind == "kernel" else 1.0, label=f"{LAB[s]} {kind}")
ax.set_yscale("log"); ax.set_xticks(x + 0.35); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=7); ax.set_ylabel("Median time [ms]"); ax.legend(fontsize=6, ncol=6); ax.set_title(f"Kernel-only (light) versus end-to-end (dark) time, batch size {b300:,}"); fig.tight_layout(); fig.savefig(f"{FG}/fig_v2_kernel_vs_total.png", dpi=140); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4)); ss = FIX + ["fixed_thr", "rule", "model", "hybrid"]; ax.boxplot([100 * gap[s].values for s in ss], tick_labels=["A", "B", "C", "Fixed-thr", "Rule", "Model", "Hybrid"], showfliers=False); ax.set_ylabel("Gap to offline A/B/C oracle [%] (720 batches)"); ax.set_title("Oracle gap (selector time included for selectors; outliers hidden)"); fig.tight_layout(); fig.savefig(f"{FG}/fig_v2_oracle_gap.png", dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(9, 4)); Hh2 = Hh[Hh.batch_size == b300].copy(); Hh2["lab"] = Hh2.apply(label, axis=1); Hh2 = Hh2.sort_values("lab"); ax.bar(range(len(Hh2)), Hh2.share_cold, label="cold"); ax.bar(range(len(Hh2)), Hh2.share_warm, bottom=Hh2.share_cold, label="moderate"); ax.bar(range(len(Hh2)), Hh2.share_hot, bottom=Hh2.share_cold + Hh2.share_warm, label="hot")
ax.set_xticks(range(len(Hh2))); ax.set_xticklabels(Hh2.lab, rotation=60, ha="right", fontsize=6); ax.set_ylabel("Share of updates"); ax.legend(fontsize=7); ax.set_title(f"Hybrid class composition, calibrated thresholds, batch size {b300:,}"); fig.tight_layout(); fig.savefig(f"{FG}/fig_v2_hybrid_composition.png", dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4)); xx = np.arange(len(OM_)); ax.bar(xx - 0.2, OM_.speedup_T2_over_seq, 0.4, label="OpenMP T=2 / sequential"); ax.bar(xx + 0.2, OM_.parallel_speedup_T1_to_T2, 0.4, label="OpenMP T=2 / OpenMP T=1"); ax.axhline(1, color="k", lw=0.7); ax.axhline(2, color="k", ls=":", lw=0.7)
ax.set_xticks(xx); ax.set_xticklabels([f"{r.workload[:4]} {r.batch_size // 1000}k" for r in OM_.itertuples()], rotation=60, fontsize=7); ax.set_ylabel("Speedup"); ax.legend(fontsize=7); ax.set_title("OpenMP baseline on a 2-vCPU host (dotted line = ideal 2x)"); fig.tight_layout(); fig.savefig(f"{FG}/fig_v2_openmp.png", dpi=150); plt.close(fig)
for nme in ("throughput", "stage_breakdown", "kernel_vs_total", "oracle_gap", "hybrid_composition", "openmp"): manifest.append(dict(id=f"fig_v2_{nme}.png", kind="figure", value=f"{FG}/fig_v2_{nme}.png", description=nme, source="results/raw/*.csv, results/tables/v2_*.csv", calculation="see script figure section", script=SCRIPT))
pd.DataFrame(manifest).to_csv(f"{TB}/v2_traceability.csv", index=False)
with open("docs/results_traceability_v2.md", "w") as f:
    f.write("# Traceability of every number, table and figure from the full T4 evaluation (GENERATED by scripts/analyze_v2_eval.py)\nPrerequisite: `scripts/analyze.py` and `scripts/analyze_extra.py` (cost-model error and threshold-sensitivity tables) were run on the raw CSVs. Raw inputs and hashes: `results/gpu_t4_v2/SHA256SUMS.txt`.\nReproduce: `python3 scripts/analyze_v2_eval.py && python3 tests/test_v2_analysis.py`.\n\n| id | kind | value / file | description | source | calculation |\n|---|---|---|---|---|---|\n")
    for r in manifest: f.write("| " + " | ".join(str(r[k]).replace("|", "/").replace("\n", " ") for k in ("id", "kind", "value", "description", "source", "calculation")) + " |\n")
print(len(macros), "macros;", len(manifest), "manifest entries"); print(OG.round(3).to_string(index=False)); print(BEs.round(3).to_string(index=False)); print(OM_.round(2).head(4).to_string(index=False))
