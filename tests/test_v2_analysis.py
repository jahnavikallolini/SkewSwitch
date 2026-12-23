#!/usr/bin/env python3
"""Independent stdlib-only (csv + statistics) re-computation of key numbers of scripts/analyze_v2_eval.py, compared with the `number` rows of results/tables/v2_traceability.csv."""
import csv, re, statistics as st, sys, collections, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent.as_posix()
def load_numbers(path):
    """Expected values: the `number` rows (id, value) of a generated traceability CSV. Later rows override earlier ones."""
    with open(path, encoding="utf8", newline="") as f: return {r["id"].lstrip("\\"): r["value"] for r in csv.DictReader(f) if r["kind"] == "number"}
mac = load_numbers(f"{ROOT}/results/tables/v2_traceability.csv")
ok = fail = 0
def check(c, m):
    global ok, fail
    if c: ok += 1
    else: fail += 1; print("FAIL:", m)
def load(name):
    P = collections.defaultdict(dict); rows = list(csv.DictReader(open(f"{ROOT}/results/raw/{name}.csv")))
    for r in rows: P[(r["workload"], r["hot"], r["hot_fraction"], r["zipf"], r["batch_size"], r["trial"], r["batch_idx"])][r["strategy"]] = r
    return rows, P
rows, P = load("eval"); tot = lambda k, s: float(P[k][s]["total_ms"]); FIX = ("thread", "warp", "block")
check(len(rows) == 12960 and len(P) == 720 and all(len(v) == 18 for v in P.values()), "eval structure: 720 batches x 18 strategies")
best = {k: min(FIX, key=lambda s: tot(k, s)) for k in P}; orc = {k: tot(k, best[k]) for k in P}
cnt = collections.Counter(best.values()); check(str(cnt["thread"]) == mac["vAWins"] and str(cnt["warp"]) == mac["vBWins"] and str(cnt["block"]) == mac["vCWins"], f"winners {cnt}")
check(f"{100 * cnt['thread'] / 720:.1f}" == mac["vAWinsPct"], "A wins %"); hyb = sum(tot(k, "hybrid") < orc[k] for k in P); check(str(hyb) == mac["vHybBestN"] and f"{100 * hyb / 720:.1f}" == mac["vHybBestPct"], f"hybrid beats best fixed {hyb}")
for s, key in (("rule", "vRuleAcc"), ("model", "vModelAcc"), ("fixed_thr", "vFixedAcc")):
    acc = sum(P[k][s]["chosen"] == best[k] for k in P) / 720; check(f"{100 * acc:.1f}" == mac[key], f"{s} accuracy {100 * acc:.1f} vs {mac[key]}")
check(sum(P[k]["rule"]["chosen"] == "thread" for k in P) == int(mac["vRuleChoseA"]) and sum(P[k]["model"]["chosen"] == "block" for k in P) == int(mac["vModelChoseC"]), "choice counts")
for s, key in (("warp", "vGapBMed"), ("block", "vGapCMed"), ("hybrid", "vGapHybMed"), ("rule", "vGapRuleMed"), ("model", "vGapModelMed"), ("fixed_thr", "vGapFixedMed")):
    g = st.median(tot(k, s) / orc[k] - 1 for k in P); check(f"{100 * g:,.0f}".replace(",", "{,}") == mac[key], f"{s} median gap {100 * g:.1f} vs {mac[key]}")
check(f"{100 * st.mean(tot(k, 'thread') / orc[k] - 1 for k in P):.2f}" == mac["vGapAMean"], "always-A mean gap")
for B, key in ((30000, "vSelThirty"), (300000, "vSelThreeHundred")): check(f"{st.median(float(P[k]['rule']['selector_ms']) for k in P if int(k[4]) == B):.2f}" == mac[key], f"selector median at {B}")
for B, key in ((30000, "vSelOverAThirty"), (300000, "vSelOverAThreeHundred")): v = st.median(float(P[k]['rule']['selector_ms']) / tot(k, 'thread') for k in P if int(k[4]) == B); check(f"{100 * v:,.0f}" == mac[key], f"selector/A at {B}: {100 * v:.1f}")
check(f"{100 * st.mean(int(P[k][s]['relocated']) for k in P for s in FIX + ('rule', 'model', 'fixed_thr', 'hybrid')):,.0f}" == mac["vReloc"], "relocation share")
cells = collections.defaultdict(list)
for k in P: cells[k[:5]].append(k)
mism = sum(min(FIX, key=lambda s: st.median(float(P[k][s]["kernel_ms"]) for k in v)) != min(FIX, key=lambda s: st.median(tot(k, s) for k in v)) for v in cells.values()); check(str(mism) == mac["vKernelMismatch"], f"kernel/end-to-end winner mismatches {mism}")
check(str(sum(st.median(float(P[k]["warp"]["kernel_ms"]) for k in v) < st.median(float(P[k]["thread"]["kernel_ms"]) for k in v) for v in cells.values())) == mac["vKBFaster"], "cells where B kernel < A kernel")
default = "thread"; trm = {s: st.mean(float(r["total_ms"]) for r in csv.DictReader(open(f"{ROOT}/results/raw/train.csv")) if r["strategy"] == s) for s in FIX}; check(min(trm, key=trm.get) == default and mac["vDefaultKernel"] == "Kernel A", f"train default kernel {trm}")
ben = sum(st.median(tot(k, s) for k in v) < st.median(tot(k, default) for k in v) for v in cells.values() for s in ("fixed_thr", "rule", "model", "hybrid")); check(str(ben) == mac["vBenefAdaptive"] == "0", f"adaptive beneficial cells {ben}")
sp = {B: [st.median(tot(k, "cpu_seq") for k in v) / st.median(tot(k, "thread") for k in v) for c, v in cells.items() if c[4] == str(B)] for B in (30000, 300000)}
check(f"{min(sp[300000]):.1f}" == mac["vSpdASeqMinThreeHundred"] and f"{max(sp[300000]):.1f}" == mac["vSpdASeqMaxThreeHundred"] and f"{min(sp[30000]):.1f}" == mac["vSpdASeqMinThirty"], "A over seq speedup range")
H = collections.defaultdict(dict)
for k in P: H[k[:5]] = H[k[:5]]
rowsm, Pm = load("eval_mixed"); bm = {k: min(FIX, key=lambda s: float(Pm[k][s]["total_ms"])) for k in Pm}; check(f"{100 * sum(v == 'thread' for v in bm.values()) / 720:.1f}" == mac["vMixAWinsPct"], "mixed: A wins %")
check(f"{100 * sum(Pm[k]['rule']['chosen'] == bm[k] for k in Pm) / 720:.1f}" == mac["vMixRuleAcc"], "mixed rule accuracy")
cal = json.load(open(f"{ROOT}/results/processed/calibration_report.json")); check(f"{100 * min(v['cv_mean_abs_log_error'] for v in cal['cost_model'].values()):,.0f}" == mac["vCVMin"], "CV error min"); check(cal["rule"]["batch_moderate_contention"] == float("inf") and cal["rule"]["batch_hotspot_contention"] is None, "calibrated rule = always A (moderate=inf, no block)")
o1 = {(r["workload"], r["batch_size"], r["trial"], r["batch_idx"]): float(r["total_ms"]) for r in csv.DictReader(open(f"{ROOT}/results/raw/omp_t1.csv")) if r["strategy"] == "cpu_omp"}; o2 = {(r["workload"], r["batch_size"], r["trial"], r["batch_idx"]): float(r["total_ms"]) for r in csv.DictReader(open(f"{ROOT}/results/raw/omp_t2.csv")) if r["strategy"] == "cpu_omp"}
byc = collections.defaultdict(list)
for k in o1: byc[k[:2]].append(k)
ps = [st.median(o1[k] for k in v) / st.median(o2[k] for k in v) for v in byc.values()]; check(f"{min(ps):.2f}" == mac["vOmpParMin"] and f"{max(ps):.2f}" == mac["vOmpParMax"], f"OpenMP T1->T2 speedup range {min(ps):.2f}-{max(ps):.2f}")
check(float(mac["vGpuFail"]) == 0 and mac["vGpuChecks"] == "170" and mac["vCpuSuites"] == "7", "test evidence macros")
tr = list(csv.DictReader(open(f"{ROOT}/results/raw/train.csv"))); ev_ = list(csv.DictReader(open(f"{ROOT}/results/raw/eval.csv"))); check(not ({r["graph_seed"] for r in tr} & {r["graph_seed"] for r in ev_}) and not ({r["batch_size"] for r in tr} & {r["batch_size"] for r in ev_}), "train/eval disjoint graph seeds and batch sizes")
print(f"RESULT: {ok} checks passed, {fail} failed"); sys.exit(1 if fail else 0)
