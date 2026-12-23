#!/usr/bin/env python3
"""Automated tests of the calibration/analysis workflow on a SYNTHETIC fixture (mechanics only; nothing here is a result).
Checks: train/eval guards, synthetic-data guard, cfg stamping, calibration quality on the fixture's known structure,
oracle-gap/selection-accuracy mechanics, SYNTHETIC stamping of outputs, and that the C++ loaders accept the generated cfgs."""
import json, os, subprocess, sys, tempfile, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
py = sys.executable; tmp = tempfile.mkdtemp(prefix="sw_pipe_"); fails = 0; passes = 0
def run(args, **kw): return subprocess.run([py] + args, capture_output=True, text=True, **kw)
def check(cond, msg):
    global fails, passes
    if cond: passes += 1
    else: fails += 1; print("  FAIL:", msg)
subprocess.run([py, "tests/make_synthetic_fixture.py", tmp], check=True)
tr, ev = f"{tmp}/synthetic_train.csv", f"{tmp}/synthetic_eval.csv"; cfg = f"{tmp}/cfg"; rep = f"{tmp}/rep.json"; res = f"{tmp}/res"
print("[guards]")
r = run(["scripts/calibrate.py", "--train", tr, "--out-dir", cfg, "--report", rep]); check(r.returncode != 0 and "SYNTHETIC" in r.stdout + r.stderr, "calibrate refuses synthetic data without flag")
r = run(["scripts/calibrate.py", "--train", ev, "--allow-synthetic", "--out-dir", cfg, "--report", rep]); check(r.returncode != 0 and "split='train'" in r.stdout + r.stderr, "calibrate refuses eval rows")
r = run(["scripts/analyze.py", "--eval", tr, "--allow-synthetic", "--out", res]); check(r.returncode != 0 and "split='eval'" in r.stdout + r.stderr, "analyze refuses train rows")
mixed = f"{tmp}/mixed.csv"; lines = open(tr).read().splitlines(); open(mixed, "w").write("\n".join(lines + [l for l in open(ev).read().splitlines()[1:6]]) + "\n")
r = run(["scripts/calibrate.py", "--train", mixed, "--allow-synthetic", "--out-dir", cfg, "--report", rep]); check(r.returncode != 0, "calibrate refuses a train file contaminated with eval rows")
print("[calibration]")
r = run(["scripts/calibrate.py", "--train", tr, "--allow-synthetic", "--out-dir", cfg, "--report", rep]); check(r.returncode == 0, "calibrate runs on synthetic train")
d = json.load(open(rep)); thr = open(f"{cfg}/thresholds.cfg").read(); cm = open(f"{cfg}/cost_model.cfg").read()
check("trained_on = train" in thr and "trained_on = train" in cm and "SYNTHETIC" in thr, "cfgs stamped trained_on=train and SYNTHETIC")
check(all(0 < d["cost_model"][k]["cv_mean_abs_log_error"] < 5 for k in ("thread", "warp", "block")), "cost-model CV error is computed and finite (fixture is NOT log-linear, so no tight bound is asserted)")
check(d["rule"]["mean_regret_train"] < 0.25, "rule thresholds reach low mean regret on fixture")
check(d["hybrid"] is not None and d["hybrid"]["best"].startswith("hybrid_w"), "hybrid sweep thresholds selected")
check(all(len(sha) == 64 for sha in d["train_files"].values()), "train file hashes recorded")
print("[analysis]")
r = run(["scripts/analyze.py", "--eval", ev, "--model", f"{cfg}/cost_model.cfg", "--allow-synthetic", "--out", res]); check(r.returncode == 0, "analyze runs on synthetic eval: " + r.stderr[-200:])
import pandas as pd
check(os.path.exists(f"{res}/tables/SYNTHETIC_oracle_gap.csv") and os.path.exists(f"{res}/figures/SYNTHETIC_fig1_throughput.png"), "outputs are stamped SYNTHETIC_")
g = pd.read_csv(f"{res}/tables/SYNTHETIC_oracle_gap.csv").set_index("strategy"); a = pd.read_csv(f"{res}/tables/SYNTHETIC_selection_accuracy.csv").set_index("strategy")
check(g.loc["rule", "median"] < 0.2 and g.loc["thread", "mean"] > g.loc["rule", "mean"], "oracle gap: calibrated rule is closer to the oracle than always-thread on the fixture")
check(a.loc["rule", "accuracy"] > 0.85 and a.loc["fixed_thr", "accuracy"] < a.loc["rule", "accuracy"], "selection accuracy mechanics (fixture rows pick the noise-free best kernel; 3% noise flips near-ties)")
check((g["median"] >= -1e-9).loc[["thread", "warp", "block"]].all(), "fixed-kernel oracle gaps are >= 0 (oracle is the per-batch minimum)")
print("[C++ loaders accept the generated cfgs]")
exe = f"{tmp}/cfgtest"
c = subprocess.run(["g++", "-std=c++17", "-O1", "-fopenmp", "-Iinclude", "tests/test_cfg_compat.cpp", "src/selector.cpp", "src/skew_detector.cpp", "src/cpu_openmp.cpp", "src/graph.cpp", "-o", exe], capture_output=True, text=True)
check(c.returncode == 0, "test_cfg_compat compiles: " + c.stderr[-200:])
if c.returncode == 0:
    r = subprocess.run([exe, f"{cfg}/thresholds.cfg", f"{cfg}/cost_model.cfg"], capture_output=True, text=True); check(r.returncode == 0, "C++ loads python-written cfgs: " + r.stdout[-200:])
print("[fit_ridge recovers a KNOWN log-linear model]")
sys.path.insert(0, "scripts"); import numpy as np; from calibrate import fit_ridge
rng = np.random.default_rng(1); n = 400
X = np.column_stack([np.ones(n), rng.uniform(8, 14, n), rng.uniform(0, 8, n), rng.uniform(0, 10, n), rng.uniform(0, 1, n), rng.uniform(2, 12, n), rng.uniform(0, 3, n)])
w_true = np.array([-3.0, 0.9, 0.15, 0.05, 0.4, -0.1, 0.02]); y = X @ w_true + rng.normal(0, 0.01, n)
w = fit_ridge(X, y, 1e-3); check(np.max(np.abs(w - w_true)) < 0.05, f"weights recovered (max abs err {np.max(np.abs(w - w_true)):.4f})")
check(np.max(np.abs(X @ w - y)) < 0.1, "predictions on RAW features match (standardisation correctly undone)")
w_big = fit_ridge(X, y, 1e4); check(np.linalg.norm(w_big[1:]) < np.linalg.norm(w[1:]), "larger ridge strength shrinks weights")
print("[analyze_extra + make_gpu_tex]")
res2 = f"{tmp}/res_extra"; os.makedirs(res2, exist_ok=True)
r = run(["scripts/analyze_extra.py", "--eval", ev, "--train", tr, "--calib", rep, "--allow-synthetic", "--out", res]); check(r.returncode == 0, "analyze_extra runs: " + r.stderr[-200:])
r2 = run(["scripts/analyze_extra.py", "--eval", tr, "--train", tr, "--calib", rep, "--allow-synthetic", "--out", res2]); check(r2.returncode != 0, "analyze_extra refuses train rows as eval")
r3 = run(["scripts/analyze_extra.py", "--eval", ev, "--train", ev, "--calib", rep, "--allow-synthetic", "--out", res2]); check(r3.returncode != 0, "analyze_extra refuses eval rows as train (default kernel must come from train)")
import pandas as pd
trd = pd.read_csv(tr); expect = trd[trd.strategy.isin(["thread", "warp", "block"])].groupby("strategy").total_ms.mean().idxmin()
be = pd.read_csv(f"{res}/tables/SYNTHETIC_breakeven.csv"); check((be.default_kernel == expect).all(), f"break-even default kernel ({expect}) is the train-argmin")
ts = pd.read_csv(f"{res}/tables/SYNTHETIC_threshold_sensitivity.csv"); check(ts.chosen_on_train.sum() >= 1 and abs(ts[ts.chosen_on_train].train_regret.min() - ts.train_regret.min()) < 1e-12, "chosen thresholds are the train-regret minimiser")
check(os.path.exists(f"{res}/tables/SYNTHETIC_stage_breakdown.csv") and os.path.exists(f"{res}/figures/SYNTHETIC_fig5_breakeven.png"), "stage breakdown and break-even figure written")
empty = f"{tmp}/empty_results"; os.makedirs(empty, exist_ok=True); blk = f"{tmp}/blocked.tex"
r = run(["scripts/make_gpu_tex.py", "--results", empty, "--out", blk]); txt = open(blk).read()
check(r.returncode == 0 and txt.count("NOT EXECUTED") == 11 and "PENDING" not in txt, "blocked mode: 11 explicit NOT EXECUTED boxes, no PENDING")
check("single usable CPU core" in txt and txt.count("Google Colab, Kaggle") == 10, "R9 states its own (CPU-core) blocker, others the GPU blocker")
real = f"{tmp}/real.tex"; r = run(["scripts/make_gpu_tex.py", "--results", res, "--prefix", "SYNTHETIC_", "--calib", rep, "--out", real, "--allow-synthetic"]); check(r.returncode == 0 and "SYNTHETIC TEST FIXTURE" in open(real).read(), "real mode on fixture works and carries a SYNTHETIC watermark")
r = run(["scripts/make_gpu_tex.py", "--results", res, "--prefix", "SYNTHETIC_", "--calib", rep, "--out", real]); check(r.returncode != 0, "generator refuses SYNTHETIC prefix without --allow-synthetic")
shutil.rmtree(tmp)
print(f"\nRESULT: {passes} checks passed, {fails} failed"); sys.exit(1 if fails else 0)
