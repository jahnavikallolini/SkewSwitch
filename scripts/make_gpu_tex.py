#!/usr/bin/env python3
"""Generate reports/common/gpu_results.tex (the GPU results subsection) from RECORDED results.

  python3 scripts/make_gpu_tex.py                      # writes the file; blocked mode if results/raw/eval.csv is absent
  python3 scripts/make_gpu_tex.py --results results --calib results/processed/calibration_report.json

Blocked mode: every GPU experiment gets an explicit NOT EXECUTED box (blocker, impact, missing evidence). Nothing is invented.
Real mode: tables/figures are rendered from results/tables/*.csv and results/figures/*.png; interpretation text is NOT generated:
write it by hand into reports/common/analysis_R<k>.tex (included automatically; a visible 'interpretation needed' box is shown until it exists).
Synthetic fixtures are refused unless --allow-synthetic (outputs then carry the SYNTHETIC_ prefix and a watermark box)."""
import argparse, json, os, re
import pandas as pd

BLOCKER = ("No CUDA-capable GPU is available in the authoring environment (no NVIDIA device, driver or PCI device; Google Colab, Kaggle and other GPU services are unreachable; "
           "no credentials; no browser or remote-execution tool). The experiment is implemented and scripted but was not executed.")
OVERRIDE = {"R9": "The environment exposes a single usable CPU core (1 vCPU, hardware concurrency 1) and no multi-core host is reachable; this blocker is unrelated to the GPU. The experiment is implemented and scripted but could not be run meaningfully."}
ITEMS = {
 "R1": ("Individual kernel throughput (RQ1)", "Throughput, kernel-only and end-to-end time of Kernels A, B, C per workload and batch size on the evaluation split are unknown; RQ1 is not answered.", "results/tables/summary\\_by\\_case.csv, Fig.\\ throughput"),
 "R2": ("Kernel vs.\\ end-to-end time", "The share of preprocessing, reservation, transfers, kernels and synchronisation on a GPU is unknown; only host-side CPU stage costs were measured (Tables~\\ref{tab:cpu}, \\ref{tab:cpumixed}).", "results/tables/stage\\_breakdown.csv"),
 "R3": ("Selector overhead and accuracy", "Selection accuracy against the offline oracle cannot be computed because the oracle needs per-kernel GPU timings; GPU-side selector overhead relative to total time is unknown (host cost only: Table~\\ref{tab:cpu}).", "results/tables/selection\\_accuracy.csv"),
 "R4": ("Hybrid vs.\\ single-kernel", "Whether hybrid decomposition helps or hurts relative to the best fixed kernel and to single-kernel adaptive selection is unknown; RQ3 is not answered.", "results/tables/ablation\\_single\\_vs\\_hybrid.csv, hybrid composition"),
 "R5": ("Cost-model evaluation", "No training timings exist, so the cost model has not been fitted and has no cross-validation or held-out error; RQ4 is not answered. (The fitting code is tested only by recovering a known synthetic model.)", "config/cost\\_model.cfg, results/processed/calibration\\_report.json, results/tables/cost\\_model\\_error.csv"),
 "R6": ("Break-even analysis", "The batch sizes and skew levels at which adaptation pays off, and the overhead budget at which it stops paying, are unknown; RQ5 is not answered.", "results/tables/breakeven.csv"),
 "R7": ("Oracle gap and generalisation", "Oracle gaps of fixed-threshold, rule, model and hybrid strategies on held-out workloads are unknown; RQ6 is not answered. Even after a first GPU run, cross-GPU and real-dataset generalisation additionally need a second GPU type and a real graph.", "results/tables/oracle\\_gap.csv"),
 "R8": ("Insert-only vs.\\ mixed updates on GPU", "GPU behaviour for insert-only versus 60\\%-insert streams is unknown. Host-side CPU stage costs for both are reported (Tables~\\ref{tab:cpu}, \\ref{tab:cpumixed}).", "results/mixed/tables/*.csv"),
 "R9": ("OpenMP scaling", "Speedup and efficiency at 1 and 2 threads cannot be measured. A 2-thread run on one core would be oversubscribed and is not reported; the one-thread numbers in Table~\\ref{tab:cpu} are not parallel speedup (probably a locality effect, not isolated).", "results/tables/omp\\_scaling.csv"),
 "R10": ("GPU correctness and sanitizers", "The GPU test suite (170 checks when all pass), compute-sanitizer memcheck and racecheck have not been run. The 268 host checks are not GPU evidence. Correctness of the CUDA kernels is therefore unverified.", "results/logs/gpu\\_test.log, racecheck.log, memcheck.log"),
 "R11": ("Threshold sensitivity", "Thresholds cannot be calibrated without training timings; training regret, sensitivity and held-out performance of thresholds are unknown.", "results/processed/calibration\\_report.json, results/tables/threshold\\_sensitivity.csv"),
}
def esc(x):
    return re.sub(r"([_%#&$])", r"\\\1", str(x)) if not isinstance(x, float) else f"{x:.3g}"
def blocked(k):
    t, imp, miss = ITEMS[k]
    return (f"\\par\\noindent\\fbox{{\\parbox{{0.93\\linewidth}}{{\\textbf{{NOT EXECUTED --- {k}: {t}.}} \\emph{{Blocker:}} {OVERRIDE.get(k, BLOCKER)} \\emph{{Impact:}} {imp} \\emph{{Evidence still missing:}} {miss}.}}}}\\par\\smallskip\n")
def table(df, caption, label, fmt=None):
    df = df.copy(); cols = list(df.columns)
    rows = "\n".join(" & ".join(esc(v if not isinstance(v, float) else round(v, 3)) for v in r) + "\\\\" for r in df.itertuples(index=False))
    return (f"\\begin{{table*}}[t]\\centering\\small\\caption{{{caption}}}\\label{{{label}}}\\resizebox{{\\textwidth}}{{!}}{{\\begin{{tabular}}{{{'l' * len(cols)}}}\\toprule\n" + " & ".join(esc(c) for c in cols) + "\\\\\\midrule\n" + rows + "\n\\bottomrule\\end{tabular}}\\end{table*}\n")
def fig(path, caption, label):
    return f"\\begin{{figure}}[t]\\centering\\includegraphics[width=\\columnwidth]{{{path}}}\\caption{{{caption}}}\\label{{{label}}}\\end{{figure}}\n"
def analysis(k, figdir):
    return f"\\IfFileExists{{../common/analysis_{k}.tex}}{{\\input{{../common/analysis_{k}.tex}}}}{{\\par\\noindent\\fbox{{\\parbox{{0.93\\linewidth}}{{\\textbf{{Interpretation of {k} not yet written.}} Tables above are generated; the analysis text must be written against them.}}}}\\par}}\n"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--calib", default="results/processed/calibration_report.json")
    ap.add_argument("--out", default="reports/common/gpu_results.tex"); ap.add_argument("--prefix", default=""); ap.add_argument("--figpath", default="../../results/figures"); ap.add_argument("--allow-synthetic", action="store_true"); a = ap.parse_args()
    R = a.results; T = lambda n: os.path.join(R, "tables", a.prefix + n); have = os.path.exists(os.path.join(R, "raw", "eval.csv")) or (a.prefix and os.path.exists(T("summary_by_case.csv")))
    out = ["% GENERATED by scripts/make_gpu_tex.py -- do not edit by hand.\n"]
    if a.prefix and not a.allow_synthetic: raise SystemExit("refusing SYNTHETIC prefix without --allow-synthetic")
    if not have:
        out.append("\\textbf{Status: the GPU evaluation was not executed (see the boxes below); this paper is incomplete with respect to RQ1--RQ6.}\n")
        out.append("\\textbf{Execution environment for GPU runs.} None available. ")
        out.append("Verified authoring environment (CPU only): " + "see Sec.~\\ref{sec:setup}.\n\n")
        for k in ITEMS: out.append(blocked(k))
    else:
        if a.prefix: out.append("\\par\\noindent\\fbox{\\textbf{SYNTHETIC TEST FIXTURE --- NOT MEASUREMENTS. Mechanics test of the generator only.}}\\par\n")
        meta = os.path.join(R, "raw", "eval.csv.meta.txt"); out.append("\\textbf{Execution environment for GPU runs} (from the run metadata):\\begin{small}\\begin{verbatim}\n" + (open(meta).read() if os.path.exists(meta) else "(metadata file missing)") + "\\end{verbatim}\\end{small}\n")
        def add(k, body): out.append("\\subsubsection*{" + k + ": " + ITEMS[k][0] + "}\n" + body + analysis(k, a.figpath))
        S = pd.read_csv(T("summary_by_case.csv")); P = S[S.strategy.isin(["thread", "warp", "block"])].pivot_table(index=["case", "batch_size"], columns="strategy", values="throughput_Mups").reset_index()
        add("R1", table(P, "Median end-to-end throughput [M updates/s], evaluation split (rows with $n<100$ samples would be flagged).", "tab:r1") + fig(f"{a.figpath}/{a.prefix}fig1_throughput.png", "Throughput by workload.", "fig:r1"))
        B = pd.read_csv(T("stage_breakdown.csv")); B = B[B.strategy.isin(["thread", "warp", "block", "hybrid"]) & (B.batch_size == B.batch_size.max())]
        add("R2", table(B[["case", "strategy", "prep_ms", "reserve_ms", "h2d_ms", "kernel_ms", "selector_ms", "other_ms", "total_ms", "dominant_stage"]], "Median stage times [ms] at the largest evaluation batch size.", "tab:r2") + fig(f"{a.figpath}/{a.prefix}fig3_kernel_vs_total.png", "Kernel-only versus end-to-end time.", "fig:r2"))
        add("R3", table(pd.read_csv(T("selection_accuracy.csv")), "Selection accuracy against the offline oracle and median selector overhead.", "tab:r3"))
        add("R4", table(pd.read_csv(T("ablation_single_vs_hybrid.csv")), "Median total time [ms]: fixed kernels, adaptive single-kernel and hybrid.", "tab:r4") + (fig(f"{a.figpath}/{a.prefix}fig4_hybrid_composition.png", "Updates per kernel class under hybrid decomposition.", "fig:r4") if os.path.exists(os.path.join(R, "figures", a.prefix + "fig4_hybrid_composition.png")) else ""))
        cal = json.load(open(a.calib)); CM = pd.DataFrame(cal["cost_model"]).T.reset_index().rename(columns={"index": "kernel"})
        ce = T("cost_model_error.csv"); add("R5", table(CM, "Cost model fitted on TRAIN rows only: ridge strength, leave-one-case-out CV and training error (log-time).", "tab:r5a") + (table(pd.read_csv(ce), "Held-out (evaluation) prediction error of the training-fitted cost model.", "tab:r5b") if os.path.exists(ce) else ""))
        add("R6", table(pd.read_csv(T("breakeven_by_batch_size.csv")), "Break-even versus the training-chosen default kernel: share of evaluation cases with net benefit.", "tab:r6") + fig(f"{a.figpath}/{a.prefix}fig5_breakeven.png", "Break-even of adaptive strategies.", "fig:r6"))
        add("R7", table(pd.read_csv(T("oracle_gap.csv")), "Gap to the offline oracle on held-out evaluation workloads (total/oracle $-1$).", "tab:r7") + fig(f"{a.figpath}/{a.prefix}fig2_oracle_gap.png", "Oracle gap.", "fig:r7") + "\\emph{Generalisation scope:} one GPU and synthetic graphs only unless stated otherwise in the environment block.\n")
        mixed = os.path.join(R, "mixed", "tables", a.prefix + "oracle_gap.csv"); add("R8", table(pd.read_csv(mixed), "Oracle gap for the 60\\%-insert stream.", "tab:r8") if os.path.exists(mixed) else blocked("R8"))
        om = T("omp_scaling.csv"); omp = pd.read_csv(om) if os.path.exists(om) else None
        add("R9", table(omp, "OpenMP speedup and efficiency.", "tab:r9") if omp is not None and omp.threads.nunique() > 1 else blocked("R9"))
        logs = {n: os.path.join(R, "logs", n) for n in ("gpu_test.log", "racecheck.log", "memcheck.log")}
        if all(os.path.exists(p) for p in logs.values()):
            body = "".join(f"\\textbf{{{n}}} (last lines):\\begin{{small}}\\begin{{verbatim}}\n" + "\n".join(open(p).read().strip().splitlines()[-4:]) + "\n\\end{verbatim}\\end{small}\n" for n, p in logs.items()); add("R10", body)
        else: add("R10", blocked("R10"))
        ts = pd.read_csv(T("threshold_sensitivity.csv")).sort_values("train_regret").head(8); add("R11", table(ts, "Rule thresholds: training regret (selection criterion) and post-hoc evaluation regret (diagnostic only; nothing was selected from it).", "tab:r11") + (table(pd.read_csv(T("hybrid_threshold_sensitivity.csv")), "Hybrid per-source thresholds: training and post-hoc evaluation ratios to the oracle.", "tab:r11b") if os.path.exists(T("hybrid_threshold_sensitivity.csv")) else ""))
    open(a.out, "w").write("".join(out)); print("wrote", a.out, "(real mode)" if have else "(blocked mode)")
if __name__ == "__main__":
    main()
