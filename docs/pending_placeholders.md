# Register of placeholders still in the paper (reports/common/paper.tex, abstract.tex)
Each item needs real GPU data; none may be filled with illustrative numbers.
| ID | Where | Needs | Source files |
|----|-------|-------|--------------|
| A0 | Abstract | measured GPU throughput, oracle gap, hybrid helps/hurts | analyze.py digest |
| E-env | Sec. Experimental Setup | GPU model, CC, CUDA/driver, nvcc/g++ versions, flags, CPU, threads | `results/raw/*.meta.txt` |
| R1 | Results | throughput of A/B/C per workload and batch size (eval) | fig1_throughput, summary_by_case.csv |
| R2 | Results | kernel-only vs end-to-end | fig3_kernel_vs_total |
| R3 | Results | selector overhead on GPU runs, selection accuracy | selection_accuracy.csv |
| R4 | Results | hybrid vs best single vs adaptive single; composition | ablation_single_vs_hybrid.csv, fig4 |
| R5 | Results | cost-model CV and eval prediction error | calibration_report.json, cost_model_error.csv |
| R6 | Results | break-even / per-stage breakdown vs batch size | fig3, summary |
| R7 | Results | oracle gap on held-out eval; second GPU type and real graph | fig2, oracle_gap.csv |
| R8 | Results | insert-only vs 60%-insert streams | repeat with `--insf 0.6` |
| R9 | Results | OpenMP speedup/efficiency T∈{1,2} on multi-core host | omp_scaling.csv |
| R10 | Results | GPU test suite (170 checks) and compute-sanitizer | Colab Cells 5–6 |
| R11 | Results | threshold sensitivity | calibration_report.json |
| C0 | Conclusion | outcome statement | after R1–R11 |
Administrative placeholders: author names, affiliations, e-mails (both wrappers); target conference; Springer template identity check.
