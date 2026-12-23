# Claim-to-evidence audit
**S** supported by recorded data (script-reproduced, independently re-computed) · **I** inference, labelled as such · **U** not supported → not claimed.
Identifiers such as `\vAWins` are legacy macro-style ids of `number` rows in `results/tables/v2_traceability.csv`.
| # | Claim | Class | Evidence |
|---|---|---|---|
| 1 | Kernel A fastest in 708/720 evaluation batches (98.3%); B 9, C 3 | S | `\vAWins`; `v2_oracle_selector.csv` |
| 2 | No selector or hybrid strategy beats A in any evaluation cell (0 of 144 strategy–cell pairs); B and C 0/36 | S | `v2_breakeven.csv` |
| 3 | Hybrid beats the best fixed kernel in 6/720 batches (0.8%); median gap 148% | S | `v2_oracle_selector.csv` |
| 4 | Calibrated rule = constant "always A" (thresholds ∞); accuracy 98.3% = constant baseline | S | `config/thresholds.cfg`, `calibration_report.json`, eval.csv |
| 5 | Selector time 0.83 ms / 3.46 ms = 46% / 95% of A's end-to-end time | S | eval.csv `selector_ms` |
| 6 | Cost-model accuracy 91.8% < constant 98.3%; held-out MAPE 20–53%; CV 13–19% | S | `cost_model_error.csv`, calibration report |
| 7 | Base-degree weight not identifiable (std of ln(1+d) = 0.0033) | S | train.csv |
| 8 | Log relocation in 100% of GPU batches; reserve 73% / 43% of A's time | S | eval.csv |
| 9 | Host preparation dominates B, C, hybrid at 3e5; C's kernel 6.18 ms vs A 0.18 ms | S | `v2_stage_breakdown.csv` |
| 10 | …C's slowness due to one work item per small group; reservation cost due to full re-layout | I | code inspection, not profiled |
| 11 | Kernel-only winner ≠ end-to-end winner in 9/36 cells | S | eval.csv |
| 12 | Same pattern for the 60%-insert stream | S | `v2_insert_vs_mixed.csv` |
| 13 | OpenMP: T=1 1.02–1.66×, T=2 1.17–1.83× over sequential; T1→T2 1.03–1.36× (eff. 0.52–0.68) | S | `v2_openmp.csv`; grouping vs parallelism not separated beyond T=1 result |
| 14 | 170/170 GPU checks; racecheck 0 hazards; memcheck 0 errors | S | `logs/*.log`; sanitizers do not detect global-memory races |
| 15 | Evaluated binary = repository source | S | `diff` of src/include vs the build archive: identical |
| 16 | Why same-address atomics were cheap on T4 | **U** | not profiled; stated as unexplained |
| 17 | Generalisation to other GPUs, hosts, real graphs, larger batches | **U** | not tested; listed as NOT RUN |
| 18 | Suggested remedies (GPU-side grouping, amortised capacity, C only on hot groups) would help | **U** | suggestions only |
| 19 | Novelty of per-batch selection + per-source decomposition on a GPU update path | I | limited search |
