# Results guide

This folder holds the recorded benchmark data and everything derived from it. The **current** evidence is the full evaluation of this repository on one Tesla T4 (insert-only and 60%-insert streams, OpenMP at T=1,2). Older material is marked *historical*. Nothing here was produced on AMD hardware, a second GPU type or a real graph dataset.

Number-by-number traceability for the current evaluation: [docs/results_traceability_v2.md](../docs/results_traceability_v2.md). Per-claim evidence classes: [docs/claim_evidence_audit.md](../docs/claim_evidence_audit.md). Limits: [docs/limitations.md](../docs/limitations.md).

## Layout
| Path | Content | Status |
|---|---|---|
| [raw/](raw/) | Original benchmark CSVs and their `*.meta.txt`. Treat as read-only. | |
| [raw/train.csv](raw/train.csv), [eval.csv](raw/eval.csv) | Insert-only training grid (8,424 rows) and held-out evaluation grid (12,960 rows) on the T4 | **current** |
| [raw/train_mixed.csv](raw/train_mixed.csv), [eval_mixed.csv](raw/eval_mixed.csv) | Same, for the 60%-insert stream | **current** |
| [raw/omp_t1.csv](raw/omp_t1.csv), [omp_t2.csv](raw/omp_t2.csv) | OpenMP T=1 and T=2 runs (2 vCPUs) | **current** |
| [raw/hardware_gpu_host.txt](raw/hardware_gpu_host.txt) | T4 host environment capture | **current** |
| [raw/smoke.csv](raw/smoke.csv) | Smoke-test run; not used for any claim | minor |
| [raw/cpu_bench_ins.csv](raw/cpu_bench_ins.csv), [cpu_bench_mixed.csv](raw/cpu_bench_mixed.csv), [hardware.txt](raw/hardware.txt) | CPU-only host-stage benchmark from the authoring container (1 vCPU, different host from the T4 runs, never compared with them) | historical, still valid for what it measures |
| [tables/](tables/) | Derived CSV tables. `v2_*.csv` are written by `scripts/analyze_v2_eval.py` and are the current tables. The unprefixed tables (`oracle_gap.csv`, `summary_by_case.csv`, `cost_model_error.csv`, …) come from `scripts/analyze.py` / `analyze_extra.py` and feed them. `cpu_stage_costs.csv` is from the CPU-only benchmark. | current (`cpu_*`: historical) |
| [figures/](figures/) | `fig_v2_*.png` are the current figures. `fig1`–`fig5` are the older `analyze.py` figure set from the same eval data. `cpu_*.png` are from the CPU-only benchmark. | current / historical as noted |
| [processed/](processed/) | [calibration_report.json](processed/calibration_report.json) (train-only calibration record) and [digest.md](processed/digest.md) (auto-generated eval summary) | current |
| [mixed/](mixed/) | Tables, figures and digest for the 60%-insert stream (`analyze.py` output) | current |
| [gpu_t4_v2/](gpu_t4_v2/) | The returned results archive from the full T4 run and `SHA256SUMS.txt` | **current**, original artefact |
| [gpu_t4_v1/](gpu_t4_v1/) | Early-snapshot T4 run (Kernels A and B and a default-threshold selector only), analysed separately with its own tables, figures, logs, notebook and source archive | historical, kept as replication |
| [logs/](logs/) | Tesla T4 / Colab run logs: correctness suite, sanitizers, benchmarks, calibration (13 files, tracked through explicit `.gitignore` exceptions). Authoring-environment logs are not tracked. | **current** |

Calibration outputs that the benchmarks consume are in [../config/](../config/) (`thresholds.cfg`, `cost_model.cfg`, and `mixed/` for the 60%-insert stream). They are stamped `trained_on = train`.

## Provenance and integrity
- [gpu_t4_v2/SHA256SUMS.txt](gpu_t4_v2/SHA256SUMS.txt) lists SHA-256 hashes of the v2 archive, the six raw CSVs and the four config files. [gpu_t4_v1/SHA256SUMS.txt](gpu_t4_v1/SHA256SUMS.txt) does the same for v1.
- [logs/](logs/) holds the T4/Colab logs: `gpu_test.log` (170/170), `racecheck.log`, `memcheck.log`, `cpu_tests.log` (the 7 CPU/workflow suites on the Colab host, 316 checks), `gpu_info.log`, `bench_{train,eval}[_mixed].log`, `calibrate[_mixed].log` and `omp_t{1,2}.log`. Each is byte-identical to the copy inside the v2 archive (`unzip -l results/gpu_t4_v2/skewswitch_results_as_returned.zip`).
- Logs from the CPU-only authoring container (`cpu_tests_gxx12.log`, `cpu_tests_gxx13.log`, `mutation_check.log`, `gpu_probe.log`, `no_gpu_commands.log`, `nvcc_build.log`) are deliberately **not tracked**; they are **not** T4 evidence. Copies are in the v2 archive.
- The source archive the T4 binary was built from (`SkewSwitch_final.zip`) is not in this repository; see [docs/evidence_audit.md](../docs/evidence_audit.md).
- Do not edit or regenerate files under `raw/`, `gpu_t4_v1/` or `gpu_t4_v2/`.
- `tables/v2_traceability.csv` (11 rows) and `gpu_t4_v1/tables/v1_traceability.csv` (6 rows) contain entries with ids `gpu_v*_tab_*.tex` and kind `table`. They refer to historical generated LaTeX tables whose files (`reports/common/*.tex`) are no longer part of this repository. Their ids and `value` paths are kept unchanged as legacy identifiers, and only their `description` field was annotated. The tables' numbers are in the CSV files named in the `source` column. The `number` rows, which the tests read, are unchanged. Re-running the current analysis scripts omits these rows.

## Which files support the main README claims
| Claim in the root README | Evidence |
|---|---|
| Kernel A fastest in 708/720 evaluation batches (98.3%); B 9, C 3 | [raw/eval.csv](raw/eval.csv); [tables/v2_oracle_selector.csv](tables/v2_oracle_selector.csv) |
| No selector or hybrid strategy beat the default kernel A in any cell | [tables/v2_breakeven.csv](tables/v2_breakeven.csv) |
| Calibrated rule is constant "always A" | [../config/thresholds.cfg](../config/thresholds.cfg); [processed/calibration_report.json](processed/calibration_report.json); `chosen` column of `raw/eval.csv` |
| Selector overhead 0.83 ms / 3.46 ms | `selector_ms` column of `raw/eval.csv`; [tables/v2_oracle_selector.csv](tables/v2_oracle_selector.csv) |
| Median gap to oracle (A 0%, rule 46%, model 56%, hybrid 148%) and hybrid beating the best fixed kernel in 6/720 batches | [tables/v2_oracle_selector.csv](tables/v2_oracle_selector.csv); [figures/fig_v2_oracle_gap.png](figures/fig_v2_oracle_gap.png) |
| Host preparation and log reserve dominate B, C, hybrid; kernel-only vs end-to-end winners differ | [tables/v2_stage_breakdown.csv](tables/v2_stage_breakdown.csv); [figures/fig_v2_stage_breakdown.png](figures/fig_v2_stage_breakdown.png); [figures/fig_v2_kernel_vs_total.png](figures/fig_v2_kernel_vs_total.png) |
| Cost-model accuracy and error; base-degree feature not identifiable | [tables/cost_model_error.csv](tables/cost_model_error.csv); [processed/calibration_report.json](processed/calibration_report.json); [raw/train.csv](raw/train.csv) |
| GPU speedups over CPU | [tables/v2_speedup_vs_cpu.csv](tables/v2_speedup_vs_cpu.csv) |
| OpenMP T=1,2 speedups | [tables/v2_openmp.csv](tables/v2_openmp.csv); [figures/fig_v2_openmp.png](figures/fig_v2_openmp.png) |
| 60%-insert stream shows the same pattern | [tables/v2_insert_vs_mixed.csv](tables/v2_insert_vs_mixed.csv); [mixed/](mixed/) |
| 170/170 GPU checks, racecheck 0 hazards, memcheck 0 errors | [logs/gpu_test.log](logs/gpu_test.log), [logs/racecheck.log](logs/racecheck.log), [logs/memcheck.log](logs/memcheck.log) (also inside [gpu_t4_v2/skewswitch_results_as_returned.zip](gpu_t4_v2/skewswitch_results_as_returned.zip)) |

Items in the root README labelled *hypothesis* (why same-address atomics were cheap, why Kernel C is slow, the cause of the reservation cost) have **no** profiling data behind them. Table and figure provenance is in [docs/results_traceability_v2.md](../docs/results_traceability_v2.md).

## Regenerating the derived files
```sh
python3 scripts/analyze.py --eval results/raw/eval.csv --model config/cost_model.cfg
python3 scripts/analyze_extra.py --eval results/raw/eval.csv --train results/raw/train.csv --calib results/processed/calibration_report.json
python3 scripts/analyze_v2_eval.py
python3 tests/test_v2_analysis.py     # independent stdlib re-computation, compared with the number rows of v2_traceability.csv
```
These write into `results/tables` and `results/figures`, so run them on a copy if you want to keep the stored files byte-identical.
