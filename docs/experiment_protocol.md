# Experiment protocol — everything below is PLANNED unless marked "executed"

## 0. Status
| Item | Status |
|---|---|
| CPU correctness suites (268 checks) + workflow tests (20 checks) | **executed** (authoring container, no GPU) |
| CPU-only host-stage benchmark (`skewswitch cpubench`, insert-only and 60%-insert, 3 batch sizes, 5 trials × 4 batches) | **executed** on 1 Xeon vCPU: `results/raw/cpu_bench_ins.csv`, `cpu_bench_mixed.csv`; summary `results/tables/cpu_stage_costs.csv` |
| Synthetic-fixture test of calibrate/analyze scripts | **executed** (mechanics only; synthetic numbers are never results) |
| Every GPU experiment below (E1–E12) | **PLANNED — not run** |

## 1. Train / evaluation separation (anti-leakage design)
| | TRAIN (`--grid train`) | EVAL (`--grid eval`) |
|---|---|---|
| Base graph | random digraph, seed 1 | random digraph, seed 2 (same size) |
| Batch-seed range | 1000+ | 7777000+ |
| Batch sizes | 10k, 100k, 1M | 30k, 300k |
| Hotspot: #hot sources × share | {1,16,256} × {0.3,0.6,0.9} | {4,64,1024} × {0.45,0.75,0.99} |
| Power-law exponent | 0.8, 1.2 | 1.0, 1.5 |
| Mixed | (16,0.9), (1,0.6) | (4,0.9), (64,0.75) |
| Moving / burst / alternating / community `(h or size, p)` | (8,.8) / (16,.9) / (16,.9) / (1000,.8) | (32,.7) / (4,.99) / (64,.75) / (3000,.7) |
Rules (fixed in advance):
1. `scripts/calibrate.py` reads **train rows only** (aborts if any eval row is present) and writes `config/thresholds.cfg` and `config/cost_model.cfg` stamped `trained_on = train`.
2. `skewswitch bench --grid eval` **refuses** calibration files not stamped `trained_on = train`.
3. `scripts/analyze.py` reads **eval rows only** for every headline table/figure.
4. Eval is run **once** per calibration. If thresholds are changed after looking at eval, the eval data become calibration data: the new evidence must come from a fresh grid with new seeds (`eval2`), and the earlier eval results are reported as exploratory.
5. Selection criteria are fixed before looking at data: thresholds minimise mean regret vs. the per-batch best fixed kernel on train; ridge strength is chosen by leave-one-workload-case-out CV on train; hybrid per-source thresholds come from a 3×3 sweep on train (`--sweep 1`).
6. Insert-only (`--insf 1.0`) and mixed (`--insf 0.6`) are run as separate invocations; both have train and eval versions.
Caveat: eval shares the *families* of workloads with train (hotspot/power-law/mixed) and runs on the same GPU/runtime. Generalisation across graph datasets and GPU types (RQ6) needs additional runs on SNAP graphs and a second GPU type; until then claims are limited to "held-out parameters, seeds and base graph on one GPU".

## 2. Strategies measured (per batch, fresh graph state per trial)
cpu_seq (B1), cpu_omp (B2), thread (B3), warp (B4), block (B5), rule (B6, calibrated single kernel), fixed_thr (B7, *uncalibrated* defaults), hybrid (B8), **oracle (B9, offline)**, plus model (cost-model single kernel) and hybrid_w*_b* (train-only sweep).
**Oracle definition:** per batch, min over measured total_ms of {thread, warp, block}; each kernel is timed in its own run on identical batches; selector overhead is 0; it is not deployable. It does not include `hybrid` (so hybrid can beat the oracle; reported as such).
**Timing:** `total_ms` = host wall clock incl. OpenMP preprocessing, reservation/relocation, H2D, kernel and sync (+ selector for rule/model/fixed_thr). `kernel_ms` = CUDA events. GPU-vs-CPU comparisons use `total_ms` only. Warm-up trial discarded; per-trial fresh graph; `nbatches` consecutive batches per trial.

## 3. Planned experiments
| ID | Question (RQ) | Command / analysis | Output | Status |
|----|---------------|--------------------|--------|--------|
| E1 | GPU correctness | `skewswitch test` (+ `--quick 1` under compute-sanitizer) | pass/fail log | PLANNED |
| E2 | How does skew affect kernels A/B/C? (RQ1) | eval rows, fixed strategies, by case & batch size | fig1, summary table | PLANNED |
| E3 | Is skew detection cheap? (RQ2) | `selector_ms` vs. `total_ms`; feature cost vs. batch size | selection_accuracy.csv, digest | PLANNED |
| E4 | Hybrid vs. single kernel (RQ3) | `ablation_single_vs_hybrid.csv`, oracle gap | fig2 | PLANNED |
| E5 | Which features predict the winner? (RQ4) | cost-model weights + CV error (calibration_report.json); eval prediction error | cost_model_error.csv | PLANNED |
| E6 | When does preprocessing eat the gain? (RQ5) | per-batch-size breakdown (prep/reserve/h2d/kernel) | fig3 | PLANNED |
| E7 | Does the selector generalise? (RQ6) | eval (held-out params/graph); later: SNAP graph + second GPU type | oracle gap on eval | PLANNED (partial) |
| E8 | Rule vs. cost model | `rule` vs `model` oracle gap/accuracy | oracle_gap.csv | PLANNED |
| E9 | Threshold sensitivity | calibration_report.json (`rule`, `hybrid.all`) | table | PLANNED |
| E10 | OpenMP scaling | `scripts/omp_scaling.py` (T=1,2) | omp_scaling.csv | PLANNED |
| E11 | Insert-only vs. mixed ins/del | repeat E2–E8 with `--insf 0.6` | tables | PLANNED |
| E12 | Moving hotspot / bursts / alternating skew / community hotspots | generators implemented and CPU-tested; included in train/eval grids (18 cases each) | per-batch analysis needed (medians mix skewed/uniform batches) | PLANNED (GPU) |

## 4. Statistics
Repeated trials (`--reps`), report median and p95/p99 **with sample counts**; p99 flagged unreliable below 100 samples (`p99_reliable` column). Variability from shared Colab GPUs is expected; record GPU name per row. No outlier removal; failed/aborted runs are reported, not dropped.

## 5. Reproduction
`notebooks/SkewSwitch_Colab.ipynb` cells 1–13 (see `docs/colab_instructions.md`).
