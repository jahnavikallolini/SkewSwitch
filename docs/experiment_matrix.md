# Experiment matrix (final status)
E1 = Colab, Tesla T4, 2 vCPU, nvcc 13.0.88, driver 580.82.07 (user-run, current repository, archive sha256 9307e8e01bf3…). E2 = authoring container, CPU only. Evidence: `results/gpu_t4_v2/`, `results/raw`, `results/logs`.

| ID | Experiment | Status | Command (notebook cell) | Output files | Result / limitation |
|----|-----------|--------|-------------------------|--------------|---------------------|
| R10 | Host/workflow suites (7), GPU suite, racecheck, memcheck | **EXECUTED** (E1) | `make test_all`; `skewswitch test`; `compute-sanitizer … test --quick 1` | `logs/cpu_tests.log`, `gpu_test.log`, `racecheck.log`, `memcheck.log` | 316 checks; **170/170 GPU**; 0 hazards; 0 errors. Sanitizers cover shared memory / memory errors only |
| – | TRAIN grid insert-only (+hybrid sweep) | **EXECUTED** | `bench --grid train --sweep 1 --cpu 0 --reps 3 --nbatches 4` | `raw/train.csv` (+meta) | calibration data only |
| R5/R11 | Calibration (train only) | **EXECUTED** | `scripts/calibrate.py --train results/raw/train.csv` | `config/thresholds.cfg`, `cost_model.cfg`, `processed/calibration_report.json` | rule → always A; hybrid w64_b8192; CV error 13–19% |
| R1–R4, R7 | Held-out EVAL grid insert-only | **EXECUTED** | `bench --grid eval --sweep 1 --thresholds … --model … --reps 5 --nbatches 4` | `raw/eval.csv` | 720 batches; A fastest 98.3% |
| R2, R3, R6, R7, R11 | Analysis | **EXECUTED** | `analyze.py`, `analyze_extra.py`, `analyze_v2_eval.py` | `results/tables/*.csv`, `results/figures/*.png` | reproduced exactly outside Colab |
| R8 | 60%-insert: train → calibrate → eval | **EXECUTED** | cell 10 | `raw/train_mixed.csv`, `eval_mixed.csv`, `config/mixed/`, `results/mixed/` | same pattern |
| R9 | OpenMP T=1,2 | **EXECUTED** (2 vCPUs) | cell 11 | `raw/omp_t1.csv`, `omp_t2.csv`, `tables/v2_openmp.csv` | efficiency 0.52–0.68 |
| R7 | Second GPU type | **NOT RUN** | step 10 | – | RQ6 cross-GPU open |
| R7 | Real graph dataset | **NOT RUN / NOT IMPLEMENTED** | – | – | no loader |
| – | Early-snapshot T4 run (A, B, default selector) | **EXECUTED** (replication) | – | `results/gpu_t4_v1/` | consistent with v2 |
| – | CPU-only host-stage benchmark | **EXECUTED** (E2) | `skewswitch cpubench` | `results/raw/cpu_bench_*.csv` | different host |
