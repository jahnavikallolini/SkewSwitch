# Evidence audit (uploaded artefacts → paper)
## 1. What was received and verified
| Artefact | Verified facts | Stored at |
|---|---|---|
| `bench_core.csv` | 1200 rows = 4 workloads × 3 batch sizes × 5 strategies × (5 trials × 4 batches); no missing values or duplicates; one GPU (Tesla T4), 2 threads, insert-only, n=100000, m=799963; stages sum to total within 3 ms (rest = "other"); `total ≥ kernel` everywhere | `results/gpu_t4_v1/raw/` |
| `skewswitch_colab.ipynb` (with outputs) | T4 (cc 7.5, 14912 MiB, 40 SMs), driver 580.82.07, nvcc 13.0.88, g++ 13.3.0, Xeon @ 2.00 GHz × 2 vCPU; CPU suites 63+37+9 passed; **GPU suite 44 passed, 0 failed**; racecheck 0 hazards (0 errors, 0 warnings); memcheck 0 errors; bench command line and graph size consistent with the CSV | `results/gpu_t4_v1/notebook/`, parsed to `logs/evidence.json` |
| `SkewSwitch.zip` (source as run) | **Early core-scope snapshot**: no `cuda_block.cu`, `hybrid_executor.cpp`, `log_layout.cpp`, cost model; `cuda_thread.cu` and `cuda_warp.cu` are byte-identical to the current repository; `gpu_graph.cu`, selector, generator and driver are earlier versions. The notebook's compile line lists exactly these sources. In this binary the strategy called `rule` uses `Thresholds::defaults()` (uncalibrated: contention ≥ 4 → warp), i.e. it is the *fixed-threshold selector (B7)*, not a calibrated rule | `results/gpu_t4_v1/source_as_run/` |
All hashes: `results/gpu_t4_v1/SHA256SUMS.txt`. Derived numbers were recomputed independently with the stdlib only (`tests/test_v1_analysis.py`, 18 checks).

## 2. Coverage of R1–R11
| ID | Status | What the evidence supports | Not covered |
|---|---|---|---|
| R1 kernel throughput | **partial** | A and B on 12 cells (custom grid): throughput, end-to-end and kernel-only times | Kernel C; held-out evaluation grid (none existed) |
| R2 kernel vs end-to-end | **partial** | stage breakdown for A, B, selector (prep, selector, reserve, H2D, kernel, other) | hybrid; classification stage of hybrid |
| R3 selector overhead/accuracy | **partial** | default-threshold selector: overhead, accuracy and gap vs a post-hoc {A,B} oracle | calibrated rule, cost model, 3-kernel oracle |
| R4 hybrid vs single | **not run** | – | hybrid, Kernel C, cost-model selection absent from the binary |
| R5 cost model | **not run** | – | no training grid, no fit |
| R6 break-even | **partial** | B's host-prep budget to tie A; selector overhead vs A's headroom; no batch-size break-even observed in 1e4–1e6 | skew/size grid beyond 4 workloads × 3 sizes; hybrid |
| R7 oracle gap / generalisation | **partial** | oracle gap of always-A, always-B and default selector on the T4 | held-out workloads, second GPU, real dataset |
| R8 insert/delete | **partial** | insert-only performance; 60%-insert **correctness** (44-check suite) | mixed-stream performance |
| R9 CPU/OpenMP | **partial** | seq vs OpenMP at T=2: speedup, efficiency (CIs) | T=1 of the same code, larger T; grouping vs parallelism effects |
| R10 GPU correctness/sanitizers | **partial** | 44 GPU checks, racecheck, memcheck on T4 for the early snapshot | the current 170-check suite; Kernel C/hybrid/compaction; global-memory race detection |
| R11 thresholds | **not run** | – | calibration grid not run |

## 3. Remaining gaps (precise)
1. Run the **current repository** on a GPU (notebook in this repo): 170-check suite, sanitizers, train grid (+hybrid sweep), calibration, eval grid, mixed stream, OpenMP T=1/2.
2. Second GPU type and a real graph dataset (RQ6).
3. Kernel C, hybrid, cost-model results (RQ3, RQ4) and a 3-kernel oracle.
4. Causal explanations that were left as hypotheses: why same-address atomics were cheap on the T4; why relocation grows with log size (by inspection only); grouping-vs-parallelism split in the OpenMP result.
5. Author names, affiliations, target conference, confirmation that `llncs` matches the course's Springer template.

---
# UPDATE 2 — full evaluation of the current repository (returned `skewswitch_results.zip`)
## Received and verified
| Item | Verification |
|---|---|
| `skewswitch_results.zip` | stored with hash in `results/gpu_t4_v2/` (`SHA256SUMS.txt`); contents installed under `results/raw`, `results/logs`, `results/processed`, `config/` |
| Raw CSVs | `train` 8424 rows, `eval` 12960, `train_mixed`, `eval_mixed`, `omp_t1`, `omp_t2`: complete cells, every strategy in every batch, no nulls/duplicates; train and eval share no base-graph seed, batch size or workload parameter (except uniform); evaluation meta stamped `trained_on=train` for thresholds and model (`results/tables/v2_validation.csv`) |
| Colab logs | `gpu_test.log`: **170/170**; `racecheck.log` 0 hazards; `memcheck.log` 0 errors (both runs still passed 170 checks); `cpu_tests.log` 7 suites; `done` line counts 54/36/54/36/16/16 as expected |
| Source provenance | `src/` and `include/` are byte-identical to the archive the binary was built from (`SkewSwitch_final.zip`, 2,643,309 bytes, sha256 9307e8e01bf3…) |
| Colab-produced tables | 22 tables recomputed here from the raw CSVs: **0 differences** |
| Stale logs in the folder | `no_gpu_commands.log`, `gpu_probe.log`, `nvcc_build.log` etc. come from the authoring container, not from the T4 (not cited as T4 evidence) |
All derived numbers: `scripts/analyze_v2_eval.py`, independently re-computed by `tests/test_v2_analysis.py` (32 checks).

## Coverage of R1–R11 (all executed on one T4, one 2-vCPU host)
R1–R8, R10, R11: **executed** (insert-only and 60%-insert; train → calibrate → held-out eval). R9: **executed** at T=1,2 (2 vCPUs only). RQ6 is only **partly** answered: held-out workloads/seeds/sizes/graph yes; second GPU type and real dataset **not run**.

## Remaining gaps
1. Second GPU type (cross-GPU transfer): run `docs/colab_instructions.md` step 10 on a different GPU.
2. Real graph dataset: needs a loader (not in the repository).
3. Repetition across Colab sessions; hosts with >2 vCPUs; batch sizes beyond 1e4–1e6.
4. Profiling to explain mechanisms stated only as hypotheses (same-address atomic cost, stream overlap, Kernel C whole-batch slowness).
5. Implementation remedies suggested by the cost structure (GPU-side grouping/features, amortised log capacity) — not implemented.
6. Authors/affiliations/target conference; confirm `llncs` equals the course's Springer template.
