# Hand-maintained traceability of constants quoted in the paper (not produced by the analysis script)
| Constant in paper | Source |
|---|---|
| 44 GPU checks passed, 0 failed; CPU suites 63+37+9; racecheck/memcheck summaries; T4 / driver / nvcc / g++ / CPU / 2 vCPU | notebook outputs → `results/gpu_t4_v1/logs/evidence.json` (parsed by `scripts/extract_notebook_logs.py`; macros in `gpu_v1_numbers.tex`) |
| GPU suite = 4 edge-case checks + 8 configs × 5 checks; graph n=4000; batches 1, 33, 25000, 120000; insert fractions 1.0 and 0.6; workloads uniform/hotspot(3 hot, 0.9)/power-law/mixed | uploaded `src/main.cpp`, `run_test` (`results/gpu_t4_v1/source_as_run/SkewSwitch_v1_as_run.zip`) |
| 170-check suite of the current repository = 16 configs × 10 checks + 8 + 2 | current `src/main.cpp`, `run_test` (not executed on a GPU) |
| Benchmark: n=100000, 800000 edges drawn → 799963 distinct, seed 12345, hot=4, share 0.9, Zipf 1.2, mixed = first half uniform; batch seeds 12345+1000(trial+2)+j; warm-up trial discarded; fresh graph per trial | uploaded `src/main.cpp` (`run_bench`, `Opts` defaults) and generator; `m=799963` and n in the CSV; command line in `evidence.json` |
| "Strategy `rule` = default thresholds: C ≥ 4 → Kernel B, block kernel disabled" | uploaded `include/selector.hpp` (`Thresholds`: `batch_moderate_contention = 4.0`, `enable_block_kernel = false`) and `run_bench` (`Thresholds::defaults()`) |
| "A and B kernel sources are byte-identical to the current repository; gpu_graph.cu, selector, generator, driver differ; Kernel C/hybrid/LogLayout are new" | `results/gpu_t4_v1/logs/source_diff.txt` (cmp) |
| "A and B use no shared memory" | `grep -c __shared__` = 0 in `cuda_thread.cu`, `cuda_warp.cu` (snapshot and current); 2 in `cuda_block.cu` |
| Kernel mappings (256 threads/block A; 128 threads, 4 warps/block B; 1024-update chunks, 256 threads, 2048-entry table C) | `src/cuda_thread.cu`, `cuda_warp.cu`, `cuda_block.cu` |
| 720 GPU batches | 3 GPU strategies × 240 batches (`bench_core.csv`; also asserted in `tests/test_v1_analysis.py`) |
| E2 hardware (Xeon @ 2.10 GHz, 1 vCPU, ≈4 GB) and 268 + 30 host checks | `results/raw/hardware.txt`, `results/logs/cpu_tests_gxx13.log`, `cpu_tests_gxx12.log` |
| Training/evaluation grids | `src/main.cpp` `grid_cases` (current repository; not executed) |

## Constants added for the full evaluation (hand-maintained)
| Constant in paper | Source |
|---|---|
| Training grid (graph seed 1; sizes 1e4,1e5,1e6; batch seeds from 1000; 3 trials × 4 batches) and evaluation grid (graph seed 2; sizes 3e4,3e5; seeds from 7,777,000; 5 trials × 4 batches); 18 cases each; insert-only and 60%-insert | `src/main.cpp` `grid_cases`, `run_bench`; CSV columns `graph_seed`, `batch_size`; notebook commands (`docs/colab_instructions.md`) |
| Calibrated rule thresholds (∞, none) and hybrid thresholds w64_b8192; cost-model weights | `config/thresholds.cfg`, `config/cost_model.cfg`, `results/processed/calibration_report.json` |
| Build archive 2,643,309 bytes, sha256 9307e8e01bf3… | uploaded-file size in the notebook output; `sha256sum` of `/mnt/user-data/outputs/SkewSwitch_final.zip`; `diff` shows src/include identical |
| "Kernel C creates one block work item per source group" | `src/hybrid_executor.cpp` `chunk_prefix` (≥1 chunk per group) and `src/cuda_block.cu` |
| 316 host/workflow checks on Colab = 63+37+9+129+30+30+18 | `results/logs/cpu_tests.log` |
