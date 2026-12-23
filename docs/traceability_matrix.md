# Requirements-Traceability Matrix (technical requirements)
Status: **CV** complete and verified · **INV** implemented but not fully verified · **PC** partially complete · **BLK** blocked by environment/external dependency · **NC** not completed.
> **Status note (added after the T4 evaluation).** The commitments table below records the state *before* any GPU run and is kept as history, so statements such as "no GPU results" or "not run" in those tables are superseded. The current status is in the two update sections at the end ("Update after the T4 upload", "Update after the full evaluation") and in `docs/experiment_matrix.md`. Still not done: second GPU type, real graph dataset, HIP/AMD port.

Authoring environment (original snapshot): 1 vCPU, **no GPU**; g++ 13.3 and 12.4; nvcc 12.0 compile-only (sm_75). Executed evidence: `make test_cpu` = 63+37+9+129+30 = **268 checks, 0 failed** (both compilers, `-Wall -Wextra`); `make test_py` = 30 checks; CPU-only benchmark executed (results/raw/cpu_bench_*.csv); mutation checks (3) detect seq/dedupe/partition bugs; all four `.cu` files compile cleanly; `skewswitch info/test/bench` run and refuse gracefully without a GPU; synthetic-fixture run of calibrate/analyze (mechanics only).

## Proposal commitments (P1–P27)
| ID | Commitment | Files | Status | Evidence / gap |
|----|-----------|-------|--------|----------------|
| P1 | CSR base | graph.hpp/.cpp | CV | test_graph_updates |
| P2 | Delta buffers, logical E=(Base∪Ins)−Del, no per-batch rebuild | DeltaGraph; GPU log (gpu_graph.cu, log_layout.cpp) | CPU CV / GPU INV | CPU exact-set equality vs std::set; GPU log algorithm host-emulated (81 checks); GPU never run |
| P3 | Update semantics (identity, dup, delete, last-op-wins, directed) | methodology §2 | CV (CPU) | semantic + adversarial tests |
| P4 | Seq ordering / conflict policy | log_layout, kernels | INV | host emulation incl. random slot/chunk order; mutation-tested |
| P5 | Sequential CPU baseline B1 | cpu_sequential.cpp | CV | equals reference |
| P6 | OpenMP CPU baseline B2 | cpu_openmp.cpp | CV (correctness) / PC (perf) | T=1,2,4 identical results; scaling unmeasured |
| P7 | Kernel A thread-centric | cuda_thread.cu | INV | compiled; not run |
| P8 | Kernel B warp-cooperative | cuda_warp.cu | INV | compiled; not run |
| P9 | Kernel C block-cooperative, shared-memory aggregation, multi-stage for large groups | cuda_block.cu | INV | compiled; algorithm emulated on host; not run |
| P10 | Skew detector (8 features) | skew_detector.cpp | CV (host) | 37 checks; overhead unmeasured |
| P11 | Rule-based selector | selector.cpp, calibrate.py | INV | logic tested; **thresholds not calibrated on real data** (BLK) |
| P12 | Cost-model selector T̂ₖ=fₖ(B,D,S,C) | CostModel, calibrate.py | INV | predictor + cfg loader tested; python fit tested on synthetic only; real fit BLK |
| P13 | Hybrid batch decomposition (cold/moderate/hotspot → A/B/C) | hybrid_executor.cpp, gpu_graph.cu `apply_hybrid` | host part CV / GPU INV | partition invariants tested; 3-stream executor compiled, not run |
| P14 | BFS validation vs independent reference | bfs.cpp, gpu_graph.cu | CPU CV / GPU INV | |
| P15 | Baselines B3–B5 (fixed kernels) | gpu_graph.cu | INV | |
| P16 | B6 single-kernel adaptive; B7 fixed-threshold | main.cpp bench (`rule`, `fixed_thr`, `model`) | INV | wired, compiled, not run |
| P17 | B8 hybrid | bench `hybrid` | INV | |
| P18 | B9 offline oracle | analyze.py | INV | defined in protocol; mechanics tested on synthetic only |
| P19 | Workloads: uniform, hotspot, power-law, mixed | update_generator.cpp | CV | determinism + skew-shape tests |
| P20 | Workloads: community, moving hotspot, burst, alternating | update_generator.cpp, test_workloads.cpp | CV (CPU) | 30 checks + emulation of all kernels' write patterns; found/fixed a moving-hotspot wrap-around bug |
| P21 | Insert-only and ins/del | generator `insert_fraction` | CPU CV / GPU INV | |
| P22 | Metrics (throughput, latency p95/p99, selector overhead, accuracy, oracle gap, prediction error, transfer overhead, speedup/efficiency) | bench CSV, analyze.py, omp_scaling.py | PC | implemented; real data pending; **no hardware counters collected** |
| P23 | Train/eval separation, anti-leakage | main.cpp guard, calibrate.py/analyze.py guards, protocol | INV | guards tested on synthetic fixture (3 refusals demonstrated); real runs pending |
| P24 | RQ1–RQ6 answered with evidence | experiment_protocol.md, experiment_matrix.md | BLK | RQ2 has partial CPU-side evidence (selector host cost); all others pending GPU data (RQ6 also needs a second GPU/graph dataset) |
| P25 | Concurrency/overflow/compaction audit | docs/audit.md | PC | host-level verified; GPU-level pending |
| P26 | Colab setup/diagnostics | notebook, `skewswitch info` | PC | no-GPU path executed; GPU path pending |
| P27 | PageRank (optional) | – | NC | optional |

## Update after the T4 upload
| ID | New status | Evidence |
|---|---|---|
| P7 Kernel A | **CV on GPU for the early snapshot** (source identical to repo) | 44-check suite, benchmark, memcheck/racecheck (`docs/evidence_audit.md`) |
| P8 Kernel B | **CV on GPU for the early snapshot** (source identical) | same |
| P9 Kernel C | INV (compiled only) | – |
| P10 Skew detector | CV host; **executed on GPU host path** (selector time recorded) | `v1_oracle_selector.csv` |
| P11 Rule selector | default-threshold selector executed; **calibrated rule: not run** | `v1_oracle_selector.csv` |
| P12 Cost model, P13 Hybrid, P18 Oracle (3 kernels) | not run | – |
| P14 BFS | GPU BFS on compacted state **CV for early snapshot** (44-check suite) | evidence.json |
| P19 Workloads (uniform, power-law, hotspot, mixed) | **executed on GPU** | `bench_core.csv` |
| P21 Insert/delete | correctness on GPU (60%-insert); performance insert-only | evidence.json |
| P22 Metrics | throughput, stage times, selector overhead, oracle gap (A/B), speedup+CI: **computed from real data** | `docs/results_traceability_v1.md` |
| P24 RQ1–RQ6 | RQ1, RQ2, RQ5 partial; RQ3, RQ4, RQ6 not established | early-snapshot analysis (`docs/evidence_audit.md`) |

## Update after the full evaluation
All of P7–P22 and RQ1–RQ5 are now executed on a Tesla T4 (see `docs/experiment_matrix.md`). Still open: RQ6 cross-GPU and real-dataset parts (P24), second GPU type, real-graph loader. The demo notebook was executed by the user on Colab for the single-GPU scope.
