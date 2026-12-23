# Architecture
![architecture](figures/architecture.png)
![flowchart](figures/flowchart.png)
(`python3 scripts/make_diagrams.py` regenerates both; they describe the implemented design.)

## Module map
| Module | Files | Role |
|---|---|---|
| Graph + semantics | include/graph.hpp, src/graph.cpp | CSR, `DeltaGraph` reference (per-source sorted ins/del) |
| CPU baselines | src/cpu_sequential.cpp, src/cpu_openmp.cpp | B1, B2; `group_by_source`, `count_by_source` |
| Generators | src/update_generator.cpp | uniform / hotspot / power-law / mixed, thread-independent seeds |
| Skew detector | src/skew_detector.cpp | full and counts-only features |
| Selectors | src/selector.cpp | thresholds, per-source classes, `CostModel`, cfg loaders |
| Log planning | src/log_layout.cpp | capacity planning, relocation plan, logical resolution (host-tested) |
| Hybrid host side | src/hybrid_executor.cpp | `partition_batch`, `chunk_prefix` |
| GPU kernels | src/cuda_thread.cu, cuda_warp.cu, cuda_block.cu | Kernels A, B, C |
| GPU host | src/gpu_graph.cu | allocation, relocation, dispatch, hybrid streams, compaction, BFS |
| Driver | src/main.cpp | `info`, `test`, `bench` |
| Analysis | scripts/calibrate.py, analyze.py, omp_scaling.py | train-only calibration, eval-only reporting |

## Mermaid source (flowchart)
```mermaid
flowchart TD
  A[Batch] --> B[Drop invalid; per-source counts - OpenMP]
  B --> C[Features: B, distinct, max, Gini, contention_est, base degree]
  C --> D{Mode}
  D -->|single| E[Selector: rule or cost model -> A | B | C]
  D -->|hybrid| F[partition_batch: cold / warm / hot per source]
  E --> G[Reserve capacity / relocate]
  F --> G
  G --> H[H2D upload]
  H --> I[Kernel(s): single stream, or A,B,C on 3 streams]
  I --> J[Sync; next_seq += B]
  J --> K[(Delta log) ]
  K -->|compact_in_place| L[(New CSR base)]
```
