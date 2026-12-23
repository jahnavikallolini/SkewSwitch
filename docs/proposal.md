# Project Proposal — SkewSwitch: Contention-Aware Adaptive CUDA Kernels for Streaming Graph Updates

**Course:** Parallel Computing laboratory mini project (40 marks) **Technologies:** CUDA + OpenMP (C++17), Google Colab
**Team members / mentor:** *[to be supplied by the team — not invented here]*

## 1. Problem statement
Streaming graphs receive batches of edge insertions and deletions whose source-vertex distribution changes over time. A uniform batch spreads updates over many vertices; a hotspot batch concentrates thousands of updates on a few. A single GPU update strategy then suffers either atomic contention (thread-per-update on a hot vertex) or needless grouping overhead (cooperative kernels on uniform updates).

## 2. Motivation
Prior GPU dynamic-graph systems we reviewed use one update mechanism per system, and one of them notes that load imbalance in dynamic graph algorithms may vary across structural updates [4]. Skew-aware adaptation for dynamic graphs has been studied for CPU storage layout [1], and runtime kernel selection has been studied for SpMV [7] and per-iteration traversal [B2], but we did not find the combination of per-batch, contention-aware **update** kernel choice on a GPU (see `docs/literature_survey.md` for the qualified statement and search limits).

## 3. Objectives
1. Implement a CSR + per-source delta-log dynamic graph with defined update semantics on CPU and GPU.
2. Implement three update kernels (thread-, warp-, block-cooperative) and a hybrid executor that splits a batch by source contention class.
3. Implement an online skew detector, a calibrated rule-based selector and a cost-model selector.
4. Evaluate against sequential/OpenMP CPU baselines, the fixed kernels, and an offline oracle on held-out workloads.
5. Validate correctness against an independent reference (edge-set equality and BFS).

## 4. Parallel programming models
OpenMP: dataset/update generation, per-source histograms and stable grouping, batch statistics, CPU baselines, partitioning. CUDA: the three kernels, hybrid multi-stream execution, relocation, BFS.

## 5. Methodology
See `docs/methodology.md`, `docs/architecture.md` (diagram, flowchart) and `docs/experiment_protocol.md`.

## 6. Research questions
RQ1 effect of skew on kernels; RQ2 cheap runtime skew estimation; RQ3 hybrid vs. single-kernel; RQ4 predictive batch features; RQ5 overhead break-even; RQ6 generalisation across graphs/workloads/GPU types.

## 7. Expected outcomes (hypotheses, not results)
H1: the best fixed kernel changes with skew. H2: counts-only features are cheap relative to batch time for large batches. H3: hybrid decomposition helps on mixed batches but may not help (or may hurt) on pure ones. H4: contention_est and max updates per source are the most informative features. Negative outcomes will be reported.

## 8. Tentative plan (from the course timeline)
4th week Aug: title, proposal, survey, methodology. 2nd week Sep: initial implementation and architecture. 4th week Sep: major implementation + preliminary results. 2nd week Oct: final implementation, analysis, report draft. 4th week Oct: final report, presentation, demo. Conference paper proof as notified.

## 9. Initial references
[1]–[10] in `docs/literature_survey.md`.
