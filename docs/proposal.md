# Project Proposal — SkewSwitch: Contention-Aware Adaptive CUDA Kernels for Streaming Graph Updates

**Technologies:** CUDA + OpenMP (C++17), Google Colab

> This is the original project proposal, kept for its objectives, research questions (RQ1–RQ6) and hypotheses (H1–H4). Execution status and results are in [experiment_matrix.md](experiment_matrix.md) and [claim_evidence_audit.md](claim_evidence_audit.md); the hypotheses below were stated before any measurement.

## 1. Problem statement
Streaming graphs receive batches of edge insertions and deletions whose source-vertex distribution changes over time. A uniform batch spreads updates over many vertices; a hotspot batch concentrates thousands of updates on a few. A single GPU update strategy then suffers either atomic contention (thread-per-update on a hot vertex) or needless grouping overhead (cooperative kernels on uniform updates).

## 2. Motivation
Prior GPU dynamic-graph systems that we reviewed use one update mechanism per system, and at least one notes that load imbalance in dynamic graph algorithms may vary across structural updates. Skew-aware adaptation for dynamic graphs has been studied for CPU storage layout, and runtime kernel selection has been studied for SpMV and per-iteration traversal. We did not find the combination of per-batch, contention-aware **update** kernel choice on a GPU. This is based on a limited literature search, so it is not a claim of novelty. The survey itself is not part of this repository.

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
