# SkewSwitch methodology (authoritative definitions; code must match this file)

## 1. Graph model
Directed simple graph on vertices 0..n-1, `uint32` ids. Edge identity = ordered pair (src,dst). Self-loops allowed.
Base graph = immutable CSR (rows sorted, duplicate-free).

## 2. Update semantics
An update is (src, dst, op), op in {Insert, Delete}. Batch order is operation order.
* Updates with src>=n or dst>=n are **invalid** and ignored (never counted in B).
* **Last operation wins** per edge within and across batches: the final state of (u,v) is decided by its last update.
* Insert of a present edge and Delete of an absent edge are no-ops (idempotent).
* Logical graph: E = (E_base U E_ins) - E_del, with E_ins disjoint from base and E_del a subset of base (CPU DeltaGraph invariants).
* Updates to different sources are independent, hence parallelisable by source.
* Compaction (`compact()`) is the only operation that rebuilds a CSR; it is explicit, never implicit per batch.

## 3. Representations
**CPU DeltaGraph:** per-source sorted vectors `ins[u]`, `del[u]` over the CSR base. Reference for all tests.
**GPU delta log:** per-source append-only segments of `DeltaRec{dst, seq<<1|op}`; one record appended per valid update;
`seq` = global strictly increasing index. Logical state = per edge, record with max seq decides; none => base membership.
Equivalent to Sec.2: verified on the host by emulating the kernels' write patterns (`tests/test_delta_log.cpp`); the GPU equivalence test (`skewswitch test`) was not run when this section was first written. *Update:* the 170-check GPU suite later passed on a Tesla T4 (see `docs/experiment_matrix.md`, `docs/evidence_audit.md`).
Segment capacity is planned on the host from per-source counts of valid updates (`LogLayout`); overflow triggers a measured relocation (geometric growth); `reserved` counts are upper bounds (Kernel C may append fewer records).
The delta pool lives on the device; the base CSR is consulted only at materialisation/compaction (`logical_edges()`).
GPU BFS runs on the compacted logical CSR (delta-aware device BFS is future work) -- this validates update correctness, not delta-aware queries.

## 4. Strategies
| ID | Preprocessing (host, OpenMP) | Device mapping | Slot allocation / atomics |
|----|------------------------------|----------------|---------------------------|
| A thread | per-source histogram (capacity planning only) | thread i <-> update i | `atomicAdd(tail[src])` per update (the contention point) |
| B warp | stable group-by-source (counting sort) | warp <-> source group; lanes write consecutive records, loops for groups >32 | none: the warp owns the source; tail read once, written once |
| C block | stable group-by-source + chunk prefix | block <-> 1024-update chunk of one source; 256 threads x 4 updates | shared-memory table keeps the LAST update per dst in the chunk; one `atomicAdd(tail[src])` per chunk; scan orders kept records |
| Hybrid | counts -> classify per source -> `partition_batch` (cold/warm/hot) -> group warm and hot | A on cold, B on warm, C on hot, on 3 CUDA streams | as above; sources are disjoint across kernels |
Kernel C aggregation is safe because all updates in a chunk share `src`, `seq` increases within a source, and under last-operation-wins only the highest-seq record of an edge can affect the logical state. Different chunks of one source may interleave arbitrarily (resolved by seq). Groups larger than one chunk become several work items (multi-stage).
Hybrid invariant: **each source belongs to exactly one class per batch**; per-class seq ranges are disjoint.

## 5. Skew features (host, OpenMP) -- batch statistics, NOT hardware counters
B (valid updates), distinct sources D_s, max_s c_s, avg = B/D_s, top1 = max/B, coverage = D_s/n,
Gini over affected sources = 2*sum(i*c_(i))/(k*B) - (k+1)/k (0 if k<2; note a single hot source gives Gini 0, so top1/max are reported alongside),
duplicate-edge ratio = 1 - |distinct (src,dst)|/B, contention_est = sum_s c_s^2 / B (mean number of same-source updates an update competes with; >=1, an *estimate*),
mean/max base degree of affected sources, insert fraction. Empty batch => all zeros.
Selector fast path uses counts only (no grouping) and fills the subset derivable from counts.

## 6. Timing definitions
`kernel_ms` CUDA events around the kernel; `h2d_ms` events around batch copies; `prep_ms`, `reserve_ms` host wall clock;
`selector_ms` features + decision; `total_ms` = wall clock of whole call (+ selector for rule). CPU baselines report only `total_ms`.
Throughput = B / total_ms. Speedup(X over Y) = median total_ms(Y) / median total_ms(X). Oracle gap = total(strategy)/min over candidate strategies per batch - 1.
GPU-vs-CPU comparisons must use total_ms (end-to-end), never kernel_ms.

## 7. Known limitations
**Status update.** The bullets in the first list are the limitations as originally written, before any GPU run, and are kept for history. The second list gives the current status after the full Tesla T4 evaluation (`docs/experiment_matrix.md`, `docs/claim_evidence_audit.md`). The complete current limitations are in `docs/limitations.md`.

Original (pre-evaluation) limitations:
* Thresholds/model uncalibrated until TRAIN data exist; the held-out EVAL split has not been run.
* GPU code compiled with nvcc 12.0 / sm_75 only; **no GPU execution has occurred**.
* Moving-hotspot, burst, alternating-skew and community-hotspot generators are not implemented.
* Only 1 vCPU available in the authoring container: OpenMP scaling untested; Colab typically offers 2 vCPUs.

Current status of those items:
* Calibration on TRAIN and a single held-out EVAL run **were executed** on one Tesla T4 (insert-only and 60%-insert). The calibrated rule collapsed to "always Kernel A".
* The GPU code **was executed** on the T4 (Colab, nvcc 13.0.88): 170/170 GPU checks, racecheck 0 hazards, memcheck 0 errors. Authoring-container builds used nvcc 12.0 (compile only). **Not executed:** any second GPU type, AMD/HIP, any real graph dataset.
* The moving, burst, alternating and community generators **are implemented** (CPU-tested, `tests/test_workloads.cpp`) and are part of the 18-case train and eval grids.
* OpenMP scaling was measured on the 2-vCPU Colab host at T=1 and T=2 only; larger thread counts are untested.

## 8. Selection policies and calibration
* **fixed_thr (B7):** `Thresholds::defaults()` — uncalibrated placeholders (A/B only).
* **rule (B6):** batch-level contention_est thresholds (`batch_moderate_contention`, `batch_hotspot_contention`) fitted on TRAIN rows by grid search minimising mean regret vs. the per-batch best fixed kernel.
* **model:** one log-linear model per kernel, T_hat_k = exp(w_k . phi), phi = [1, ln B, ln contention_est, ln max_per_source, Gini, ln distinct_sources, ln(1+mean base degree)] (covers the proposal's f_k(B,D,S,C)); ridge strength by leave-one-case-out CV on TRAIN; weights exported to `config/cost_model.cfg`. Note: [7] reports that a classifier worked better than regression for SpMV; we use time regression because the proposal specifies T_hat_k, and report both selection accuracy and regret.
* **hybrid per-source thresholds** (`warp_min_updates`, `block_min_updates`): chosen from the 3x3 train sweep by mean total time relative to the per-batch best fixed kernel.
* Eval protocol and anti-leakage rules: `docs/experiment_protocol.md`.

## 9. Offline oracle (B9)
Per batch, min over the measured total_ms of {thread, warp, block}, each from its own run on identical batches; selector cost 0; not deployable; excludes hybrid.
