# Concurrency & correctness audit (Milestone 4)

Scope: the code as of this commit. "Verified on host" = covered by tests that run **without a GPU** (emulating the kernels' write patterns, not the kernels). "Needs GPU" = only `skewswitch test` / `compute-sanitizer` on Colab can confirm.

| # | Topic | Finding | Action | Status |
|---|-------|---------|--------|--------|
| F1 | **Compaction** | Earlier code raised "compaction required" with no way to compact the device log. | Added `GpuDeltaGraph::compact_in_place()` (materialise → new CSR → release pool → reset layout and seq). Host emulation in `test_delta_log` (compaction then more batches == reference). | Fixed; host-verified; device path needs GPU |
| F2 | **Record counts vs. dedupe** | Host bookkeeping assumed exactly one record per update. Kernel C drops same-edge duplicates inside a chunk. | `LogLayout.reserved` is now an *upper bound*; `num_records()` reads device tails; logical resolution never trusts host counts. | Fixed |
| F3 | **Failed launch mid-batch** | Counts were committed after the kernel; a failure would desynchronise host and device. | `reserve()` commits **before** launching; planning is done on a copy so a throw (limit / `cudaMalloc`) leaves state unchanged. | Fixed; host-verified (throw leaves state unchanged) |
| F4 | **Seq ordering across kernels** | Kernel A uses seq = base + original index; B and C use base + index in the grouped array. Mixed use is safe **only if a source is processed by one kernel per batch**. | Invariant enforced in `partition_batch` (class per *source*); tested incl. a mutation that breaks it. Per-class seq ranges are disjoint; `next_seq += b.size()`. | Verified on host |
| F5 | **Concurrent delta-log writes** | A: `atomicAdd(tail[src])` gives each update a unique slot (≤ reserved capacity). B: one warp owns a source, writes `seg[i-lo]`, single store to tail. C: one `atomicAdd` per chunk reserves a slot range; chunks of one source may interleave, resolved by seq. Hybrid streams touch disjoint sources. | Reasoned + emulated on host; **not run on GPU**. Needs `compute-sanitizer --tool racecheck/memcheck`. | Needs GPU |
| F6 | **Same-edge conflicts** | Ins/Del of one edge inside or across batches, arbitrary slot order (A), random chunk order (C). | Resolution = max seq per (src,dst). Tested with adversarial sequences (`ins,del,ins`, 3000 duplicates, base-edge deletes) for all three write patterns. Mutation tests (ignore seq; keep *first* instead of *last* duplicate) fail as they should. | Verified on host |
| F7 | **Buffer overflow** | Capacity is planned from per-source counts of *valid* updates; kernels skip invalid ones with the same predicate. | `logical_edges()` asserts `tail[u] <= reserved[u]` (catches overflow on a real run). `LogLayout` throws on >2^31 records/source or pool over memory limit. | Host-verified; runtime assertion needs GPU |
| F8 | **Seq / sentinel limits** | seq has 31 bits; Kernel C uses `0xFFFFFFFF` as table sentinel. | `check_seq()` throws → call `compact_in_place()`; constructor rejects `n >= 2^32-1`. | Fixed |
| F9 | **Pageable H2D vs non-blocking streams** | `cudaMemcpy` from pageable memory may return before DMA completes; hybrid kernels run on non-blocking streams. | `cudaStreamSynchronize(0)` after uploads in `apply_hybrid`. | Fixed (reasoned); needs GPU |
| F10 | **Portability** | `<cstddef>` missing (found by compiling with g++-12). | Added. | Fixed |
| F11 | **OpenMP grouping** | Per-thread histograms/scatter regions are disjoint; stable by construction; boundary scan is sequential. | Tests: group_by_source output identical for T=1..8, stable, conserves updates. | Verified |
| F12 | **Same-source CPU updates** | `DeltaGraph::apply` is safe only for distinct sources concurrently. | `apply_openmp` assigns each source group to one thread (dynamic schedule). | Verified |

## Residual risks (cannot be closed here)
1. CUDA kernels compiled but never executed (no GPU in the authoring container).
2. Kernel C's shared-memory table (open addressing, `atomicCAS` + `atomicMax`) is reasoned correct (table size 2048 ≥ 2×chunk; winner = highest in-chunk position) but unproven by execution.
3. Kernel A/B/C timings are unknown; thresholds/model are uncalibrated until Colab data exist.
4. The GPU BFS validates update *correctness* on a compacted CSR; it does not exercise delta-aware querying.
5. Host emulation tests share their data-structure assumptions with the implementation (same `LogLayout`/`resolve` code) — they validate the algorithm, not CUDA semantics.

## Evidence (executed in the authoring container)
`make test_cpu` (g++ 13.3 and g++ 12.4, `-Wall -Wextra`, no warnings): 63 + 37 + 9 + 129 + 30 = **268 checks, 0 failures**; `make test_py` (workflow): **30 checks, 0 failures**. Mutation checks: (a) resolution ignoring seq → failures in A/C/hybrid cases; (b) Kernel C keeping the first duplicate → failures in C/hybrid; (c) partition splitting a source across classes → failures in the one-class invariant, thresholds and stability checks. nvcc 12.0 (sm_75): all four `.cu` files compile with no errors/warnings.

## Update (workloads, workflow tests)
* **Bug found by tests:** the moving-hotspot generator stepped hot positions by `n/H`, so shifting by `H` wrapped back to the original set (hot sets of batches j and j+1 coincided). Fixed with a finer stride (disjoint for ~64 batches); `test_workloads` now asserts disjoint heavy-source sets.
* **Test fixes:** two tests I wrote were wrong (uniform contention is ≈1+λ, not <3; fit-quality threshold on a non-log-linear fixture). Replaced by correct checks, including recovery of a *known* log-linear model by `fit_ridge`; a vacuous `... or True` assertion was removed.
* New workload families (moving, burst, alternating, community) are included in the host emulation of all three kernel write patterns and in the hybrid emulation (129 checks) and will be in the GPU suite (170 checks).
* Workflow guards verified by tests: calibration refuses synthetic data without a flag, refuses eval rows, refuses a train file contaminated with eval rows; analysis refuses train rows; C++ loaders accept the Python-written cfgs.
* Still open: everything that needs a GPU (see Residual risks).
