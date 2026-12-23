// GPU delta-buffer graph (host-facing API; no CUDA types leak into this header).
//
// Device state = per-source append-only LOG of DeltaRec{dst, (seq<<1)|op}. Kernels A and B append
// one record per valid update; Kernel C may append fewer (it drops same-edge duplicates inside a chunk,
// keeping the last, which cannot change the logical state). Host 'reserved' counts are upper bounds. Logical membership of (u,v):
//   the record for (u,v) with the largest seq decides (Insert => present, Delete => absent);
//   no record => membership in the immutable CSR base.
// This is the same "last operation wins" rule as DeltaGraph, so kernels need no per-edge
// ordering and Kernel A needs no conflict-resolution preprocessing. Seq numbers are global and
// strictly increasing per source across batches. Log segments have host-planned capacity;
// overflow triggers a measured re-layout (relocation). Compaction folds logs into a new CSR.
#pragma once
#include <cstddef>
#include <string>
#include "graph.hpp"
#include "hybrid.hpp"
#include "log_layout.hpp"
#include "selector.hpp"
namespace sw {

struct GpuTiming {
  double prep_ms = 0;     // host OpenMP preprocessing (histogram or group-by-source)
  double reserve_ms = 0;  // capacity planning + relocation (if any), incl. device sync
  double h2d_ms = 0;      // host-to-device copies of the batch (CUDA events)
  double kernel_ms = 0;   // update kernel only (CUDA events)
  double total_ms = 0;    // host wall clock: prep + reserve + h2d + kernel + sync
  bool relocated = false;
  uint64_t n_cold = 0, n_warm = 0, n_hot = 0;  // updates per class (hybrid; single-kernel runs fill one field)
};
struct GpuInfo {
  bool available = false; std::string name, error;
  int cc_major = 0, cc_minor = 0, sm_count = 0, runtime_ver = 0, driver_ver = 0;
  size_t mem_bytes = 0;
};
GpuInfo query_gpu();

class GpuDeltaGraph {
 public:
  explicit GpuDeltaGraph(const CSR& base);
  ~GpuDeltaGraph();
  GpuDeltaGraph(const GpuDeltaGraph&) = delete;
  GpuDeltaGraph& operator=(const GpuDeltaGraph&) = delete;
  GpuTiming apply_thread(const Batch& b, int threads, const std::vector<uint32_t>* precomputed_counts = nullptr);  // Kernel A
  GpuTiming apply_warp(const Batch& b, int threads);    // Kernel B
  GpuTiming apply_block(const Batch& b, int threads);   // Kernel C on the whole batch (baseline B5)
  // Hybrid decomposition: sources classified by count (Thresholds), batch split into cold/warm/hot and
  // executed by Kernels A/B/C concurrently on three streams (disjoint sources => no cross-kernel races).
  GpuTiming apply_hybrid(const Batch& b, int threads, const Thresholds& th);
  GpuTiming apply(Strategy s, const Batch& b, int threads, const std::vector<uint32_t>* precomputed_counts = nullptr);  // dispatch (block kernel: later milestone)
  std::vector<Edge> logical_edges() const;  // D2H + resolve; exact edge set (for validation)
  CSR compact() const;                      // logical CSR (explicit compaction point)
  uint64_t num_records() const;             // actual records (reads device tails)
  // Fold the logs into a fresh CSR base, release the pool, reset seq. Required when seq space or
  // per-source capacity is exhausted; also usable to bound memory. Not called implicitly.
  void compact_in_place();
 private:
  struct Impl; Impl* p_;
};

// Level-synchronous BFS on a CSR (thread-per-vertex frontier scan, atomicCAS claim). -1 = unreachable.
std::vector<int32_t> gpu_bfs(const CSR& g, vid_t source, double* kernel_ms = nullptr);
}  // namespace sw
