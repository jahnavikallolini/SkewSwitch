// Reproducible graph and update-stream generators (OpenMP, thread-count independent).
#pragma once
#include <cstddef>
#include "graph.hpp"
namespace sw {

enum class Workload { Uniform, Hotspot, PowerLaw, Mixed, Moving, Burst, Alternating, Community };
const char* workload_name(Workload w);

struct WorkloadSpec {
  Workload kind = Workload::Uniform;
  double hot_fraction = 0.9;     // Hotspot/Mixed: P(update targets a hot source)
  uint32_t num_hot = 1;          // Hotspot/Mixed: number of hot sources
  double zipf_s = 1.2;           // PowerLaw: exponent over source ranks
  double mixed_hot_share = 0.5;  // Mixed: trailing fraction of the batch that is hotspot region
  double insert_fraction = 1.0;  // P(op == Insert); rest are Delete
  double delete_existing = 0.5;  // For Delete ops: P(target an existing base edge of src)
  // Non-stationary families (depend on the position of the batch inside a stream):
  uint32_t batch_index = 0;      // caller sets this to j for the j-th batch of a stream
  uint32_t burst_period = 4;     // Burst: batch is a hotspot burst iff batch_index % period == period-1, else uniform
  uint32_t community_size = 0;   // Community: contiguous vertex range size (0 => max(1, n/100))
  double community_dst = 0.8;    // Community: P(dst inside the community | src inside)
  // Moving: hot set shifts every batch (hot[i] = base + (i + batch_index*num_hot) * stride, disjoint sets).
  // Alternating: even batch_index uniform, odd batch_index hotspot(hot_fraction, num_hot).
};

// Uniform random directed edges (before dedup in build_csr). Deterministic in (n,m,seed).
std::vector<Edge> generate_random_edges(vid_t n, uint64_t m, uint64_t seed, int threads);
// Deterministic in (n,B,spec,seed) regardless of thread count (fixed 4096-update chunks).
Batch generate_batch(vid_t n, size_t B, const WorkloadSpec& s, uint64_t seed,
                     const CSR* base, int threads);
}  // namespace sw
