// CPU update strategies (baselines 1 and 2 of the proposal) and batch grouping.
#pragma once
#include <cstddef>
#include "graph.hpp"
namespace sw {

// Batch grouped by source vertex. Within a group the ORIGINAL batch order is preserved
// (stable), so per-edge "last operation wins" semantics are preserved without atomics.
struct GroupedBatch {
  Batch sorted;                    // updates ordered by src, stable
  std::vector<vid_t> src_ids;      // distinct sources, ascending
  std::vector<uint64_t> offsets;   // size = src_ids.size()+1, into `sorted`
  size_t num_groups() const { return src_ids.size(); }
};
// OpenMP stable counting sort. Updates with src >= n OR dst >= n are dropped (no-ops in apply()).
GroupedBatch group_by_source(const Batch& b, vid_t n, int threads);

// Baseline 1: apply updates one by one in batch order.
void apply_sequential(DeltaGraph& g, const Batch& b);
// Baseline 2: group by source, then process source groups in parallel (dynamic schedule).
void apply_openmp(DeltaGraph& g, const Batch& b, int threads);

}  // namespace sw

namespace sw {
// Valid-update count per source (valid = src,dst < n). OpenMP per-thread histograms, O(n*threads) memory.
std::vector<uint32_t> count_by_source(const Batch& b, vid_t n, int threads);
}  // namespace sw
