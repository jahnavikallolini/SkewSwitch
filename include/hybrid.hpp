// Host-side pieces of hybrid batch decomposition (testable without a GPU).
// INVARIANT (required for seq correctness): every source vertex belongs to exactly ONE class
// per batch, so all updates of an edge are processed by one kernel; per-source seq stays monotone.
#pragma once
#include "selector.hpp"
#include "updaters.hpp"
namespace sw {

struct PartitionedBatch { Batch cold, warm, hot; };   // each stable in original relative order
// Classify each VALID update by its source's count (classify_source) and split the batch (OpenMP, stable).
PartitionedBatch partition_batch(const Batch& b, vid_t n, const std::vector<uint32_t>& cnt, const Thresholds& t, int threads);
constexpr uint32_t kBlockChunk = 1024;                 // updates per block work item (Kernel C)
// prefix[g] = number of chunks of groups < g; size G+1. Work item w belongs to group upper_bound(prefix,w)-1.
std::vector<uint64_t> chunk_prefix(const GroupedBatch& gb, uint32_t chunk = kBlockChunk);
}  // namespace sw
