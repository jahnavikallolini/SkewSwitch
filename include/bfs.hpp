#pragma once
#include "graph.hpp"
namespace sw {
// Level (hop distance) per vertex, -1 if unreachable. CPU, logical graph (base + deltas).
std::vector<int32_t> bfs_logical(const DeltaGraph& g, vid_t source);
std::vector<int32_t> bfs_csr(const CSR& g, vid_t source);
}  // namespace sw
