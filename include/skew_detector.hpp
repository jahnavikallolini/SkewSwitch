// Online batch analyser (runs on the HOST with OpenMP; execution location is explicit).
// Source-frequency features come from the incoming batch; degree features from the graph;
// contention_est is an ESTIMATE (not a hardware counter).
#pragma once
#include <cstddef>
#include "graph.hpp"
#include "updaters.hpp"
namespace sw {

struct BatchFeatures {
  uint64_t batch_size = 0;          // B: valid updates (src,dst < n)
  uint64_t distinct_sources = 0;    // |{src}|
  uint64_t max_per_source = 0;      // max_s c_s
  double   avg_per_source = 0;      // B / distinct_sources (0 if empty)
  double   top1_share = 0;          // max_s c_s / B
  double   source_coverage = 0;     // distinct_sources / n
  double   gini = 0;                // Gini of {c_s} over affected sources; 0 if <2 sources
  double   duplicate_edge_ratio = 0;// 1 - |distinct (src,dst)| / B
  double   contention_est = 0;      // sum_s c_s^2 / B : mean #same-source updates an update competes with (>=1)
  double   mean_base_degree = 0;    // mean base out-degree of affected sources (graph feature D)
  uint64_t max_base_degree = 0;     // max base out-degree among affected sources
  double   insert_fraction = 0;     // fraction of Insert ops
};

// Uses an already-grouped batch (grouping is shared with the update path; its cost is
// accounted for by the caller). Edge-case policy: empty batch -> all-zero features.
BatchFeatures compute_features(const GroupedBatch& gb, const DeltaGraph& g, int threads);
// Cheap selector path: features derivable from per-source counts alone (no grouping, no sort of
// edges). Fills batch_size, distinct_sources, max_per_source, avg_per_source, top1_share,
// source_coverage, gini, contention_est. Fields needing edge identity or graph degrees
// (duplicate_edge_ratio, *_base_degree, insert_fraction) are left 0.
// If `base` is given, mean/max base degree of affected sources are also filled (one O(n) pass).
BatchFeatures compute_features_from_counts(const std::vector<uint32_t>& counts, int threads, const CSR* base = nullptr);
}  // namespace sw
