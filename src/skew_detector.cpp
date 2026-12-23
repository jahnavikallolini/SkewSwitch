#include <omp.h>
#include <algorithm>
#include "skew_detector.hpp"
namespace sw {

BatchFeatures compute_features(const GroupedBatch& gb, const DeltaGraph& g, int threads) {
  BatchFeatures f;
  const long G = long(gb.num_groups());
  f.batch_size = gb.sorted.size();
  if (G == 0 || f.batch_size == 0) return f;
  f.distinct_sources = G;
  std::vector<uint64_t> counts(G);
  uint64_t mx = 0, distinct_edges = 0, ins = 0, maxdeg = 0;
  double sumsq = 0, sumdeg = 0;
  #pragma omp parallel num_threads(std::max(1, threads))
  {
    std::vector<vid_t> tmp;
    #pragma omp for schedule(dynamic, 64) reduction(max:mx, maxdeg) \
        reduction(+:distinct_edges, ins, sumsq, sumdeg)
    for (long k = 0; k < G; ++k) {
      const uint64_t lo = gb.offsets[k], hi = gb.offsets[k + 1], c = hi - lo;
      counts[k] = c;
      mx = std::max<uint64_t>(mx, c);
      sumsq += double(c) * double(c);
      tmp.clear();
      for (uint64_t i = lo; i < hi; ++i) { tmp.push_back(gb.sorted[i].dst); ins += gb.sorted[i].op == Op::Insert; }
      std::sort(tmp.begin(), tmp.end());
      distinct_edges += std::unique(tmp.begin(), tmp.end()) - tmp.begin();
      const vid_t u = gb.src_ids[k];
      const uint64_t deg = g.base().offsets[u + 1] - g.base().offsets[u];
      maxdeg = std::max(maxdeg, deg); sumdeg += double(deg);
    }
  }
  const double B = double(f.batch_size);
  f.max_per_source = mx;
  f.avg_per_source = B / double(G);
  f.top1_share = double(mx) / B;
  f.source_coverage = double(G) / double(g.n());
  f.duplicate_edge_ratio = 1.0 - double(distinct_edges) / B;
  f.contention_est = sumsq / B;
  f.mean_base_degree = sumdeg / double(G);
  f.max_base_degree = maxdeg;
  f.insert_fraction = double(ins) / B;
  if (G >= 2) {  // Gini = 2*sum(i*c_(i))/(k*sum c) - (k+1)/k over ascending counts
    std::vector<uint64_t> s(counts); std::sort(s.begin(), s.end());
    double w = 0; for (size_t i = 0; i < s.size(); ++i) w += double(i + 1) * double(s[i]);
    const double k = double(G);
    f.gini = 2.0 * w / (k * B) - (k + 1.0) / k;
  }
  return f;
}

BatchFeatures compute_features_from_counts(const std::vector<uint32_t>& counts, int threads, const CSR* base) {
  BatchFeatures f;
  const long n = long(counts.size());
  uint64_t B = 0, D = 0, mx = 0, maxdeg = 0; double sumsq = 0, sumdeg = 0;
  #pragma omp parallel for num_threads(std::max(1, threads)) schedule(static) reduction(+:B, D, sumsq, sumdeg) reduction(max:mx, maxdeg)
  for (long s = 0; s < n; ++s) {
    const uint64_t c = counts[s];
    if (c) {
      B += c; ++D; sumsq += double(c) * double(c); mx = std::max(mx, c);
      if (base && s < long(base->n)) { const uint64_t d = base->offsets[s + 1] - base->offsets[s]; sumdeg += double(d); maxdeg = std::max(maxdeg, d); }
    }
  }
  f.batch_size = B; f.distinct_sources = D; f.max_per_source = mx;
  if (B == 0) return f;
  f.avg_per_source = double(B) / double(D); f.top1_share = double(mx) / double(B);
  f.source_coverage = double(D) / double(std::max<long>(n, 1)); f.contention_est = sumsq / double(B);
  if (base) { f.mean_base_degree = sumdeg / double(D); f.max_base_degree = maxdeg; }
  if (D >= 2) {
    std::vector<uint64_t> s; s.reserve(D);
    for (long u = 0; u < n; ++u) if (counts[u]) s.push_back(counts[u]);
    std::sort(s.begin(), s.end());
    double w = 0; for (size_t i = 0; i < s.size(); ++i) w += double(i + 1) * double(s[i]);
    f.gini = 2.0 * w / (double(D) * double(B)) - (double(D) + 1.0) / double(D);
  }
  return f;
}
}  // namespace sw
