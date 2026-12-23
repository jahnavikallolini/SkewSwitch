#include <cmath>
#include "check.hpp"
#include "generator.hpp"
#include "skew_detector.hpp"
using namespace sw;
static BatchFeatures feats(const DeltaGraph& g, const Batch& b, int T = 2) {
  return compute_features(group_by_source(b, g.n(), T), g, T);
}
int main() {
  DeltaGraph g(build_csr(100, {{1, 2}, {1, 3}, {1, 4}, {5, 6}}));
  std::puts("[skew detector: hand-computed cases]");
  auto e = feats(g, {});
  CHECK(e.batch_size == 0 && e.gini == 0 && e.contention_est == 0 && e.avg_per_source == 0, "empty batch -> zeros");
  auto one = feats(g, {{1, 9, Op::Insert}});
  CHECK(one.batch_size == 1 && one.distinct_sources == 1 && one.gini == 0 && one.contention_est == 1.0, "singleton");
  NEAR(one.mean_base_degree, 3.0, 1e-12, "singleton: base degree of src 1 is 3");
  Batch b;  // counts {1,1,1,9}: gini 0.5, contention 84/12 = 7
  b.push_back({10, 1, Op::Insert}); b.push_back({11, 1, Op::Insert}); b.push_back({12, 1, Op::Delete});
  for (int i = 0; i < 9; ++i) b.push_back({1, vid_t(20 + i), Op::Insert});
  auto f = feats(g, b);
  CHECK(f.batch_size == 12 && f.distinct_sources == 4 && f.max_per_source == 9, "counts: B, distinct, max");
  NEAR(f.avg_per_source, 3.0, 1e-12, "avg per source = 12/4");
  NEAR(f.top1_share, 0.75, 1e-12, "top1 share = 9/12");
  NEAR(f.gini, 0.5, 1e-12, "gini {1,1,1,9} = 0.5");
  NEAR(f.contention_est, 7.0, 1e-12, "contention_est = 84/12");
  NEAR(f.duplicate_edge_ratio, 0.0, 1e-12, "no duplicate edges");
  NEAR(f.insert_fraction, 11.0 / 12.0, 1e-12, "insert fraction");
  NEAR(f.source_coverage, 0.04, 1e-12, "coverage 4/100");
  CHECK(f.max_base_degree == 3, "max base degree among affected sources");
  Batch d = {{3, 4, Op::Insert}, {3, 4, Op::Insert}, {3, 4, Op::Delete}, {3, 5, Op::Insert}};
  NEAR(feats(g, d).duplicate_edge_ratio, 0.5, 1e-12, "dup ratio: 2 distinct edges / 4 updates");
  Batch same(100, Update{7, 8, Op::Insert});
  auto fs = feats(g, same);
  NEAR(fs.duplicate_edge_ratio, 0.99, 1e-12, "100 identical updates -> dup 0.99");
  CHECK(fs.gini == 0 && fs.max_per_source == 100, "single source: gini 0, max 100");
  Batch oob = {{500, 1, Op::Insert}, {1, 500, Op::Insert}, {2, 3, Op::Insert}};
  CHECK(feats(g, oob).batch_size == 1, "out-of-src-range updates excluded from B");

  std::puts("[skew detector: workload ordering + thread independence]");
  CSR base = build_csr(5000, generate_random_edges(5000, 20000, 1, 1));
  DeltaGraph G(base);
  WorkloadSpec u, h, p; u.kind = Workload::Uniform; h.kind = Workload::Hotspot; h.num_hot = 2; p.kind = Workload::PowerLaw;
  auto fu = feats(G, generate_batch(5000, 50000, u, 1, nullptr, 2), 1);
  auto fh = feats(G, generate_batch(5000, 50000, h, 1, nullptr, 2), 1);
  auto fp = feats(G, generate_batch(5000, 50000, p, 1, nullptr, 2), 1);
  CHECK(fu.contention_est < fp.contention_est && fp.contention_est < fh.contention_est, "contention_est: uniform < powerlaw < hotspot");
  CHECK(fu.max_per_source < fh.max_per_source && fu.top1_share < 0.01 && fh.top1_share > 0.3, "max/top1 reflect hotspot");
  auto fh4 = feats(G, generate_batch(5000, 50000, h, 1, nullptr, 2), 4);
  NEAR(fh.gini, fh4.gini, 1e-12, "gini identical across thread counts");
  NEAR(fh.contention_est, fh4.contention_est, 1e-9, "contention identical across thread counts");
  CHECK(fh.max_per_source == fh4.max_per_source && fh.distinct_sources == fh4.distinct_sources, "counts identical across thread counts");
  std::puts("[counts-only features agree with full features on shared fields]");
  for (auto kind : {Workload::Uniform, Workload::Hotspot, Workload::PowerLaw}) {
    WorkloadSpec w; w.kind = kind; w.num_hot = 3;
    Batch bb = generate_batch(5000, 40000, w, 3, nullptr, 2);
    auto full = feats(G, bb, 2);
    auto cheap = compute_features_from_counts(count_by_source(bb, 5000, 2), 2);
    CHECK(full.batch_size == cheap.batch_size && full.distinct_sources == cheap.distinct_sources && full.max_per_source == cheap.max_per_source, "counts-only: B/distinct/max");
    NEAR(full.gini, cheap.gini, 1e-12, "counts-only: gini"); NEAR(full.contention_est, cheap.contention_est, 1e-9, "counts-only: contention");
    NEAR(full.top1_share, cheap.top1_share, 1e-12, "counts-only: top1"); NEAR(full.source_coverage, cheap.source_coverage, 1e-12, "counts-only: coverage");
  }
  CHECK(compute_features_from_counts({}, 2).batch_size == 0 && compute_features_from_counts(std::vector<uint32_t>(10, 0), 2).gini == 0, "counts-only: empty");
  std::printf("\nRESULT: %d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
