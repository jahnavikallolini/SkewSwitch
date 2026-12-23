// Tests for the non-stationary workload families (moving hotspot, burst, alternating, community).
#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include "check.hpp"
#include "generator.hpp"
#include "skew_detector.hpp"
using namespace sw;
static const vid_t N = 20000; static const size_t B = 40000;
static BatchFeatures F(const Batch& b, const CSR& g) { return compute_features_from_counts(count_by_source(b, N, 2), 2, &g); }
static std::vector<int> counts(const Batch& b) { std::vector<int> c(N, 0); for (auto& u : b) c[u.src]++; return c; }
static bool same(const Batch& a, const Batch& b) { if (a.size() != b.size()) return false; for (size_t i = 0; i < a.size(); ++i) if (a[i].src != b[i].src || a[i].dst != b[i].dst || a[i].op != b[i].op) return false; return true; }
int main() {
  CSR g = build_csr(N, generate_random_edges(N, 80000, 3, 1));
  std::puts("[determinism across thread counts, all new kinds, several batch indices]");
  for (Workload w : {Workload::Moving, Workload::Burst, Workload::Alternating, Workload::Community})
    for (uint32_t j = 0; j < 5; ++j) {
      WorkloadSpec s; s.kind = w; s.num_hot = 4; s.hot_fraction = 0.9; s.batch_index = j; s.insert_fraction = 0.7;
      CHECK(same(generate_batch(N, B, s, 11 + j, &g, 1), generate_batch(N, B, s, 11 + j, &g, 4)), (std::string(workload_name(w)) + ": identical for 1 vs 4 threads").c_str()); }
  std::puts("[moving hotspot: hot set shifts every batch]");
  { WorkloadSpec s; s.kind = Workload::Moving; s.num_hot = 4; s.hot_fraction = 0.95; std::vector<std::set<vid_t>> tops;
    for (uint32_t j = 0; j < 4; ++j) {
      s.batch_index = j; auto c = counts(generate_batch(N, B, s, 5, nullptr, 2)); std::set<vid_t> t;
      for (vid_t v = 0; v < N; ++v) if (c[v] > int(B * 0.95 / 4 * 0.7)) t.insert(v);
      tops.push_back(t); CHECK(t.size() == 4, "moving: exactly 4 heavy sources per batch");
    }
    bool disjoint = true; for (size_t a = 0; a < tops.size(); ++a) for (size_t b = a + 1; b < tops.size(); ++b) for (vid_t v : tops[a]) disjoint &= !tops[b].count(v);
    CHECK(disjoint, "moving: heavy-source sets of different batches are disjoint"); }
  std::puts("[burst: only every 4th batch is a hotspot]");
  { WorkloadSpec s; s.kind = Workload::Burst; s.num_hot = 2; s.hot_fraction = 0.95; s.burst_period = 4; double c[4];
    for (uint32_t j = 0; j < 4; ++j) { s.batch_index = j; c[j] = F(generate_batch(N, B, s, 8, nullptr, 2), g).contention_est; }
    CHECK(c[3] > 50 * c[0] && c[3] > 50 * c[1] && c[3] > 50 * c[2], "burst: batch 3 has far higher contention than batches 0-2");
    CHECK(c[0] < 4 && c[1] < 4 && c[2] < 4, "burst: non-burst batches are near-uniform"); }
  std::puts("[alternating: low/high skew]");
  { WorkloadSpec s; s.kind = Workload::Alternating; s.num_hot = 3; s.hot_fraction = 0.9; double c[4];
    for (uint32_t j = 0; j < 4; ++j) { s.batch_index = j; c[j] = F(generate_batch(N, B, s, 9, nullptr, 2), g).contention_est; }
    CHECK(c[1] > 50 * c[0] && c[3] > 50 * c[2] && c[0] < 4 && c[2] < 4, "alternating: odd batches skewed, even uniform"); }
  std::puts("[community: sources concentrate in one contiguous range]");
  { WorkloadSpec s; s.kind = Workload::Community; s.hot_fraction = 0.9; s.community_size = 500; Batch b = generate_batch(N, B, s, 12, nullptr, 2); auto c = counts(b);
    std::vector<long> pre(N + 1, 0); for (vid_t v = 0; v < N; ++v) pre[v + 1] = pre[v] + c[v];
    long best = 0; for (vid_t v = 0; v + 500 <= N; ++v) best = std::max(best, pre[v + 500] - pre[v]);
    CHECK(best > 0.88 * B, "community: >=88% of sources fall inside one 500-vertex window");
    auto f = F(b, g); CHECK(f.max_per_source < 0.01 * B && f.distinct_sources > 400, "community: spread over many sources (moderate per-vertex skew, regional concentration)"); }
  std::printf("\nRESULT: %d checks passed, %d failed\n", g_pass, g_fail); return g_fail ? 1 : 0;
}
