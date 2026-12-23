// Correctness tests for graph, update semantics, CPU baselines, generators, BFS.
// Reference = independent std::set<Edge> model (no shared code with DeltaGraph).
#include <cstdio>
#include <set>
#include "check.hpp"
#include "bfs.hpp"
#include "generator.hpp"
#include "updaters.hpp"
using namespace sw;




struct RefGraph {
  vid_t n; std::set<Edge> E;
  void apply(const Update& u) {
    if (u.src >= n || u.dst >= n) return;
    if (u.op == Op::Insert) E.insert({u.src, u.dst}); else E.erase({u.src, u.dst});
  }
  std::vector<Edge> list() const { return {E.begin(), E.end()}; }
};
static RefGraph ref_from(const CSR& g) {
  RefGraph r{g.n, {}};
  for (vid_t u = 0; u < g.n; ++u) for (uint64_t i = g.offsets[u]; i < g.offsets[u + 1]; ++i) r.E.insert({u, g.adj[i]});
  return r;
}
static bool same_edges(const DeltaGraph& g, const RefGraph& r) { return g.edge_list() == r.list(); }
static bool same_bfs(const DeltaGraph& g, const RefGraph& r, vid_t src) {
  CSR c = build_csr(r.n, r.list());           // reference CSR built from the set model
  return bfs_logical(g, src) == bfs_csr(c, src);
}
static Update I(vid_t a, vid_t b) { return {a, b, Op::Insert}; }
static Update D(vid_t a, vid_t b) { return {a, b, Op::Delete}; }

static void test_empty() {
  std::puts("[empty graph / empty batch / out-of-range]");
  DeltaGraph z(build_csr(0, {}));
  apply_sequential(z, {}); apply_openmp(z, {}, 4);
  CHECK(z.num_edges() == 0, "empty graph stays empty");
  DeltaGraph g(build_csr(5, {}));
  apply_openmp(g, {}, 2);
  CHECK(g.num_edges() == 0, "empty batch no-op");
  apply_sequential(g, {I(9, 1), I(1, 9), D(7, 7)});
  CHECK(g.num_edges() == 0, "out-of-range ignored");
  auto gb = group_by_source({I(9, 1)}, 5, 2);
  CHECK(gb.num_groups() == 0 && gb.offsets.size() == 1, "group_by_source drops out-of-range");
  auto d = bfs_logical(g, 2);
  CHECK(d[2] == 0 && d[0] == -1, "isolated vertices unreachable");
}
static void test_semantics() {
  std::puts("[update semantics]");
  CSR base = build_csr(6, {{0, 1}, {0, 2}, {1, 2}, {3, 3}});
  for (int mode = 0; mode < 2; ++mode) {
    DeltaGraph g(base);
    auto run = [&](const Batch& b) { mode ? apply_openmp(g, b, 3) : apply_sequential(g, b); };
    run({I(0, 1)});                                   // duplicate insert of base edge
    CHECK(g.num_edges() == 4 && g.delta_size() == 0, "dup insert of base edge: no delta");
    run({I(4, 5), I(4, 5), I(4, 5)});                 // duplicate insertions
    CHECK(g.has_edge(4, 5) && g.num_edges() == 5, "duplicate insertions collapse");
    run({D(0, 2)});                                   // delete existing base edge
    CHECK(!g.has_edge(0, 2) && g.del(0).size() == 1, "tombstone base edge");
    run({D(0, 2), D(2, 0)});                          // delete tombstoned / nonexistent
    CHECK(g.num_edges() == 4, "delete absent edges idempotent");
    run({I(0, 2)});                                   // re-insert tombstoned edge
    CHECK(g.has_edge(0, 2) && g.del(0).empty() && g.ins(0).empty(), "reinsert un-tombstones");
    run({I(2, 3), D(2, 3), I(2, 3)});                 // last-op-wins: present
    CHECK(g.has_edge(2, 3), "ins,del,ins -> present");
    run({D(1, 2), I(1, 2), D(1, 2)});                 // last-op-wins: absent
    CHECK(!g.has_edge(1, 2), "del,ins,del -> absent");
    run({I(5, 5), D(3, 3)});                          // self-loops
    CHECK(g.has_edge(5, 5) && !g.has_edge(3, 3), "self-loops supported");
    CSR c = g.compact();
    CHECK(c.n == 6 && build_csr(6, g.edge_list()).adj == c.adj, "compact == logical edge list");
    DeltaGraph g2(c);
    CHECK(g2.edge_list() == g.edge_list() && g2.delta_size() == 0, "post-compaction graph identical");
  }
}
static void test_grouping() {
  std::puts("[group_by_source: accounted for + stable]");
  Batch b;
  for (int i = 0; i < 1000; ++i) b.push_back({vid_t((i * 7) % 13), vid_t(i), (i & 1) ? Op::Insert : Op::Delete});
  for (int T : {1, 2, 3, 8}) {
    auto gb = group_by_source(b, 1000, T);
    CHECK(gb.sorted.size() == b.size(), "no update lost/duplicated");
    bool stable = true, grouped = true;
    for (size_t k = 0; k < gb.num_groups(); ++k) {
      for (uint64_t i = gb.offsets[k]; i < gb.offsets[k + 1]; ++i) {
        if (gb.sorted[i].src != gb.src_ids[k]) grouped = false;
        if (i > gb.offsets[k] && gb.sorted[i].dst < gb.sorted[i - 1].dst) stable = false;  // dst==index
      }
    }
    CHECK(grouped && stable && gb.src_ids.size() == 13, "grouped by src, original order kept");
  }
}
static void test_generator() {
  std::puts("[generator determinism + skew shape]");
  WorkloadSpec s; s.kind = Workload::Hotspot; s.num_hot = 3; s.insert_fraction = 0.7;
  CSR base = build_csr(1000, generate_random_edges(1000, 4000, 1, 1));
  Batch a = generate_batch(1000, 20000, s, 42, &base, 1), b = generate_batch(1000, 20000, s, 42, &base, 4);
  bool eq = a.size() == b.size();
  for (size_t i = 0; eq && i < a.size(); ++i) eq = a[i].src == b[i].src && a[i].dst == b[i].dst && a[i].op == b[i].op;
  CHECK(eq, "batch identical for 1 vs 4 threads");
  CHECK(generate_random_edges(500, 9000, 5, 1) == generate_random_edges(500, 9000, 5, 4), "edges thread-independent");
  std::vector<int> cnt(1000, 0); for (auto& u : a) cnt[u.src]++;
  int mx = 0; for (int c : cnt) mx = std::max(mx, c);
  CHECK(mx > 20000 * 0.25, "hotspot: heaviest source holds >25% of updates (3 hot, p=0.9)");
  WorkloadSpec u; u.kind = Workload::Uniform; Batch ub = generate_batch(1000, 20000, u, 7, nullptr, 2);
  std::fill(cnt.begin(), cnt.end(), 0); for (auto& x : ub) cnt[x.src]++;
  mx = 0; for (int c : cnt) mx = std::max(mx, c);
  CHECK(mx < 20000 * 0.01, "uniform: heaviest source <1% of updates");
  size_t dels = 0; for (auto& x : a) dels += (x.op == Op::Delete);
  CHECK(dels > 20000 * 0.25 && dels < 20000 * 0.35, "insert_fraction ~0.7 respected");
}
static void test_randomized() {
  std::puts("[randomized: seq/OpenMP vs independent reference, edge-set + BFS]");
  const vid_t n = 2000;
  struct Cfg { Workload w; double insf; };
  for (Cfg c : {Cfg{Workload::Uniform, 1.0}, Cfg{Workload::Hotspot, 1.0}, Cfg{Workload::PowerLaw, 1.0},
                Cfg{Workload::Mixed, 1.0}, Cfg{Workload::Uniform, 0.6}, Cfg{Workload::Hotspot, 0.6},
                Cfg{Workload::PowerLaw, 0.6}, Cfg{Workload::Mixed, 0.6}}) {
    CSR base = build_csr(n, generate_random_edges(n, 8000, 11, 2));
    DeltaGraph gs(base), g1(base), g2(base), g4(base);
    RefGraph ref = ref_from(base);
    WorkloadSpec s; s.kind = c.w; s.insert_fraction = c.insf; s.num_hot = 4; s.hot_fraction = 0.85;
    bool ok = true;
    for (int round = 0; round < 3; ++round) {            // consecutive batches on evolving state
      Batch b = generate_batch(n, 20000, s, 100 + round, &base, 2);
      apply_sequential(gs, b); apply_openmp(g1, b, 1); apply_openmp(g2, b, 2); apply_openmp(g4, b, 4);
      for (auto& u : b) ref.apply(u);
      ok = ok && same_edges(gs, ref) && same_edges(g1, ref) && same_edges(g2, ref) && same_edges(g4, ref);
    }
    char msg[96]; std::snprintf(msg, sizeof msg, "%s ins=%.1f: all strategies == reference", workload_name(c.w), c.insf);
    CHECK(ok, msg);
    bool bfs_ok = true;
    for (vid_t src : {vid_t(0), vid_t(1), vid_t(777), vid_t(n - 1)}) bfs_ok = bfs_ok && same_bfs(g4, ref, src);
    std::snprintf(msg, sizeof msg, "%s ins=%.1f: BFS matches reference", workload_name(c.w), c.insf);
    CHECK(bfs_ok, msg);
    CHECK(g4.num_edges() == ref.E.size(), "logical edge count == reference");
  }
}
static void test_large_hotspot() {
  std::puts("[single-vertex hotspot, 50k updates to one source]");
  const vid_t n = 5000;
  CSR base = build_csr(n, generate_random_edges(n, 20000, 3, 1));
  WorkloadSpec s; s.kind = Workload::Hotspot; s.num_hot = 1; s.hot_fraction = 1.0; s.insert_fraction = 0.5;
  Batch b = generate_batch(n, 50000, s, 9, &base, 2);
  DeltaGraph gs(base), go(base); RefGraph ref = ref_from(base);
  apply_sequential(gs, b); apply_openmp(go, b, 4); for (auto& u : b) ref.apply(u);
  CHECK(same_edges(gs, ref) && same_edges(go, ref), "hotspot batch matches reference");
}

int main() {
  test_empty(); test_semantics(); test_grouping(); test_generator(); test_randomized(); test_large_hotspot();
  std::printf("\nRESULT: %d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
