// Audit tests for the GPU-delta-log ALGORITHM, run on the host (no GPU involved).
// They emulate the WRITE PATTERNS of Kernels A/B/C (arbitrary slot order for A, ordered warp writes
// for B, chunked shared-memory dedupe for C) and check that seq-based resolution, capacity planning,
// relocation, hybrid partitioning and compaction reproduce the independent CPU reference exactly.
// This does NOT prove the CUDA kernels are race-free; that needs `skewswitch test` + compute-sanitizer on a GPU.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <unordered_map>
#include "check.hpp"
#include "generator.hpp"
#include "hybrid.hpp"
#include "log_layout.hpp"
using namespace sw;

struct HostLog {                       // emulated device state
  CSR base; LogLayout lay; std::vector<DeltaRec> pool; std::vector<uint32_t> tail; uint64_t next_seq = 0;
  explicit HostLog(const CSR& b) : base(b), lay(b.n), tail(b.n, 0) {}
  void reserve(const std::vector<uint32_t>& cnt) {
    std::vector<uint64_t> old; auto oldtail = tail;
    if (lay.reserve(cnt, 1ull << 40, &old)) {                       // relocation: move first tail[u] records
      std::vector<DeltaRec> np(lay.pool_size());
      for (vid_t u = 0; u < base.n; ++u) for (uint32_t j = 0; j < oldtail[u]; ++j) np[lay.offsets()[u] + j] = pool[old[u] + j];
      pool.swap(np);
    }
  }
  void put(vid_t src, DeltaRec r, uint32_t slot) { pool[lay.offsets()[src] + slot] = r; }
  std::vector<Edge> logical() const { return resolve_logical_edges(base, lay.offsets(), tail, pool); }
  void compact() { CSR nb = build_csr(base.n, logical()); base = nb; lay.reset(); pool.clear(); std::fill(tail.begin(), tail.end(), 0); next_seq = 0; }
};
// Kernel A pattern: every update appends via "atomicAdd" in an ARBITRARY thread order; seq = base + original index.
static void emu_A(HostLog& g, const Batch& b, std::mt19937_64& rng) {
  std::vector<size_t> order(b.size()); for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::shuffle(order.begin(), order.end(), rng);
  for (size_t i : order) { const Update& u = b[i]; if (u.src >= g.base.n || u.dst >= g.base.n) continue;
    g.put(u.src, make_rec(u.dst, uint32_t(g.next_seq + i), u.op), g.tail[u.src]++); }
}
// Kernel B pattern: group owner writes consecutive records in group order; seq = base + sorted index.
static void emu_B(HostLog& g, const Batch& b, int T) {
  GroupedBatch gb = group_by_source(b, g.base.n, T);
  for (size_t k = 0; k < gb.num_groups(); ++k) { uint32_t t = g.tail[gb.src_ids[k]];
    for (uint64_t i = gb.offsets[k]; i < gb.offsets[k + 1]; ++i) g.put(gb.src_ids[k], make_rec(gb.sorted[i].dst, uint32_t(g.next_seq + i), gb.sorted[i].op), t++);
    g.tail[gb.src_ids[k]] = t; }
}
// Kernel C pattern: chunks of 1024 in RANDOM order; within a chunk keep only the LAST update per dst; one tail bump per chunk.
static void emu_C(HostLog& g, const Batch& b, int T, std::mt19937_64& rng, uint64_t* dropped = nullptr) {
  GroupedBatch gb = group_by_source(b, g.base.n, T);
  auto pre = chunk_prefix(gb);
  std::vector<uint64_t> items(pre.back()); for (size_t i = 0; i < items.size(); ++i) items[i] = i;
  std::shuffle(items.begin(), items.end(), rng);
  for (uint64_t w : items) {
    size_t k = std::upper_bound(pre.begin(), pre.end(), w) - pre.begin() - 1;
    uint64_t lo = gb.offsets[k] + (w - pre[k]) * kBlockChunk, hi = std::min<uint64_t>(gb.offsets[k + 1], lo + kBlockChunk);
    std::unordered_map<vid_t, uint64_t> last;
    for (uint64_t i = lo; i < hi; ++i) last[gb.sorted[i].dst] = i;
    std::vector<uint64_t> keep; for (uint64_t i = lo; i < hi; ++i) if (last[gb.sorted[i].dst] == i) keep.push_back(i);
    if (dropped) *dropped += (hi - lo) - keep.size();
    uint32_t base_slot = g.tail[gb.src_ids[k]]; g.tail[gb.src_ids[k]] += uint32_t(keep.size());
    for (size_t j = 0; j < keep.size(); ++j) g.put(gb.src_ids[k], make_rec(gb.sorted[keep[j]].dst, uint32_t(g.next_seq + keep[j]), gb.sorted[keep[j]].op), base_slot + uint32_t(j));
  }
}
static bool same(const std::vector<Edge>& a, const DeltaGraph& g) { return a == g.edge_list(); }

static void test_layout() {
  std::puts("[LogLayout: growth, relocation, overflow, memory limit]");
  LogLayout L(4); std::vector<uint64_t> old;
  CHECK(L.reserve({3, 0, 0, 20}, 1 << 20, &old) && L.pool_size() == 48 && old.size() == 5 && old[4] == 0, "first reserve plans layout (8+0+0+40 records)");
  CHECK(L.capacity()[0] == 8 && L.capacity()[1] == 0 && L.capacity()[3] == 40, "cap = max(8, 2*need) for overflowing sources only");
  CHECK(!L.reserve({2, 0, 0, 20}, 1 << 20, &old), "fits in existing capacity: no relocation");
  CHECK(L.reserved()[0] == 5 && L.reserved()[3] == 40, "reserved committed");
  CHECK(L.reserve({4, 0, 1, 0}, 1 << 20, &old) && old[4] == 8 + 0 + 0 + 40, "overflow of one source relocates; old offsets returned");
  auto cap_before = L.capacity(); auto res_before = L.reserved();
  bool threw = false; try { L.reserve({0x7ffffff0u, 0, 0, 0}, 1ull << 62, &old); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw && L.capacity() == cap_before && L.reserved() == res_before, "2^31-per-source overflow throws, state unchanged");
  threw = false; try { L.reserve({0, 1000, 0, 0}, 100, &old); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw && L.capacity() == cap_before && L.reserved() == res_before, "pool memory limit throws, state unchanged");
  bool threw2 = false; try { L.reserve({1, 2}, 1 << 20, &old); } catch (const std::runtime_error&) { threw2 = true; }
  CHECK(threw2, "counts size mismatch rejected");
}
static void test_partition() {
  std::puts("[partition_batch: invariants]");
  const vid_t n = 3000; CSR base = build_csr(n, generate_random_edges(n, 9000, 1, 1));
  WorkloadSpec s; s.kind = Workload::Mixed; s.num_hot = 2; s.hot_fraction = 0.95; s.insert_fraction = 0.7;
  Batch b = generate_batch(n, 60000, s, 4, &base, 2); b.push_back({n + 5, 1, Op::Insert}); b.push_back({1, n + 5, Op::Delete});
  Thresholds t; t.warp_min_updates = 8; t.block_min_updates = 2000; t.enable_block_kernel = true;
  auto cnt = count_by_source(b, n, 2);
  PartitionedBatch p1 = partition_batch(b, n, cnt, t, 1), p4 = partition_batch(b, n, cnt, t, 4);
  CHECK(p1.cold.size() + p1.warm.size() + p1.hot.size() == b.size() - 2, "every valid update in exactly one class; invalid dropped");
  auto eq = [](const Batch& x, const Batch& y) { if (x.size() != y.size()) return false; for (size_t i = 0; i < x.size(); ++i) if (x[i].src != y[i].src || x[i].dst != y[i].dst || x[i].op != y[i].op) return false; return true; };
  CHECK(eq(p1.cold, p4.cold) && eq(p1.warm, p4.warm) && eq(p1.hot, p4.hot), "partition independent of thread count");
  std::vector<int> cls(n, -1); bool one_class = true;
  auto mark = [&](const Batch& x, int c) { for (auto& u : x) { if (cls[u.src] != -1 && cls[u.src] != c) one_class = false; cls[u.src] = c; } };
  mark(p1.cold, 0); mark(p1.warm, 1); mark(p1.hot, 2);
  CHECK(one_class, "each source belongs to exactly ONE class (seq-ordering invariant)");
  bool thr_ok = true; for (auto& u : p1.hot) thr_ok &= cnt[u.src] >= t.block_min_updates;
  for (auto& u : p1.cold) thr_ok &= cnt[u.src] < t.warp_min_updates;
  CHECK(thr_ok && !p1.hot.empty() && !p1.cold.empty() && !p1.warm.empty(), "class thresholds respected; all three classes populated on mixed batch");
  bool stable = true; std::vector<size_t> pos(n, 0);   // per-source relative order preserved: compare to original subsequence
  std::vector<std::vector<vid_t>> orig(n), got(n);
  for (auto& u : b) if (u.src < n && u.dst < n) orig[u.src].push_back(u.dst);
  for (auto* x : {&p1.cold, &p1.warm, &p1.hot}) for (auto& u : *x) got[u.src].push_back(u.dst);
  for (vid_t u = 0; u < n; ++u) stable &= orig[u] == got[u];
  CHECK(stable, "per-source order preserved (stable)");
  for (int e = 0; e < 4; ++e) { Thresholds te = t; te.enable_block_kernel = (e & 1); if (e & 2) te.warp_min_updates = 1u << 30;
    auto q = partition_batch(b, n, cnt, te, 2); CHECK(q.cold.size() + q.warm.size() + q.hot.size() == b.size() - 2, "empty-class combinations conserve updates"); }
  CHECK(partition_batch({}, n, std::vector<uint32_t>(n, 0), t, 2).cold.empty(), "empty batch");
  auto gb = group_by_source(b, n, 2); auto pre = chunk_prefix(gb);
  uint64_t chunks = 0; for (size_t g = 0; g < gb.num_groups(); ++g) chunks += (gb.offsets[g + 1] - gb.offsets[g] + kBlockChunk - 1) / kBlockChunk;
  CHECK(pre.back() == chunks && pre.size() == gb.num_groups() + 1, "chunk_prefix consistent");
}
static void test_equivalence() {
  std::puts("[emulated kernel write-patterns == CPU reference (multi-batch, relocation, hybrid, compaction)]");
  const vid_t n = 1500; std::mt19937_64 rng(2024);
  for (double insf : {1.0, 0.6}) for (Workload w : {Workload::Uniform, Workload::Hotspot, Workload::PowerLaw, Workload::Mixed, Workload::Moving, Workload::Burst, Workload::Alternating, Workload::Community}) {
    CSR base = build_csr(n, generate_random_edges(n, 6000, 5, 1));
    HostLog gA(base), gB(base), gC(base), gH(base); DeltaGraph cpu(base);
    uint64_t dropped = 0, dropped_h = 0;
    WorkloadSpec s; s.kind = w; s.insert_fraction = insf; s.num_hot = 2; s.hot_fraction = 0.9; s.zipf_s = 1.3;
    Thresholds t; t.warp_min_updates = 6; t.block_min_updates = 600; t.enable_block_kernel = true;
    for (int r = 0; r < 5; ++r) {
      size_t B = std::vector<size_t>{1, 40, 7000, 30000, 12000}[r];
      s.batch_index = uint32_t(r); s.burst_period = 2; s.community_size = 60;
      Batch b = generate_batch(n, B, s, 70 + r, &base, 2);
      apply_sequential(cpu, b);
      auto cnt = count_by_source(b, n, 2);
      gA.reserve(cnt); emu_A(gA, b, rng); gA.next_seq += b.size();
      gB.reserve(cnt); emu_B(gB, b, 2); gB.next_seq += b.size();
      gC.reserve(cnt); emu_C(gC, b, 2, rng, &dropped); gC.next_seq += b.size();
      gH.reserve(cnt);                                          // hybrid: partition by source class, 3 kernels
      PartitionedBatch p = partition_batch(b, n, cnt, t, 2);
      uint64_t sb = gH.next_seq;                                // per-class seq bases (disjoint index ranges)
      emu_A(gH, p.cold, rng); gH.next_seq = sb + p.cold.size();
      emu_B(gH, p.warm, 2);   gH.next_seq += p.warm.size();
      emu_C(gH, p.hot, 2, rng, &dropped_h); gH.next_seq = sb + b.size();
    }
    char m[96]; std::snprintf(m, sizeof m, "%s ins=%.1f", workload_name(w), insf);
    CHECK(same(gA.logical(), cpu), (std::string(m) + ": A pattern (arbitrary slot order) == reference").c_str());
    CHECK(same(gB.logical(), cpu), (std::string(m) + ": B pattern == reference").c_str());
    CHECK(same(gC.logical(), cpu), (std::string(m) + ": C pattern (chunked dedupe, random chunk order) == reference").c_str());
    CHECK(same(gH.logical(), cpu), (std::string(m) + ": hybrid (A+B+C on one batch) == reference").c_str());
    if (w == Workload::Hotspot) CHECK(dropped > 0, "Kernel C dedupe actually removed records in hotspot batches");
    gH.compact();                                            // compaction mid-stream, then keep going
    CHECK(gH.base.m() == cpu.num_edges() && gH.lay.pool_size() == 0, "compaction folds log into CSR and resets layout/seq");
    CSR cb = gH.base; DeltaGraph cpu2(cb);
    Batch b2 = generate_batch(n, 9000, s, 999, &cb, 2); apply_sequential(cpu2, b2);
    auto cnt2 = count_by_source(b2, n, 2); gH.reserve(cnt2); emu_B(gH, b2, 2); gH.next_seq += b2.size();
    CHECK(same(gH.logical(), cpu2), (std::string(m) + ": updates after compaction == reference").c_str());
  }
}
static void test_edge_cases() {
  std::puts("[adversarial same-edge sequences across kernels/batches]");
  const vid_t n = 20; CSR base = build_csr(n, {{1, 2}, {1, 3}, {5, 5}});
  std::mt19937_64 rng(1);
  for (int mode = 0; mode < 3; ++mode) {
    HostLog g(base); DeltaGraph cpu(base);
    std::vector<Batch> bs = {
      {{1, 2, Op::Delete}, {1, 2, Op::Insert}, {1, 2, Op::Delete}, {7, 7, Op::Insert}, {7, 7, Op::Insert}},
      {{1, 2, Op::Insert}, {7, 7, Op::Delete}, {5, 5, Op::Delete}, {5, 5, Op::Insert}, {5, 5, Op::Delete}},
      Batch(3000, Update{9, 4, Op::Insert}), {{9, 4, Op::Delete}}, {{9, 4, Op::Insert}, {9, 4, Op::Delete}, {9, 4, Op::Insert}}};
    for (auto& b : bs) { apply_sequential(cpu, b); auto cnt = count_by_source(b, n, 1); g.reserve(cnt);
      if (mode == 0) emu_A(g, b, rng); else if (mode == 1) emu_B(g, b, 1); else emu_C(g, b, 1, rng);
      g.next_seq += b.size(); }
    CHECK(same(g.logical(), cpu), "repeated ins/del of one edge within and across batches");
  }
  HostLog e(build_csr(0, {})); CHECK(e.logical().empty(), "empty graph resolves to empty");
}
static void test_cost_model_and_cfg() {
  std::puts("[CostModel + config loaders]");
  CostModel m; m.valid[0] = m.valid[1] = true;                         // thread: 2*ln(contention); warp: constant ln(0.5)... = 0.5ms
  m.w[0][2] = 1.0; m.w[1][0] = std::log(8.0);
  BatchFeatures lo; lo.batch_size = 1000; lo.contention_est = 1.0; BatchFeatures hi = lo; hi.contention_est = 100.0;
  NEAR(m.predict_ms(Strategy::ThreadCentric, hi), 100.0, 1e-9, "predict = exp(w.phi)");
  CHECK(std::isinf(m.predict_ms(Strategy::BlockCooperative, hi)), "missing model => +inf");
  CHECK(m.select(lo, true) == Strategy::ThreadCentric && m.select(hi, true) == Strategy::WarpCooperative, "argmin of predicted time");
  BatchFeatures z; CHECK(m.select(z, true) == Strategy::ThreadCentric, "empty batch -> thread");
  { std::ofstream f("/tmp/sw_thr.cfg"); f << "# test\ntrained_on = train\nwarp_min_updates = 12\nblock_min_updates=999\nbatch_moderate_contention = 3.5\nenable_block_kernel = 1\n"; }
  Thresholds t; std::string tr, err;
  CHECK(load_thresholds("/tmp/sw_thr.cfg", t, &tr, &err) && t.warp_min_updates == 12 && t.block_min_updates == 999 && t.enable_block_kernel && tr == "train", "thresholds cfg parsed");
  CHECK(!load_thresholds("/nonexistent.cfg", t, &tr, &err) && !err.empty(), "missing file reported");
  { std::ofstream f("/tmp/sw_cm.cfg"); f << "trained_on = train\nw_thread = 0 0 1 0 0 0 0\nw_warp = 2 0 0 0 0 0 0\n"; }
  CostModel m2; CHECK(load_cost_model("/tmp/sw_cm.cfg", m2, &tr, &err) && m2.valid[0] && m2.valid[1] && !m2.valid[2] && tr == "train", "cost model cfg parsed");
  { std::ofstream f("/tmp/sw_bad.cfg"); f << "w_thread = 1 2 3\n"; }
  CostModel m3; CHECK(!load_cost_model("/tmp/sw_bad.cfg", m3, &tr, &err), "wrong weight count rejected");
}
int main() {
  test_layout(); test_partition(); test_equivalence(); test_edge_cases(); test_cost_model_and_cfg();
  std::printf("\nRESULT: %d checks passed, %d failed\n", g_pass, g_fail); return g_fail ? 1 : 0;
}
