// Host-side management of the GPU delta log: allocation, capacity planning/relocation (LogLayout),
// batch upload, kernel dispatch (A, B, C, hybrid) with timing, logical-state materialisation,
// device compaction, and GPU BFS. Planning/resolution logic lives in log_layout.cpp (unit-tested on host).
#include <algorithm>
#include <chrono>
#include <cstring>
#include "cuda_kernels.cuh"
#include "updaters.hpp"
namespace sw {

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

__global__ void k_relocate(uint32_t n, const uint64_t* old_off, const DeltaRec* old_pool,
                           const uint64_t* new_off, DeltaRec* new_pool, const uint32_t* tail) {
  for (uint32_t u = blockIdx.x; u < n; u += gridDim.x) {
    const uint32_t t = tail[u];
    for (uint32_t j = threadIdx.x; j < t; j += blockDim.x) new_pool[new_off[u] + j] = old_pool[old_off[u] + j];
  }
}
template <class T> struct DevBuf {          // owning device buffer, grows on demand, never shrinks
  T* p = nullptr; size_t cap = 0;
  DevBuf() = default; DevBuf(const DevBuf&) = delete; DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() { if (p) cudaFree(p); }
  void ensure(size_t need) {
    if (need <= cap) return;
    if (p) { CUDA_CHECK(cudaFree(p)); p = nullptr; cap = 0; }
    const size_t nc = std::max<size_t>(need, 16);
    CUDA_CHECK(cudaMalloc(&p, nc * sizeof(T))); cap = nc;
  }
  void upload(const T* src, size_t cnt) { if (cnt) CUDA_CHECK(cudaMemcpy(p, src, cnt * sizeof(T), cudaMemcpyHostToDevice)); }
  void release() { if (p) cudaFree(p); p = nullptr; cap = 0; }
};
}  // namespace

GpuInfo query_gpu() {
  GpuInfo g; int cnt = 0;
  cudaError_t e = cudaGetDeviceCount(&cnt);
  if (e != cudaSuccess || cnt == 0) { g.error = (e != cudaSuccess) ? cudaGetErrorString(e) : "no CUDA device"; cudaGetLastError(); return g; }
  cudaDeviceProp p; if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { g.error = "cudaGetDeviceProperties failed"; return g; }
  g.available = true; g.name = p.name; g.cc_major = p.major; g.cc_minor = p.minor; g.sm_count = p.multiProcessorCount;
  g.mem_bytes = p.totalGlobalMem; cudaRuntimeGetVersion(&g.runtime_ver); cudaDriverGetVersion(&g.driver_ver);
  return g;
}

struct GpuDeltaGraph::Impl {
  CSR base; uint32_t n = 0; LogLayout lay; uint64_t next_seq = 0;
  DevBuf<uint64_t> d_off; DevBuf<uint32_t> d_tail; DevBuf<DeltaRec> d_pool;
  DevBuf<Update> u_all, u_cold, u_warm, u_hot;
  DevBuf<uint32_t> gsrc_w, gsrc_h; DevBuf<uint64_t> goff_w, goff_h, cpre_h;
  cudaEvent_t e0{}, e1{}, e2{}, eS{}, eE[3]{}, eF{}; cudaStream_t st[3]{};

  explicit Impl(const CSR& b) : base(b), n(b.n), lay(b.n) {
    if (b.n >= 0xffffffffu) throw std::runtime_error("n must be < 2^32-1 (0xffffffff is the Kernel C table sentinel)");
    d_off.ensure(size_t(n) + 1); upload_offsets();
    d_tail.ensure(std::max<size_t>(n, 1)); CUDA_CHECK(cudaMemset(d_tail.p, 0, std::max<size_t>(n, 1) * sizeof(uint32_t)));
    for (cudaEvent_t* e : {&e0, &e1, &e2, &eS, &eE[0], &eE[1], &eE[2], &eF}) CUDA_CHECK(cudaEventCreate(e));
    for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking));
  }
  ~Impl() {
    for (cudaEvent_t e : {e0, e1, e2, eS, eE[0], eE[1], eE[2], eF}) cudaEventDestroy(e);
    for (int i = 0; i < 3; ++i) cudaStreamDestroy(st[i]);
  }
  void upload_offsets() { CUDA_CHECK(cudaMemcpy(d_off.p, lay.offsets().data(), (size_t(n) + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice)); }
  DeviceView view() { return DeviceView{n, d_off.p, d_tail.p, d_pool.p}; }

  // Plan on a COPY, allocate, relocate, then adopt: a throw (limit or cudaMalloc) leaves host+device unchanged.
  bool reserve(const std::vector<uint32_t>& cnt) {
    size_t freeb = 0, totb = 0; CUDA_CHECK(cudaMemGetInfo(&freeb, &totb));
    LogLayout trial = lay; std::vector<uint64_t> old;
    const bool reloc = trial.reserve(cnt, uint64_t(freeb) * 8 / 10 / sizeof(DeltaRec), &old);
    if (reloc) {
      DevBuf<DeltaRec> np; np.ensure(std::max<uint64_t>(trial.pool_size(), 1));
      DevBuf<uint64_t> noff; noff.ensure(size_t(n) + 1);
      CUDA_CHECK(cudaMemcpy(noff.p, trial.offsets().data(), (size_t(n) + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
      if (d_pool.p) k_relocate<<<unsigned(std::min<uint32_t>(std::max<uint32_t>(n, 1), 65535)), 128>>>(n, d_off.p, d_pool.p, noff.p, np.p, d_tail.p);
      CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
      std::swap(d_pool.p, np.p); std::swap(d_pool.cap, np.cap); std::swap(d_off.p, noff.p); std::swap(d_off.cap, noff.cap);
    }
    lay = std::move(trial);
    return reloc;
  }
  void check_seq(size_t B) const { if (next_seq + B >= kMaxSeq) throw std::runtime_error("seq space exhausted: call compact_in_place()"); }
  void finish_events(GpuTiming& t, cudaEvent_t a, cudaEvent_t b, cudaEvent_t c) {
    CUDA_CHECK(cudaEventSynchronize(c)); float x = 0, y = 0; cudaEventElapsedTime(&x, a, b); cudaEventElapsedTime(&y, b, c);
    t.h2d_ms = x; t.kernel_ms = y;
  }
};

GpuDeltaGraph::GpuDeltaGraph(const CSR& base) : p_(new Impl(base)) {}
GpuDeltaGraph::~GpuDeltaGraph() { delete p_; }
uint64_t GpuDeltaGraph::num_records() const {
  std::vector<uint32_t> tail(p_->n, 0);
  if (p_->n) CUDA_CHECK(cudaMemcpy(tail.data(), p_->d_tail.p, p_->n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  uint64_t s = 0; for (auto t : tail) s += t; return s;
}

GpuTiming GpuDeltaGraph::apply_thread(const Batch& b, int threads, const std::vector<uint32_t>* pre) {
  Impl& I = *p_; GpuTiming t; const auto T0 = Clock::now(); I.check_seq(b.size());
  auto c0 = Clock::now();
  std::vector<uint32_t> cnt = pre ? *pre : count_by_source(b, I.n, threads);  // pre: histogram already paid by selector
  t.prep_ms = ms_since(c0);
  c0 = Clock::now(); t.relocated = I.reserve(cnt); t.reserve_ms = ms_since(c0);
  I.u_all.ensure(std::max<size_t>(b.size(), 1));
  CUDA_CHECK(cudaEventRecord(I.e0)); I.u_all.upload(b.data(), b.size()); CUDA_CHECK(cudaEventRecord(I.e1));
  launch_thread_kernel(I.view(), I.u_all.p, b.size(), uint32_t(I.next_seq), 0);
  CUDA_CHECK(cudaEventRecord(I.e2)); I.finish_events(t, I.e0, I.e1, I.e2);
  uint64_t v = 0; for (auto c : cnt) v += c; t.n_cold = v;
  I.next_seq += b.size(); t.total_ms = ms_since(T0); return t;
}


GpuTiming GpuDeltaGraph::apply_warp(const Batch& b, int threads) {
  Impl& I = *p_; GpuTiming t; const auto T0 = Clock::now(); I.check_seq(b.size());
  auto c0 = Clock::now();
  GroupedBatch gb = group_by_source(b, I.n, threads);
  std::vector<uint32_t> cnt(I.n, 0);
  for (size_t k = 0; k < gb.num_groups(); ++k) cnt[gb.src_ids[k]] = uint32_t(gb.offsets[k + 1] - gb.offsets[k]);
  t.prep_ms = ms_since(c0);
  c0 = Clock::now(); t.relocated = I.reserve(cnt); t.reserve_ms = ms_since(c0);
  const size_t G = gb.num_groups();
  I.u_warm.ensure(std::max<size_t>(gb.sorted.size(), 1)); I.gsrc_w.ensure(std::max<size_t>(G, 1)); I.goff_w.ensure(G + 1);
  CUDA_CHECK(cudaEventRecord(I.e0));
  I.u_warm.upload(gb.sorted.data(), gb.sorted.size()); I.gsrc_w.upload(gb.src_ids.data(), G); I.goff_w.upload(gb.offsets.data(), G + 1);
  CUDA_CHECK(cudaEventRecord(I.e1));
  launch_warp_kernel(I.view(), I.u_warm.p, I.gsrc_w.p, I.goff_w.p, G, uint32_t(I.next_seq), 0);
  CUDA_CHECK(cudaEventRecord(I.e2)); I.finish_events(t, I.e0, I.e1, I.e2);
  t.n_warm = gb.sorted.size();
  I.next_seq += b.size(); t.total_ms = ms_since(T0); return t;
}

GpuTiming GpuDeltaGraph::apply_block(const Batch& b, int threads) {
  Impl& I = *p_; GpuTiming t; const auto T0 = Clock::now(); I.check_seq(b.size());
  auto c0 = Clock::now();
  GroupedBatch gb = group_by_source(b, I.n, threads);
  std::vector<uint32_t> cnt(I.n, 0);
  for (size_t k = 0; k < gb.num_groups(); ++k) cnt[gb.src_ids[k]] = uint32_t(gb.offsets[k + 1] - gb.offsets[k]);
  std::vector<uint64_t> cpre = chunk_prefix(gb);
  t.prep_ms = ms_since(c0);
  c0 = Clock::now(); t.relocated = I.reserve(cnt); t.reserve_ms = ms_since(c0);
  const size_t G = gb.num_groups();
  I.u_hot.ensure(std::max<size_t>(gb.sorted.size(), 1)); I.gsrc_h.ensure(std::max<size_t>(G, 1));
  I.goff_h.ensure(G + 1); I.cpre_h.ensure(G + 1);
  CUDA_CHECK(cudaEventRecord(I.e0));
  I.u_hot.upload(gb.sorted.data(), gb.sorted.size()); I.gsrc_h.upload(gb.src_ids.data(), G);
  I.goff_h.upload(gb.offsets.data(), G + 1); I.cpre_h.upload(cpre.data(), G + 1);
  CUDA_CHECK(cudaEventRecord(I.e1));
  launch_block_kernel(I.view(), I.u_hot.p, I.gsrc_h.p, I.goff_h.p, I.cpre_h.p, G, uint32_t(I.next_seq), 0);
  CUDA_CHECK(cudaEventRecord(I.e2)); I.finish_events(t, I.e0, I.e1, I.e2);
  t.n_hot = gb.sorted.size();
  I.next_seq += b.size(); t.total_ms = ms_since(T0); return t;
}

GpuTiming GpuDeltaGraph::apply_hybrid(const Batch& b, int threads, const Thresholds& th) {
  Impl& I = *p_; GpuTiming t; const auto T0 = Clock::now(); I.check_seq(b.size());
  auto c0 = Clock::now();
  std::vector<uint32_t> cnt = count_by_source(b, I.n, threads);
  PartitionedBatch pb = partition_batch(b, I.n, cnt, th, threads);          // cold / warm / hot (stable, by source class)
  GroupedBatch gw = group_by_source(pb.warm, I.n, threads), gh = group_by_source(pb.hot, I.n, threads);
  std::vector<uint64_t> cpre = chunk_prefix(gh);
  t.prep_ms = ms_since(c0);
  c0 = Clock::now(); t.relocated = I.reserve(cnt); t.reserve_ms = ms_since(c0);
  const size_t Gw = gw.num_groups(), Gh = gh.num_groups();
  I.u_cold.ensure(std::max<size_t>(pb.cold.size(), 1));
  I.u_warm.ensure(std::max<size_t>(gw.sorted.size(), 1)); I.gsrc_w.ensure(std::max<size_t>(Gw, 1)); I.goff_w.ensure(Gw + 1);
  I.u_hot.ensure(std::max<size_t>(gh.sorted.size(), 1)); I.gsrc_h.ensure(std::max<size_t>(Gh, 1)); I.goff_h.ensure(Gh + 1); I.cpre_h.ensure(Gh + 1);
  CUDA_CHECK(cudaEventRecord(I.e0));
  I.u_cold.upload(pb.cold.data(), pb.cold.size());
  I.u_warm.upload(gw.sorted.data(), gw.sorted.size()); I.gsrc_w.upload(gw.src_ids.data(), Gw); I.goff_w.upload(gw.offsets.data(), Gw + 1);
  I.u_hot.upload(gh.sorted.data(), gh.sorted.size()); I.gsrc_h.upload(gh.src_ids.data(), Gh); I.goff_h.upload(gh.offsets.data(), Gh + 1); I.cpre_h.upload(cpre.data(), Gh + 1);
  CUDA_CHECK(cudaEventRecord(I.e1));
  CUDA_CHECK(cudaStreamSynchronize(0));   // pageable H2D may return before the DMA finishes; make uploads complete before non-blocking streams run
  const uint32_t sb = uint32_t(I.next_seq);   // disjoint per-class seq ranges (each source lives in one class)
  const uint32_t sw_ = sb + uint32_t(pb.cold.size()), sh_ = sw_ + uint32_t(gw.sorted.size());
  CUDA_CHECK(cudaEventRecord(I.eS, I.st[0]));
  CUDA_CHECK(cudaStreamWaitEvent(I.st[1], I.eS, 0)); CUDA_CHECK(cudaStreamWaitEvent(I.st[2], I.eS, 0));
  launch_thread_kernel(I.view(), I.u_cold.p, pb.cold.size(), sb, I.st[0]);                                   // cold  -> Kernel A
  launch_warp_kernel(I.view(), I.u_warm.p, I.gsrc_w.p, I.goff_w.p, Gw, sw_, I.st[1]);                       // warm  -> Kernel B
  launch_block_kernel(I.view(), I.u_hot.p, I.gsrc_h.p, I.goff_h.p, I.cpre_h.p, Gh, sh_, I.st[2]);           // hot   -> Kernel C
  CUDA_CHECK(cudaEventRecord(I.eE[1], I.st[1])); CUDA_CHECK(cudaEventRecord(I.eE[2], I.st[2]));
  CUDA_CHECK(cudaStreamWaitEvent(I.st[0], I.eE[1], 0)); CUDA_CHECK(cudaStreamWaitEvent(I.st[0], I.eE[2], 0));
  CUDA_CHECK(cudaEventRecord(I.eF, I.st[0])); CUDA_CHECK(cudaEventSynchronize(I.eF));
  float x = 0, y = 0; cudaEventElapsedTime(&x, I.e0, I.e1); cudaEventElapsedTime(&y, I.eS, I.eF);
  t.h2d_ms = x; t.kernel_ms = y;
  t.n_cold = pb.cold.size(); t.n_warm = gw.sorted.size(); t.n_hot = gh.sorted.size();
  I.next_seq += b.size(); t.total_ms = ms_since(T0); return t;
}

GpuTiming GpuDeltaGraph::apply(Strategy s, const Batch& b, int threads, const std::vector<uint32_t>* pre) {
  switch (s) {
    case Strategy::ThreadCentric: return apply_thread(b, threads, pre);
    case Strategy::WarpCooperative: return apply_warp(b, threads);
    case Strategy::BlockCooperative: return apply_block(b, threads);
  }
  throw std::runtime_error("unknown strategy");
}

std::vector<Edge> GpuDeltaGraph::logical_edges() const {
  const Impl& I = *p_;
  std::vector<uint32_t> tail(I.n, 0); std::vector<DeltaRec> pool(I.lay.pool_size());
  if (I.n) CUDA_CHECK(cudaMemcpy(tail.data(), I.d_tail.p, I.n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  if (!pool.empty()) CUDA_CHECK(cudaMemcpy(pool.data(), I.d_pool.p, pool.size() * sizeof(DeltaRec), cudaMemcpyDeviceToHost));
  for (uint32_t u = 0; u < I.n; ++u)   // invariant: device tail never exceeds the planned capacity
    if (tail[u] > I.lay.reserved()[u]) throw std::runtime_error("INTERNAL: device tail exceeds reserved capacity (buffer overflow)");
  return resolve_logical_edges(I.base, I.lay.offsets(), tail, pool);
}
CSR GpuDeltaGraph::compact() const { return build_csr(p_->n, logical_edges()); }

void GpuDeltaGraph::compact_in_place() {
  Impl& I = *p_;
  CSR nb = compact();                       // validated materialisation (throws on overflow invariant)
  I.base = std::move(nb); I.lay.reset(); I.d_pool.release(); I.next_seq = 0;
  I.upload_offsets();
  if (I.n) CUDA_CHECK(cudaMemset(I.d_tail.p, 0, size_t(I.n) * sizeof(uint32_t)));
}

// ---------------- BFS ----------------
__global__ void k_bfs_level(uint32_t n, const uint64_t* off, const uint32_t* adj, int32_t* dist, int level, int* changed) {
  const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n || dist[v] != level) return;
  for (uint64_t i = off[v]; i < off[v + 1]; ++i) {
    const uint32_t w = adj[i];
    if (atomicCAS(&dist[w], -1, level + 1) == -1) *changed = 1;
  }
}
std::vector<int32_t> gpu_bfs(const CSR& g, vid_t src, double* kernel_ms) {
  std::vector<int32_t> dist(g.n, -1);
  if (src >= g.n) return dist;
  uint64_t* d_off; uint32_t* d_adj = nullptr; int32_t* d_dist; int* d_ch;
  CUDA_CHECK(cudaMalloc(&d_off, (size_t(g.n) + 1) * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_adj, std::max<size_t>(g.adj.size(), 1) * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_dist, size_t(g.n) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ch, sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_off, g.offsets.data(), (size_t(g.n) + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
  if (!g.adj.empty()) CUDA_CHECK(cudaMemcpy(d_adj, g.adj.data(), g.adj.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  dist[src] = 0;
  CUDA_CHECK(cudaMemcpy(d_dist, dist.data(), size_t(g.n) * sizeof(int32_t), cudaMemcpyHostToDevice));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a);
  for (int level = 0;; ++level) {
    int zero = 0; CUDA_CHECK(cudaMemcpy(d_ch, &zero, sizeof(int), cudaMemcpyHostToDevice));
    k_bfs_level<<<(g.n + 255) / 256, 256>>>(g.n, d_off, d_adj, d_dist, level, d_ch);
    CUDA_CHECK(cudaGetLastError());
    int ch = 0; CUDA_CHECK(cudaMemcpy(&ch, d_ch, sizeof(int), cudaMemcpyDeviceToHost));
    if (!ch) break;
  }
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms = 0; cudaEventElapsedTime(&ms, a, b); if (kernel_ms) *kernel_ms = ms;
  CUDA_CHECK(cudaMemcpy(dist.data(), d_dist, size_t(g.n) * sizeof(int32_t), cudaMemcpyDeviceToHost));
  cudaFree(d_off); cudaFree(d_adj); cudaFree(d_dist); cudaFree(d_ch); cudaEventDestroy(a); cudaEventDestroy(b);
  return dist;
}
}  // namespace sw
