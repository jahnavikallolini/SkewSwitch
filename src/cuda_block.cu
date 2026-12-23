// Kernel C: block-cooperative hotspot update.
// Work item = one chunk of <=1024 consecutive updates of ONE hot source (a "hotspot partition");
// a hotspot with 1M updates becomes ~1000 work items spread over many blocks, so one hot vertex no
// longer pins one warp/SM. Per work item (256 threads, 4 updates per thread):
//   1. build a shared-memory open-addressing table keyed by dst; atomicMax(vals, j+1) keeps the LAST
//      update (highest position) per dst -> shared-memory aggregation of same-edge updates;
//   2. each thread flags the updates that are the winner for their dst and counts them;
//   3. block-wide exclusive scan of the counts -> contiguous slots, preserving chunk order;
//   4. ONE global atomicAdd(tail[src], kept) per chunk reserves the slot range (instead of one atomic per update);
//   5. kept records are written with seq = seq_base + position in the grouped array.
// SAFETY of aggregation: all updates of a chunk share src; two updates of the same (src,dst) in a chunk
// have increasing seq (grouped array is stable), and under "last operation wins" only the highest-seq
// record can influence the logical state, so dropping the earlier ones is semantics-preserving.
// Groups larger than one chunk are handled by multiple work items (multi-stage); chunks of the same
// source may interleave arbitrarily because resolution orders by seq, not by slot.
// Table capacity 2048 >= 2 * chunk size, so open addressing always terminates.
#include "cuda_kernels.cuh"
namespace sw {
namespace {
constexpr int kThreads = 256, kPerThread = 4, kTable = 2048;
constexpr uint32_t kEmpty = 0xffffffffu;
__device__ __forceinline__ uint32_t slot_of(uint32_t dst) { return (dst * 2654435761u) >> (32 - 11); }
}  // namespace

__global__ void k_block_update(DeviceView g, const Update* __restrict__ ups, const uint32_t* __restrict__ gsrc,
                               const uint64_t* __restrict__ goff, const uint64_t* __restrict__ cpre, size_t G, uint32_t seq_base) {
  static_assert(kThreads * kPerThread == kBlockChunk, "chunk size must match thread layout");
  __shared__ uint32_t keys[kTable], vals[kTable], scan[kThreads];
  __shared__ uint32_t s_group, s_base;
  const uint64_t total = cpre[G];
  for (uint64_t item = blockIdx.x; item < total; item += gridDim.x) {
    if (threadIdx.x == 0) {   // group of this work item: largest k with cpre[k] <= item
      size_t lo = 0, hi = G;
      while (hi - lo > 1) { const size_t mid = (lo + hi) >> 1; if (cpre[mid] <= item) lo = mid; else hi = mid; }
      s_group = uint32_t(lo);
    }
    __syncthreads();
    const size_t k = s_group;
    const uint64_t begin = goff[k] + (item - cpre[k]) * kBlockChunk;
    const uint64_t end = min(goff[k + 1], begin + uint64_t(kBlockChunk));
    const uint32_t cnt = uint32_t(end - begin), src = gsrc[k];
    for (int i = threadIdx.x; i < kTable; i += kThreads) { keys[i] = kEmpty; vals[i] = 0; }
    __syncthreads();
    for (uint32_t j = threadIdx.x; j < cnt; j += kThreads) {
      const uint32_t dst = ups[begin + j].dst; uint32_t s = slot_of(dst);
      for (;;) {
        const uint32_t old = atomicCAS(&keys[s], kEmpty, dst);
        if (old == kEmpty || old == dst) { atomicMax(&vals[s], j + 1); break; }
        s = (s + 1) & (kTable - 1);
      }
    }
    __syncthreads();
    uint32_t keep_mask = 0, lc = 0;
    for (int q = 0; q < kPerThread; ++q) {
      const uint32_t j = threadIdx.x * kPerThread + q;
      if (j >= cnt) break;
      const uint32_t dst = ups[begin + j].dst; uint32_t s = slot_of(dst);
      while (keys[s] != dst) s = (s + 1) & (kTable - 1);
      if (vals[s] == j + 1) { keep_mask |= 1u << q; ++lc; }
    }
    scan[threadIdx.x] = lc; __syncthreads();
    for (int d = 1; d < kThreads; d <<= 1) {   // inclusive Hillis-Steele scan
      const uint32_t add = (int(threadIdx.x) >= d) ? scan[threadIdx.x - d] : 0u;
      __syncthreads(); scan[threadIdx.x] += add; __syncthreads();
    }
    const uint32_t excl = scan[threadIdx.x] - lc, kept = scan[kThreads - 1];
    if (threadIdx.x == 0) s_base = atomicAdd(&g.tail[src], kept);
    __syncthreads();
    uint32_t pos = s_base + excl;
    DeltaRec* seg = g.pool + g.seg_off[src];
    for (int q = 0; q < kPerThread; ++q) {
      if (!(keep_mask & (1u << q))) continue;
      const uint64_t idx = begin + threadIdx.x * kPerThread + q;
      const Update u = ups[idx];
      seg[pos++] = make_rec(u.dst, seq_base + uint32_t(idx), u.op);
    }
    __syncthreads();   // shared tables are reused by the next work item
  }
}
void launch_block_kernel(const DeviceView& v, const Update* d_sorted, const uint32_t* d_gsrc, const uint64_t* d_goff,
                         const uint64_t* d_cprefix, size_t G, uint32_t seq_base, cudaStream_t s) {
  if (G == 0) return;
  k_block_update<<<4096, kThreads, 0, s>>>(v, d_sorted, d_gsrc, d_goff, d_cprefix, G, seq_base);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace sw
