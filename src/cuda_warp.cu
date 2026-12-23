// Kernel B: warp-cooperative update. Mapping: warp w <-> source group g = w (+ stride).
// Input is the host-grouped batch (stable by source, via OpenMP group_by_source), so one warp
// OWNS every update of its source: no atomics are needed for slot allocation. The 32 lanes
// write consecutive log records (coalesced, order-preserving) in 32-wide chunks; a group larger
// than 32 is handled by looping, so any group size is correct (very large groups simply become
// load-imbalanced -- the motivation for the block kernel). Tail is read once and written once.
// Seq = seq_base + index in the grouped array: increasing within a source in original order.
#include "cuda_kernels.cuh"
namespace sw {
__global__ void k_warp_update(DeviceView g, const Update* __restrict__ ups, const uint32_t* __restrict__ gsrc,
                              const uint64_t* __restrict__ goff, size_t G, uint32_t seq_base) {
  const unsigned lane = threadIdx.x & 31u;
  const size_t warp0 = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const size_t nwarps = (size_t(gridDim.x) * blockDim.x) >> 5;
  for (size_t k = warp0; k < G; k += nwarps) {
    const uint64_t lo = goff[k], hi = goff[k + 1];
    const uint32_t src = gsrc[k];
    uint32_t t = 0;
    if (lane == 0) t = g.tail[src];
    t = __shfl_sync(0xffffffffu, t, 0);
    DeltaRec* seg = g.pool + g.seg_off[src] + t;
    for (uint64_t i = lo + lane; i < hi; i += 32) {
      const Update u = ups[i];
      seg[i - lo] = DeltaRec{u.dst, ((seq_base + uint32_t(i)) << 1) | (u.op == Op::Insert ? 1u : 0u)};
    }
    __syncwarp();
    if (lane == 0) g.tail[src] = t + uint32_t(hi - lo);
  }
}
void launch_warp_kernel(const DeviceView& v, const Update* d_sorted, const uint32_t* d_gsrc,
                        const uint64_t* d_goff, size_t G, uint32_t seq_base, cudaStream_t s) {
  if (G == 0) return;
  const int threads = 128;  // 4 warps/block
  size_t blocks = (G + 3) / 4;
  if (blocks > (1u << 20)) blocks = 1u << 20;  // grid-stride loop covers the rest
  k_warp_update<<<unsigned(blocks), threads, 0, s>>>(v, d_sorted, d_gsrc, d_goff, G, seq_base);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace sw
