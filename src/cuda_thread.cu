// Kernel A: thread-centric update. Mapping: global thread i <-> batch update i.
// Memory: coalesced read of Update[i]; scattered 8-byte log write at pool[seg_off[src]+slot].
// Slot allocation: atomicAdd on tail[src] -- all updates to one source serialize on ONE counter
// (this is the contention that hotspot batches expose). Order among same-source updates is
// arbitrary; correctness comes from the per-record seq (last-seq-wins at resolution time).
#include "cuda_kernels.cuh"
namespace sw {
__global__ void k_thread_update(DeviceView g, const Update* __restrict__ ups, size_t B, uint32_t seq_base) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= B) return;
  const Update u = ups[i];
  if (u.src >= g.n || u.dst >= g.n) return;
  const uint32_t slot = atomicAdd(&g.tail[u.src], 1u);
  g.pool[g.seg_off[u.src] + slot] = DeltaRec{u.dst, ((seq_base + uint32_t(i)) << 1) | (u.op == Op::Insert ? 1u : 0u)};
}
void launch_thread_kernel(const DeviceView& v, const Update* d_ups, size_t B, uint32_t seq_base, cudaStream_t s) {
  if (B == 0) return;
  const int threads = 256;
  const size_t blocks = (B + threads - 1) / threads;
  k_thread_update<<<unsigned(blocks), threads, 0, s>>>(v, d_ups, B, seq_base);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace sw
