// Device-side declarations shared by the .cu files. Included only from CUDA translation units.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "gpu_graph.hpp"
#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
  throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
namespace sw {
struct DeviceView {            // what update kernels see
  uint32_t n;
  const uint64_t* seg_off;     // size n: start of each source's log segment in `pool`
  uint32_t* tail;              // size n: records used per source
  DeltaRec* pool;
};
// Kernel A: one thread per raw update (invalid updates skipped in-kernel).
void launch_thread_kernel(const DeviceView& v, const Update* d_ups, size_t B, uint32_t seq_base, cudaStream_t s);
// Kernel B: one warp per source group; input is the host-grouped (stable) batch.
void launch_warp_kernel(const DeviceView& v, const Update* d_sorted, const uint32_t* d_gsrc,
                        const uint64_t* d_goff, size_t G, uint32_t seq_base, cudaStream_t s);
// Kernel C: block per 1024-update chunk of a hotspot source group; shared-memory same-edge aggregation.
void launch_block_kernel(const DeviceView& v, const Update* d_sorted, const uint32_t* d_gsrc, const uint64_t* d_goff,
                         const uint64_t* d_cprefix, size_t G, uint32_t seq_base, cudaStream_t s);
}  // namespace sw
