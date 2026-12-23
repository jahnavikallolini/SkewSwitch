#include <omp.h>
#include <algorithm>
#include "updaters.hpp"
namespace sw {

GroupedBatch group_by_source(const Batch& b, vid_t n, int threads) {
  GroupedBatch out;
  const int T = std::max(1, threads);
  const size_t B = b.size();
  if (B == 0 || n == 0) { out.offsets.assign(1, 0); return out; }
  std::vector<uint64_t> pos(size_t(T) * n, 0);  // pos[t*n + s]: count, then start offset
  auto lo = [&](int t) { return B * size_t(t) / T; };
  // 1) per-thread histograms over contiguous chunks
  #pragma omp parallel num_threads(T)
  {
    int t = omp_get_thread_num();
    for (size_t i = lo(t); i < lo(t + 1); ++i)
      if (b[i].src < n && b[i].dst < n) pos[size_t(t) * n + b[i].src]++;
  }
  // 2) prefix over (source, thread) -> stable start offsets (sequential, O(n*T))
  uint64_t run = 0;
  for (vid_t s = 0; s < n; ++s)
    for (int t = 0; t < T; ++t) { uint64_t c = pos[size_t(t) * n + s]; pos[size_t(t) * n + s] = run; run += c; }
  out.sorted.resize(run);
  // 3) stable parallel scatter
  #pragma omp parallel num_threads(T)
  {
    int t = omp_get_thread_num();
    for (size_t i = lo(t); i < lo(t + 1); ++i)
      if (b[i].src < n && b[i].dst < n) out.sorted[pos[size_t(t) * n + b[i].src]++] = b[i];
  }
  // 4) group boundaries
  out.offsets.push_back(0);
  for (size_t i = 0; i < out.sorted.size(); ++i) {
    if (i == 0 || out.sorted[i].src != out.sorted[i - 1].src) {
      if (i) out.offsets.push_back(i);
      out.src_ids.push_back(out.sorted[i].src);
    }
  }
  out.offsets.push_back(out.sorted.size());
  if (out.sorted.empty()) out.offsets.assign(1, 0);
  return out;
}

void apply_openmp(DeltaGraph& g, const Batch& b, int threads) {
  GroupedBatch gb = group_by_source(b, g.n(), threads);
  const long G = long(gb.num_groups());
  // Each group owns one source's delta vectors -> no locks/atomics; dynamic schedule
  // balances heavy (hotspot) groups against light ones.
  #pragma omp parallel for num_threads(std::max(1, threads)) schedule(dynamic, 16)
  for (long k = 0; k < G; ++k)
    for (uint64_t i = gb.offsets[k]; i < gb.offsets[k + 1]; ++i) g.apply(gb.sorted[i]);
}

}  // namespace sw

namespace sw {
std::vector<uint32_t> count_by_source(const Batch& b, vid_t n, int threads) {
  const int T = std::max(1, threads);
  std::vector<uint32_t> total(n, 0);
  if (b.empty() || n == 0) return total;
  std::vector<uint32_t> local(size_t(T) * n, 0);
  #pragma omp parallel num_threads(T)
  {
    const int t = omp_get_thread_num();
    for (size_t i = b.size() * size_t(t) / T; i < b.size() * size_t(t + 1) / T; ++i)
      if (b[i].src < n && b[i].dst < n) local[size_t(t) * n + b[i].src]++;
  }
  #pragma omp parallel for num_threads(T) schedule(static)
  for (long s = 0; s < long(n); ++s) { uint32_t c = 0; for (int t = 0; t < T; ++t) c += local[size_t(t) * n + s]; total[s] = c; }
  return total;
}
}  // namespace sw
