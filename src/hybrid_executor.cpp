#include "hybrid.hpp"
#include <omp.h>
#include <algorithm>
namespace sw {

PartitionedBatch partition_batch(const Batch& b, vid_t n, const std::vector<uint32_t>& cnt, const Thresholds& t, int threads) {
  PartitionedBatch out;
  const int T = std::max(1, threads); const size_t B = b.size();
  if (B == 0 || n == 0) return out;
  auto cls = [&](const Update& u) -> int {  // -1 = invalid
    if (u.src >= n || u.dst >= n) return -1;
    return int(classify_source(cnt[u.src], t));
  };
  std::vector<uint64_t> c(size_t(T) * 3, 0);
  auto lo = [&](int k) { return B * size_t(k) / T; };
  #pragma omp parallel num_threads(T)
  {
    const int k = omp_get_thread_num();
    for (size_t i = lo(k); i < lo(k + 1); ++i) { int q = cls(b[i]); if (q >= 0) c[size_t(k) * 3 + q]++; }
  }
  std::vector<uint64_t> pos(size_t(T) * 3, 0), tot(3, 0);
  for (int q = 0; q < 3; ++q) for (int k = 0; k < T; ++k) { pos[size_t(k) * 3 + q] = tot[q]; tot[q] += c[size_t(k) * 3 + q]; }
  out.cold.resize(tot[0]); out.warm.resize(tot[1]); out.hot.resize(tot[2]);
  Batch* dst[3] = {&out.cold, &out.warm, &out.hot};
  #pragma omp parallel num_threads(T)
  {
    const int k = omp_get_thread_num();
    for (size_t i = lo(k); i < lo(k + 1); ++i) { int q = cls(b[i]); if (q >= 0) (*dst[q])[pos[size_t(k) * 3 + q]++] = b[i]; }
  }
  return out;
}

std::vector<uint64_t> chunk_prefix(const GroupedBatch& gb, uint32_t chunk) {
  std::vector<uint64_t> p(gb.num_groups() + 1, 0);
  for (size_t g = 0; g < gb.num_groups(); ++g) p[g + 1] = p[g] + (gb.offsets[g + 1] - gb.offsets[g] + chunk - 1) / chunk;
  return p;
}
}  // namespace sw
