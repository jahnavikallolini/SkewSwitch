#include <omp.h>
#include <algorithm>
#include <cmath>
#include <random>
#include "generator.hpp"
namespace sw {

const char* workload_name(Workload w) {
  switch (w) { case Workload::Uniform: return "uniform"; case Workload::Hotspot: return "hotspot";
               case Workload::PowerLaw: return "powerlaw"; case Workload::Mixed: return "mixed";
               case Workload::Moving: return "moving"; case Workload::Burst: return "burst"; case Workload::Alternating: return "alternating";
               case Workload::Community: return "community"; }
  return "?";
}
static uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL; return x ^ (x >> 31);
}
static constexpr size_t kChunk = 4096;

std::vector<Edge> generate_random_edges(vid_t n, uint64_t m, uint64_t seed, int threads) {
  std::vector<Edge> e(m);
  if (n == 0) { e.clear(); return e; }
  const long chunks = long((m + kChunk - 1) / kChunk);
  #pragma omp parallel for num_threads(std::max(1, threads)) schedule(static)
  for (long c = 0; c < chunks; ++c) {
    std::mt19937_64 rng(splitmix(seed ^ splitmix(uint64_t(c))));
    for (uint64_t i = c * kChunk; i < std::min<uint64_t>(m, (c + 1) * kChunk); ++i)
      e[i] = {vid_t(rng() % n), vid_t(rng() % n)};
  }
  return e;
}

Batch generate_batch(vid_t n, size_t B, const WorkloadSpec& s, uint64_t seed,
                     const CSR* base, int threads) {
  Batch out(B);
  if (n == 0) { out.clear(); return out; }
  // Hot sources: deterministic spread of vertices derived from the seed.
  const uint32_t H = std::max<uint32_t>(1, std::min<uint32_t>(s.num_hot, n));
  std::vector<vid_t> hot(H);
  const uint64_t h0 = splitmix(seed ^ 0xABCDEF);
  // Moving uses a fine stride so that successive batches' hot sets (shifted by H positions) stay disjoint for ~64 batches.
  const uint64_t stride = (s.kind == Workload::Moving) ? std::max<uint64_t>(1, n / (uint64_t(H) * 64)) : std::max<uint64_t>(1, n / H);
  const uint64_t shift = (s.kind == Workload::Moving) ? uint64_t(s.batch_index) * H : 0;
  for (uint32_t i = 0; i < H; ++i) hot[i] = vid_t((h0 + (i + shift) * stride) % n);
  const uint32_t csize = std::min<uint32_t>(n, s.community_size ? s.community_size : std::max<uint32_t>(1, n / 100));
  const vid_t c0 = vid_t(splitmix(seed ^ 0xC0FFEE) % (uint64_t(n) - csize + 1));
  // Zipf CDF over source ranks (PowerLaw); rank -> vertex via fixed hash.
  std::vector<double> cdf;
  if (s.kind == Workload::PowerLaw) {
    cdf.resize(n); double acc = 0;
    for (vid_t r = 0; r < n; ++r) { acc += 1.0 / std::pow(double(r) + 1.0, s.zipf_s); cdf[r] = acc; }
    for (auto& c : cdf) c /= acc;
  }
  size_t uniform_end = 0;   // updates with index < uniform_end form the uniform region
  switch (s.kind) {
    case Workload::Uniform: uniform_end = B; break;
    case Workload::Mixed: uniform_end = size_t(double(B) * (1.0 - s.mixed_hot_share)); break;
    case Workload::Burst: uniform_end = (s.batch_index % std::max<uint32_t>(1, s.burst_period) == std::max<uint32_t>(1, s.burst_period) - 1) ? 0 : B; break;
    case Workload::Alternating: uniform_end = (s.batch_index % 2 == 1) ? 0 : B; break;
    default: uniform_end = 0; break;   // Hotspot, PowerLaw, Moving, Community: no uniform region
  }
  const long chunks = long((B + kChunk - 1) / kChunk);
  #pragma omp parallel for num_threads(std::max(1, threads)) schedule(static)
  for (long c = 0; c < chunks; ++c) {
    std::mt19937_64 rng(splitmix(seed ^ splitmix(uint64_t(c) + 0x5151)));
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (size_t i = c * kChunk; i < std::min(B, size_t(c + 1) * kChunk); ++i) {
      vid_t src; bool in_comm = false;
      bool uniform_region = (i < uniform_end);
      if (s.kind == Workload::PowerLaw) {
        size_t r = std::lower_bound(cdf.begin(), cdf.end(), U(rng)) - cdf.begin();
        if (r >= n) r = n - 1;
        src = vid_t((uint64_t(r) * 2654435761ULL) % n);
      } else if (uniform_region) {
        src = vid_t(rng() % n);
      } else if (s.kind == Workload::Community) {
        src = (U(rng) < s.hot_fraction) ? vid_t(c0 + rng() % csize) : vid_t(rng() % n);
        in_comm = (src >= c0 && src < c0 + csize);
      } else {  // hotspot region
        src = (U(rng) < s.hot_fraction) ? hot[rng() % H] : vid_t(rng() % n);
      }
      const bool ins = U(rng) < s.insert_fraction;
      vid_t dst = (s.kind == Workload::Community && in_comm && U(rng) < s.community_dst) ? vid_t(c0 + rng() % csize) : vid_t(rng() % n);
      if (!ins && base && U(rng) < s.delete_existing) {
        uint64_t b0 = base->offsets[src], b1 = base->offsets[src + 1];
        if (b1 > b0) dst = base->adj[b0 + rng() % (b1 - b0)];
      }
      out[i] = Update{src, dst, ins ? Op::Insert : Op::Delete};
    }
  }
  return out;
}

}  // namespace sw
