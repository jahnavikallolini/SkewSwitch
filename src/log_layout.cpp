#include "log_layout.hpp"
#include <algorithm>
#include <iterator>
#include <stdexcept>
namespace sw {

bool LogLayout::reserve(const std::vector<uint32_t>& cnt, uint64_t max_pool_records, std::vector<uint64_t>* old_offsets) {
  if (cnt.size() != n_) throw std::runtime_error("LogLayout::reserve: counts size mismatch");
  bool need = false;
  for (vid_t u = 0; u < n_ && !need; ++u) need = uint64_t(res_[u]) + cnt[u] > cap_[u];
  if (need) {
    std::vector<uint32_t> ncap(cap_); std::vector<uint64_t> noff(size_t(n_) + 1, 0);
    for (vid_t u = 0; u < n_; ++u) {
      const uint64_t want = uint64_t(res_[u]) + cnt[u];
      if (want > cap_[u]) {
        const uint64_t c = std::max<uint64_t>(8, 2 * want);
        if (c > 0x7fffffffULL) throw std::runtime_error("per-source delta segment would exceed 2^31 records: compaction required");
        ncap[u] = uint32_t(c);
      }
      noff[u + 1] = noff[u] + ncap[u];
    }
    if (noff[n_] > max_pool_records) throw std::runtime_error("delta pool would exceed memory limit: compaction required");
    if (old_offsets) *old_offsets = off_;
    off_.swap(noff); cap_.swap(ncap);
  }
  for (vid_t u = 0; u < n_; ++u) res_[u] += cnt[u];
  return need;
}
void LogLayout::reset() { std::fill(off_.begin(), off_.end(), 0); std::fill(cap_.begin(), cap_.end(), 0); std::fill(res_.begin(), res_.end(), 0); }

std::vector<Edge> resolve_logical_edges(const CSR& base, const std::vector<uint64_t>& off,
                                        const std::vector<uint32_t>& tail, const std::vector<DeltaRec>& pool) {
  std::vector<Edge> out;
  for (vid_t u = 0; u < base.n; ++u) {
    std::vector<DeltaRec> r;
    if (tail[u]) r.assign(pool.begin() + off[u], pool.begin() + off[u] + tail[u]);
    std::sort(r.begin(), r.end(), [](const DeltaRec& a, const DeltaRec& b) {
      return a.dst != b.dst ? a.dst < b.dst : (a.seq_op >> 1) < (b.seq_op >> 1); });
    std::vector<vid_t> ins, del;
    for (size_t i = 0; i < r.size(); ++i)
      if (i + 1 == r.size() || r[i + 1].dst != r[i].dst) ((r[i].seq_op & 1u) ? ins : del).push_back(r[i].dst);
    std::vector<vid_t> kept, row;
    auto b0 = base.adj.begin() + base.offsets[u], b1 = base.adj.begin() + base.offsets[u + 1];
    std::set_difference(b0, b1, del.begin(), del.end(), std::back_inserter(kept));
    std::merge(kept.begin(), kept.end(), ins.begin(), ins.end(), std::back_inserter(row));
    row.erase(std::unique(row.begin(), row.end()), row.end());
    for (vid_t v : row) out.emplace_back(u, v);
  }
  return out;
}
}  // namespace sw
