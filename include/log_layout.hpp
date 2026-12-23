// Host-side (pure C++, unit-testable without a GPU) logic for the per-source delta log:
// record format, capacity planning with geometric growth, and logical-state resolution.
// gpu_graph.cu uses exactly this code, so the GPU path and the CPU tests cannot diverge.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "graph.hpp"
namespace sw {

struct DeltaRec { uint32_t dst; uint32_t seq_op; };   // seq_op = (seq << 1) | (op == Insert)
#ifdef __CUDACC__
#define SW_HD __host__ __device__
#else
#define SW_HD
#endif
SW_HD inline DeltaRec make_rec(vid_t dst, uint32_t seq, Op op) { return DeltaRec{dst, (seq << 1) | (op == Op::Insert ? 1u : 0u)}; }
constexpr uint64_t kMaxSeq = (1ull << 31);             // seq must stay < 2^31 (31 bits in seq_op)

class LogLayout {
 public:
  explicit LogLayout(vid_t n) : n_(n), off_(size_t(n) + 1, 0), cap_(n, 0), res_(n, 0) {}
  vid_t n() const { return n_; }
  const std::vector<uint64_t>& offsets() const { return off_; }   // size n+1 (segment u = [off[u], off[u]+cap[u]))
  const std::vector<uint32_t>& capacity() const { return cap_; }
  // reserved[u] = UPPER BOUND on records in segment u (kernels may append fewer, e.g. Kernel C dedup).
  const std::vector<uint32_t>& reserved() const { return res_; }
  uint64_t pool_size() const { return off_[n_]; }
  // Guarantee reserved[u]+cnt[u] <= capacity[u] for every u and then COMMIT the reservation
  // (reserved += cnt). If some segment overflows, a new layout (capacity = max(8, 2*need) for
  // overflowing sources, unchanged otherwise) is adopted, `*old_offsets` receives the previous
  // offsets (caller moves the first tail[u] records of each segment), and true is returned.
  // Throws std::runtime_error (state unchanged) if a segment would exceed 2^31 records or the
  // new pool would exceed max_pool_records.
  bool reserve(const std::vector<uint32_t>& cnt, uint64_t max_pool_records, std::vector<uint64_t>* old_offsets);
  void reset();   // forget everything (used after compaction)
 private:
  vid_t n_; std::vector<uint64_t> off_; std::vector<uint32_t> cap_, res_;
};

// Logical edge set = per edge, the record with the largest seq decides (Insert => present,
// Delete => absent); no record => membership in `base`. tail[u] = valid records in segment u.
std::vector<Edge> resolve_logical_edges(const CSR& base, const std::vector<uint64_t>& off,
                                        const std::vector<uint32_t>& tail, const std::vector<DeltaRec>& pool);
}  // namespace sw
