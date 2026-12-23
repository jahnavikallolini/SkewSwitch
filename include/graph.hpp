// SkewSwitch: CSR base graph + per-source delta buffers.
// Convention: DIRECTED simple graph (edge identity = (src,dst)); self-loops allowed.
// Logical graph: E = (E_base U E_ins) \ E_del, where
//   ins[u] = inserted edges NOT in base, del[u] = tombstoned edges that ARE in base.
// Invariants: ins[u], del[u] sorted and duplicate-free; ins[u] disjoint from base row u;
//             del[u] is a subset of base row u.
// Updates to different sources touch disjoint vectors -> safe to apply concurrently.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "update.hpp"
namespace sw {

struct CSR {
  vid_t n = 0;
  std::vector<uint64_t> offsets;  // size n+1
  std::vector<vid_t> adj;         // sorted within each row, duplicate-free
  uint64_t m() const { return offsets.empty() ? 0 : offsets.back(); }
};

// Sorts, removes duplicate edges, drops edges with an endpoint >= n.
CSR build_csr(vid_t n, std::vector<Edge> edges);

class DeltaGraph {
 public:
  explicit DeltaGraph(CSR base);
  vid_t n() const { return base_.n; }
  const CSR& base() const { return base_; }
  bool in_base(vid_t u, vid_t v) const;
  bool has_edge(vid_t u, vid_t v) const;        // logical membership
  // Idempotent (INS of present edge / DEL of absent edge = no-op); out-of-range ignored.
  // Thread-safe across DISTINCT src values only.
  void apply(const Update& u);
  uint64_t num_edges() const;                   // logical edge count
  uint64_t delta_size() const;                  // total |ins|+|del|
  std::vector<vid_t> neighbors(vid_t u) const;  // logical, sorted
  std::vector<Edge> edge_list() const;          // logical, sorted
  CSR compact() const;                          // fold deltas into a fresh CSR (explicit only)
  const std::vector<vid_t>& ins(vid_t u) const { return ins_[u]; }
  const std::vector<vid_t>& del(vid_t u) const { return del_[u]; }
 private:
  CSR base_;
  std::vector<std::vector<vid_t>> ins_, del_;
};

}  // namespace sw
