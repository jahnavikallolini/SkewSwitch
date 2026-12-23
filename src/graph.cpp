#include "graph.hpp"
#include <algorithm>
#include <iterator>
namespace sw {

CSR build_csr(vid_t n, std::vector<Edge> edges) {
  edges.erase(std::remove_if(edges.begin(), edges.end(),
              [n](const Edge& e) { return e.first >= n || e.second >= n; }), edges.end());
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  CSR g; g.n = n; g.offsets.assign(size_t(n) + 1, 0);
  for (auto& e : edges) g.offsets[e.first + 1]++;
  for (vid_t i = 0; i < n; ++i) g.offsets[i + 1] += g.offsets[i];
  g.adj.resize(edges.size());
  for (size_t i = 0; i < edges.size(); ++i) g.adj[i] = edges[i].second;
  return g;
}

DeltaGraph::DeltaGraph(CSR base) : base_(std::move(base)), ins_(base_.n), del_(base_.n) {}

bool DeltaGraph::in_base(vid_t u, vid_t v) const {
  auto b = base_.adj.begin() + base_.offsets[u], e = base_.adj.begin() + base_.offsets[u + 1];
  return std::binary_search(b, e, v);
}
bool DeltaGraph::has_edge(vid_t u, vid_t v) const {
  if (u >= n() || v >= n()) return false;
  if (in_base(u, v)) return !std::binary_search(del_[u].begin(), del_[u].end(), v);
  return std::binary_search(ins_[u].begin(), ins_[u].end(), v);
}

static void sorted_insert(std::vector<vid_t>& a, vid_t v) {
  auto it = std::lower_bound(a.begin(), a.end(), v);
  if (it == a.end() || *it != v) a.insert(it, v);
}
static void sorted_erase(std::vector<vid_t>& a, vid_t v) {
  auto it = std::lower_bound(a.begin(), a.end(), v);
  if (it != a.end() && *it == v) a.erase(it);
}

void DeltaGraph::apply(const Update& up) {
  if (up.src >= n() || up.dst >= n()) return;
  const bool inb = in_base(up.src, up.dst);
  if (up.op == Op::Insert) {
    if (inb) sorted_erase(del_[up.src], up.dst);   // un-tombstone
    else     sorted_insert(ins_[up.src], up.dst);
  } else {
    if (inb) sorted_insert(del_[up.src], up.dst);  // tombstone
    else     sorted_erase(ins_[up.src], up.dst);
  }
}

std::vector<vid_t> DeltaGraph::neighbors(vid_t u) const {
  std::vector<vid_t> kept, out;
  auto b = base_.adj.begin() + base_.offsets[u], e = base_.adj.begin() + base_.offsets[u + 1];
  std::set_difference(b, e, del_[u].begin(), del_[u].end(), std::back_inserter(kept));
  std::merge(kept.begin(), kept.end(), ins_[u].begin(), ins_[u].end(), std::back_inserter(out));
  return out;
}
uint64_t DeltaGraph::num_edges() const {
  uint64_t m = base_.m();
  for (vid_t u = 0; u < n(); ++u) m = m + ins_[u].size() - del_[u].size();
  return m;
}
uint64_t DeltaGraph::delta_size() const {
  uint64_t s = 0;
  for (vid_t u = 0; u < n(); ++u) s += ins_[u].size() + del_[u].size();
  return s;
}
std::vector<Edge> DeltaGraph::edge_list() const {
  std::vector<Edge> out;
  for (vid_t u = 0; u < n(); ++u) for (vid_t v : neighbors(u)) out.emplace_back(u, v);
  return out;
}
CSR DeltaGraph::compact() const { return build_csr(n(), edge_list()); }

}  // namespace sw
