#include <queue>
#include "bfs.hpp"
namespace sw {
std::vector<int32_t> bfs_logical(const DeltaGraph& g, vid_t s) {
  std::vector<int32_t> d(g.n(), -1);
  if (s >= g.n()) return d;
  std::queue<vid_t> q; d[s] = 0; q.push(s);
  while (!q.empty()) {
    vid_t u = q.front(); q.pop();
    for (vid_t v : g.neighbors(u)) if (d[v] < 0) { d[v] = d[u] + 1; q.push(v); }
  }
  return d;
}
std::vector<int32_t> bfs_csr(const CSR& g, vid_t s) {
  std::vector<int32_t> d(g.n, -1);
  if (s >= g.n) return d;
  std::queue<vid_t> q; d[s] = 0; q.push(s);
  while (!q.empty()) {
    vid_t u = q.front(); q.pop();
    for (uint64_t i = g.offsets[u]; i < g.offsets[u + 1]; ++i)
      if (d[g.adj[i]] < 0) { d[g.adj[i]] = d[u] + 1; q.push(g.adj[i]); }
  }
  return d;
}
}  // namespace sw
