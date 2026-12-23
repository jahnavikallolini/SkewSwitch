#include "selector.hpp"
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
namespace sw {
const char* strategy_name(Strategy s) {
  switch (s) { case Strategy::ThreadCentric: return "thread"; case Strategy::WarpCooperative: return "warp";
               case Strategy::BlockCooperative: return "block"; }
  return "?";
}
SourceClass classify_source(uint64_t c, const Thresholds& t) {
  if (t.enable_block_kernel && c >= t.block_min_updates) return SourceClass::Hotspot;
  if (c >= t.warp_min_updates) return SourceClass::Moderate;
  return SourceClass::Cold;
}
Strategy select_batch_strategy(const BatchFeatures& f, const Thresholds& t) {
  if (f.batch_size == 0) return Strategy::ThreadCentric;  // nothing to do; cheapest path
  if (t.enable_block_kernel && f.contention_est >= t.batch_hotspot_contention) return Strategy::BlockCooperative;
  if (f.contention_est >= t.batch_moderate_contention) return Strategy::WarpCooperative;
  return Strategy::ThreadCentric;
}

void CostModel::phi(const BatchFeatures& f, double o[kF]) {
  auto lg = [](double x) { return std::log(std::max(x, 1.0)); };
  o[0] = 1.0; o[1] = lg(double(f.batch_size)); o[2] = lg(f.contention_est); o[3] = lg(double(f.max_per_source));
  o[4] = f.gini; o[5] = lg(double(f.distinct_sources)); o[6] = std::log1p(f.mean_base_degree);
}
double CostModel::predict_ms(Strategy s, const BatchFeatures& f) const {
  const int k = int(s);
  if (!valid[k]) return std::numeric_limits<double>::infinity();
  double p[kF]; phi(f, p); double z = 0; for (int i = 0; i < kF; ++i) z += w[k][i] * p[i];
  return std::exp(z);
}
Strategy CostModel::select(const BatchFeatures& f, bool allow_block) const {
  if (f.batch_size == 0) return Strategy::ThreadCentric;
  Strategy best = Strategy::ThreadCentric; double bt = predict_ms(best, f);
  for (Strategy s : {Strategy::WarpCooperative, Strategy::BlockCooperative}) {
    if (s == Strategy::BlockCooperative && !allow_block) continue;
    const double t = predict_ms(s, f);
    if (t < bt) { bt = t; best = s; }
  }
  return best;
}

static bool read_kv(const std::string& path, std::map<std::string, std::string>& kv, std::string* err) {
  std::ifstream in(path);
  if (!in) { if (err) *err = "cannot open " + path; return false; }
  std::string line;
  while (std::getline(in, line)) {
    auto h = line.find('#'); if (h != std::string::npos) line.resize(h);
    auto e = line.find('='); if (e == std::string::npos) continue;
    auto trim = [](std::string s) { size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r"); return a == std::string::npos ? std::string() : s.substr(a, b - a + 1); };
    kv[trim(line.substr(0, e))] = trim(line.substr(e + 1));
  }
  return true;
}
bool load_thresholds(const std::string& path, Thresholds& t, std::string* trained_on, std::string* err) {
  std::map<std::string, std::string> kv; if (!read_kv(path, kv, err)) return false;
  try {
    if (kv.count("warp_min_updates")) t.warp_min_updates = std::stoull(kv["warp_min_updates"]);
    if (kv.count("block_min_updates")) t.block_min_updates = std::stoull(kv["block_min_updates"]);
    if (kv.count("batch_moderate_contention")) t.batch_moderate_contention = std::stod(kv["batch_moderate_contention"]);
    if (kv.count("batch_hotspot_contention")) t.batch_hotspot_contention = std::stod(kv["batch_hotspot_contention"]);
    if (kv.count("enable_block_kernel")) t.enable_block_kernel = (kv["enable_block_kernel"] == "1" || kv["enable_block_kernel"] == "true");
  } catch (const std::exception&) { if (err) *err = "malformed value in " + path; return false; }
  if (trained_on) *trained_on = kv.count("trained_on") ? kv["trained_on"] : "";
  return true;
}
bool load_cost_model(const std::string& path, CostModel& m, std::string* trained_on, std::string* err) {
  std::map<std::string, std::string> kv; if (!read_kv(path, kv, err)) return false;
  const char* names[3] = {"w_thread", "w_warp", "w_block"};
  for (int k = 0; k < 3; ++k) {
    if (!kv.count(names[k])) continue;
    std::istringstream is(kv[names[k]]); int i = 0; double v;
    while (i < CostModel::kF && (is >> v)) m.w[k][i++] = v;
    if (i != CostModel::kF) { if (err) *err = std::string("need ") + std::to_string(CostModel::kF) + " weights for " + names[k]; return false; }
    m.valid[k] = true;
  }
  if (!(m.valid[0] || m.valid[1] || m.valid[2])) { if (err) *err = "no weights in " + path; return false; }
  if (trained_on) *trained_on = kv.count("trained_on") ? kv["trained_on"] : "";
  return true;
}
}  // namespace sw
