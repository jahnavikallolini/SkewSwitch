// Verifies the C++ loaders accept config files produced by scripts/calibrate.py: test_cfg_compat <thresholds.cfg> <cost_model.cfg>
#include <cmath>
#include "check.hpp"
#include "selector.hpp"
using namespace sw;
int main(int argc, char** argv) {
  if (argc < 3) { std::puts("usage: test_cfg_compat thresholds.cfg cost_model.cfg"); return 2; }
  Thresholds t; CostModel m; std::string tr, err;
  CHECK(load_thresholds(argv[1], t, &tr, &err), err.c_str()); CHECK(tr == "train", "thresholds stamped trained_on=train");
  CHECK(t.warp_min_updates >= 1 && t.block_min_updates > t.warp_min_updates && t.enable_block_kernel, "threshold values sane");
  CHECK(load_cost_model(argv[2], m, &tr, &err), err.c_str()); CHECK(tr == "train", "cost model stamped trained_on=train");
  CHECK(m.valid[0] && m.valid[1] && m.valid[2], "all three kernel models present");
  BatchFeatures f; f.batch_size = 100000; f.distinct_sources = 50000; f.max_per_source = 3; f.contention_est = 1.0; f.mean_base_degree = 8;
  for (int k = 0; k < 3; ++k) CHECK(std::isfinite(m.predict_ms(Strategy(k), f)) && m.predict_ms(Strategy(k), f) > 0, "finite positive prediction");
  std::printf("RESULT: %d passed, %d failed\n", g_pass, g_fail); return g_fail ? 1 : 0;
}
