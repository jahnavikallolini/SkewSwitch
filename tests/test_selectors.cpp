#include <cmath>
#include "check.hpp"
#include "selector.hpp"
using namespace sw;
int main() {
  Thresholds t = Thresholds::defaults();
  std::puts("[rule-based selector]");
  BatchFeatures f;
  CHECK(select_batch_strategy(f, t) == Strategy::ThreadCentric, "empty batch -> thread (no-op path)");
  f.batch_size = 1000; f.contention_est = 1.0;
  CHECK(select_batch_strategy(f, t) == Strategy::ThreadCentric, "uniform -> thread");
  f.contention_est = t.batch_moderate_contention;
  CHECK(select_batch_strategy(f, t) == Strategy::WarpCooperative, "moderate boundary inclusive -> warp");
  f.contention_est = 1e6;
  CHECK(select_batch_strategy(f, t) == Strategy::WarpCooperative, "block disabled (40-mark scope): hotspot -> warp");
  t.enable_block_kernel = true;
  CHECK(select_batch_strategy(f, t) == Strategy::BlockCooperative, "block enabled: hotspot -> block");
  CHECK(classify_source(0, t) == SourceClass::Cold && classify_source(t.warp_min_updates - 1, t) == SourceClass::Cold, "cold below warp threshold");
  CHECK(classify_source(t.warp_min_updates, t) == SourceClass::Moderate && classify_source(t.block_min_updates - 1, t) == SourceClass::Moderate, "moderate band");
  CHECK(classify_source(t.block_min_updates, t) == SourceClass::Hotspot, "hotspot at block threshold");
  t.enable_block_kernel = false;
  CHECK(classify_source(1u << 30, t) == SourceClass::Moderate, "block disabled: hotspot sources fall back to moderate");
  std::printf("\nRESULT: %d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
