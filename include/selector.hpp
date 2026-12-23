// Rule-based selector (proposal Sec. 6). Thresholds are DATA, not constants baked into logic:
// Thresholds::defaults() are UNCALIBRATED placeholders; calibrated values are produced by
// scripts/calibrate_thresholds.py from calibration-split benchmark CSVs on a Colab GPU.
#pragma once
#include <string>
#include "skew_detector.hpp"
namespace sw {

enum class Strategy : uint8_t { ThreadCentric = 0, WarpCooperative = 1, BlockCooperative = 2 };
const char* strategy_name(Strategy s);
enum class SourceClass : uint8_t { Cold = 0, Moderate = 1, Hotspot = 2 };

struct Thresholds {
  uint64_t warp_min_updates = 8;     // c_s >= this -> moderately contended
  uint64_t block_min_updates = 1024; // c_s >= this -> hotspot
  double   batch_moderate_contention = 4.0;   // batch-level: contention_est >= -> prefer warp
  double   batch_hotspot_contention = 256.0;  // batch-level: contention_est >= -> prefer block
  bool     enable_block_kernel = false;       // false in the 40-mark scope (only A and B)
  static Thresholds defaults() { return Thresholds{}; }
};

// Per-source classification (used by hybrid decomposition).
SourceClass classify_source(uint64_t updates_for_source, const Thresholds& t);
// Single-kernel-per-batch selection (baseline 6 / fixed-threshold baseline 7).
Strategy select_batch_strategy(const BatchFeatures& f, const Thresholds& t);

// ---- Cost-model selector (proposal Sec. 6B): T_hat_k = exp(w_k . phi(features)), one linear model per kernel
// in log-time space, fitted offline by scripts/calibrate.py on TRAINING-split data only. ----
struct CostModel {
  static constexpr int kF = 7;
  double w[3][kF] = {};            // index = Strategy value
  bool valid[3] = {false, false, false};
  // phi = [1, ln B, ln contention_est, ln max_per_source, gini, ln distinct_sources, ln(1+mean_base_degree)]
  static void phi(const BatchFeatures& f, double out[kF]);
  double predict_ms(Strategy s, const BatchFeatures& f) const;       // +inf if the model for s is missing
  Strategy select(const BatchFeatures& f, bool allow_block) const;   // argmin predicted time; empty batch -> thread
};
// key = value config files (# comments). Return false and set *err on any problem.
bool load_thresholds(const std::string& path, Thresholds& t, std::string* trained_on, std::string* err);
bool load_cost_model(const std::string& path, CostModel& m, std::string* trained_on, std::string* err);
}  // namespace sw
