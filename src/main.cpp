// SkewSwitch driver.  Commands:
//   info    environment + GPU diagnostics (works without a GPU)
//   test    GPU correctness: Kernels A/B/C, rule-based, cost-model, hybrid, compaction vs independent CPU reference
//   bench   per-batch timing CSV.  --grid train|eval|custom   (train/eval use DISJOINT parameters, seeds and base graph)
// GPU commands refuse to run (exit code 3) when no CUDA device is usable; nothing is emulated.
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <thread>
#include "bfs.hpp"
#include "generator.hpp"
#include "gpu_graph.hpp"
#include "selector.hpp"
#include "updaters.hpp"
using namespace sw;
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Opts {
  std::string cmd = "info", out = "results/raw/bench.csv", grid = "custom", thr_path, model_path;
  uint32_t n = 100000; uint64_t m = 800000; std::vector<size_t> batches{10000, 100000, 1000000};
  int reps = 3, nbatches = 4, threads = omp_get_max_threads(), cpu = 1, sweep = 0, quick = 0; uint64_t seed = 12345, graph_seed = 1;
  uint32_t hot = 4; double hot_fraction = 0.9, insf = 1.0, zipf = 1.2;
};
static std::vector<size_t> parse_list(const std::string& s) { std::vector<size_t> v; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) v.push_back(std::stoull(t)); return v; }
static Opts parse(int argc, char** argv) {
  Opts o; if (argc > 1) o.cmd = argv[1];
  for (int i = 2; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--out") o.out = v; else if (k == "--n") o.n = std::stoul(v); else if (k == "--m") o.m = std::stoull(v);
    else if (k == "--batches") o.batches = parse_list(v); else if (k == "--reps") o.reps = std::stoi(v);
    else if (k == "--nbatches") o.nbatches = std::stoi(v); else if (k == "--threads") o.threads = std::stoi(v);
    else if (k == "--seed") o.seed = std::stoull(v); else if (k == "--hot") o.hot = std::stoul(v);
    else if (k == "--hotfrac") o.hot_fraction = std::stod(v); else if (k == "--insf") o.insf = std::stod(v);
    else if (k == "--grid") o.grid = v; else if (k == "--thresholds") o.thr_path = v; else if (k == "--model") o.model_path = v;
    else if (k == "--cpu") o.cpu = std::stoi(v); else if (k == "--sweep") o.sweep = std::stoi(v); else if (k == "--graph-seed") o.graph_seed = std::stoull(v);
    else if (k == "--zipf") o.zipf = std::stod(v); else if (k == "--quick") o.quick = std::stoi(v);
    else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); std::exit(2); }
  }
  return o;
}
static std::string cpu_model() {
  std::ifstream f("/proc/cpuinfo"); std::string l;
  while (std::getline(f, l)) if (l.rfind("model name", 0) == 0) { auto c = l.find(':'); return c == std::string::npos ? l : l.substr(c + 2); }
  return "unknown";
}
static std::string env_string(const GpuInfo& g, int threads) {
  std::ostringstream s;
  s << "cpu: " << cpu_model() << " | hardware_concurrency=" << std::thread::hardware_concurrency() << "\n";
  s << "compiler g++ " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__ << " C++" << __cplusplus << " OpenMP " << _OPENMP << "\n"
    << "omp threads max=" << omp_get_max_threads() << " using=" << threads << "\n";
  if (!g.available) s << "GPU: NOT AVAILABLE (" << g.error << ")\n";
  else s << "GPU: " << g.name << " | cc " << g.cc_major << "." << g.cc_minor << " | " << (g.mem_bytes >> 20) << " MiB | " << g.sm_count << " SMs | CUDA runtime " << g.runtime_ver << " | driver " << g.driver_ver << "\n";
  return s.str();
}

// ---------- GPU correctness ----------
static int run_test(const Opts& o, const GpuInfo& gi) {
  if (!gi.available) { std::puts("SKIP: no usable GPU; GPU correctness NOT run (no emulation)."); return 3; }
  int pass = 0, fail = 0;
  auto check = [&](bool ok, const std::string& msg) { if (ok) ++pass; else { ++fail; std::printf("  FAIL: %s\n", msg.c_str()); } };
  Thresholds th; th.warp_min_updates = 8; th.block_min_updates = 1024; th.enable_block_kernel = true;   // test thresholds (not calibrated)
  CostModel cm; cm.valid[0] = cm.valid[1] = cm.valid[2] = true;                                           // arbitrary synthetic model: exercises the code path only
  cm.w[0][2] = 0.3; cm.w[1][0] = 0.5; cm.w[2][0] = 0.2; cm.w[2][3] = 0.05;
  { CSR b0 = build_csr(10, {{0, 1}, {1, 2}});
    for (int k = 0; k < 4; ++k) {
      GpuDeltaGraph g(b0); auto run = [&](const Batch& b) { switch (k) { case 0: g.apply_thread(b, o.threads); break; case 1: g.apply_warp(b, o.threads); break;
        case 2: g.apply_block(b, o.threads); break; default: g.apply_hybrid(b, o.threads, th); } };
      run({}); check(g.logical_edges() == std::vector<Edge>{{0, 1}, {1, 2}}, "empty batch leaves graph unchanged");
      Batch same = {{3, 4, Op::Insert}, {3, 4, Op::Insert}, {3, 4, Op::Delete}, {3, 4, Op::Insert}, {0, 1, Op::Delete}, {0, 1, Op::Insert}, {1, 2, Op::Delete}, {99, 1, Op::Insert}};
      run(same); check(g.logical_edges() == std::vector<Edge>{{0, 1}, {3, 4}}, "last-op-wins on repeated edge ops, delete base edge, out-of-range ignored");
    } }
  const vid_t n = 4000; bool hybrid_saw_all = false, c_dedupe_seen = false;
  for (Workload w : {Workload::Uniform, Workload::Hotspot, Workload::PowerLaw, Workload::Mixed, Workload::Moving, Workload::Burst, Workload::Alternating, Workload::Community}) for (double f : {1.0, 0.6}) {
    CSR base = build_csr(n, generate_random_edges(n, 16000, 21, o.threads));
    GpuDeltaGraph ga(base), gb(base), gc(base), gr(base), gm(base), gh(base); DeltaGraph cpu(base);
    WorkloadSpec s; s.kind = w; s.insert_fraction = f; s.num_hot = 3; s.hot_fraction = 0.9; s.zipf_s = 1.3;
    for (int r = 0; r < 5; ++r) {   // evolving state; sizes include 1 and non-multiples of 32/256/1024
      size_t B = (o.quick ? std::vector<size_t>{1, 33, 2500, 7000, 1500} : std::vector<size_t>{1, 33, 25000, 120000, 5000})[r];   // --quick 1: sanitizer-friendly sizes (still >1024 updates per hot source)
      s.batch_index = uint32_t(r); s.burst_period = 2; s.community_size = 200;
      Batch b = generate_batch(n, B, s, 500 + r, &base, o.threads); apply_sequential(cpu, b);
      ga.apply_thread(b, o.threads); gb.apply_warp(b, o.threads); gc.apply_block(b, o.threads);
      auto cnt = count_by_source(b, n, o.threads); auto ft = compute_features_from_counts(cnt, o.threads, &base);
      Strategy st = select_batch_strategy(ft, th); gr.apply(st, b, o.threads, st == Strategy::ThreadCentric ? &cnt : nullptr);
      Strategy sm = cm.select(ft, true); gm.apply(sm, b, o.threads);
      GpuTiming t = gh.apply_hybrid(b, o.threads, th); if (t.n_cold && t.n_warm && t.n_hot) hybrid_saw_all = true;
    }
    const auto ref = cpu.edge_list(); std::string tag = std::string(workload_name(w)) + " ins=" + std::to_string(f);
    check(ga.logical_edges() == ref, tag + ": Kernel A == CPU reference");
    check(gb.logical_edges() == ref, tag + ": Kernel B == CPU reference");
    check(gc.logical_edges() == ref, tag + ": Kernel C == CPU reference");
    check(gr.logical_edges() == ref, tag + ": rule-based selection == CPU reference");
    check(gm.logical_edges() == ref, tag + ": cost-model selection == CPU reference");
    check(gh.logical_edges() == ref, tag + ": hybrid decomposition == CPU reference");
    check(ga.num_records() == gb.num_records() && gc.num_records() <= ga.num_records(), tag + ": record counts: A==B, C<=A");
    if (w == Workload::Hotspot && gc.num_records() < ga.num_records()) c_dedupe_seen = true;
    gh.compact_in_place();                                   // device compaction, then continue streaming
    check(gh.num_records() == 0 && gh.logical_edges() == ref, tag + ": compaction preserves logical graph, resets log");
    Batch b2 = generate_batch(n, o.quick ? 4000 : 30000, s, 999, &base, o.threads); apply_sequential(cpu, b2); gh.apply_hybrid(b2, o.threads, th);
    check(gh.logical_edges() == cpu.edge_list(), tag + ": hybrid update after compaction == CPU reference");
    CSR comp = ga.compact(); bool bfs_ok = true; DeltaGraph cpu_a(base); (void)cpu_a;
    for (vid_t src : {vid_t(0), vid_t(7), vid_t(1234), vid_t(n - 1)}) { DeltaGraph tmp(comp); bfs_ok = bfs_ok && gpu_bfs(comp, src) == bfs_logical(tmp, src); }
    check(bfs_ok, tag + ": GPU BFS == CPU BFS on the same compacted state");
  }
  check(hybrid_saw_all, "hybrid executed cold, warm AND hot partitions in at least one batch");
  check(c_dedupe_seen, "Kernel C shared-memory aggregation removed records on hotspot batches");
  std::printf("\nRESULT: %d GPU checks passed, %d failed\n", pass, fail);
  return fail ? 1 : 0;
}

// ---------- benchmark ----------
struct Case { Workload w; uint32_t hot; double frac, zipf; };
static std::vector<Case> grid_cases(const Opts& o, std::vector<size_t>& B, uint64_t& gseed, uint64_t& seed) {
  std::vector<Case> c;
  if (o.grid == "train") {
    gseed = 1; seed = 1000; B = {10000, 100000, 1000000};
    c.push_back({Workload::Uniform, 0, 0, 0}); c.push_back({Workload::PowerLaw, 0, 0, 0.8}); c.push_back({Workload::PowerLaw, 0, 0, 1.2});
    for (uint32_t h : {1u, 16u, 256u}) for (double f : {0.3, 0.6, 0.9}) c.push_back({Workload::Hotspot, h, f, 0});
    c.push_back({Workload::Mixed, 16, 0.9, 0}); c.push_back({Workload::Mixed, 1, 0.6, 0});
    c.push_back({Workload::Moving, 8, 0.8, 0}); c.push_back({Workload::Burst, 16, 0.9, 0}); c.push_back({Workload::Alternating, 16, 0.9, 0}); c.push_back({Workload::Community, 1000, 0.8, 0});  // Community: `hot` = community size
  } else if (o.grid == "eval") {
    gseed = 2; seed = 7777000; B = {30000, 300000};     // different base graph, seeds, batch sizes and parameters than train
    c.push_back({Workload::Uniform, 0, 0, 0}); c.push_back({Workload::PowerLaw, 0, 0, 1.0}); c.push_back({Workload::PowerLaw, 0, 0, 1.5});
    for (uint32_t h : {4u, 64u, 1024u}) for (double f : {0.45, 0.75, 0.99}) c.push_back({Workload::Hotspot, h, f, 0});
    c.push_back({Workload::Mixed, 4, 0.9, 0}); c.push_back({Workload::Mixed, 64, 0.75, 0});
    c.push_back({Workload::Moving, 32, 0.7, 0}); c.push_back({Workload::Burst, 4, 0.99, 0}); c.push_back({Workload::Alternating, 64, 0.75, 0}); c.push_back({Workload::Community, 3000, 0.7, 0});
  } else {
    gseed = o.graph_seed; seed = o.seed; B = o.batches;
    c.push_back({Workload::Uniform, 0, 0, 0}); c.push_back({Workload::PowerLaw, 0, 0, o.zipf});
    c.push_back({Workload::Hotspot, o.hot, o.hot_fraction, 0}); c.push_back({Workload::Mixed, o.hot, o.hot_fraction, 0});
    c.push_back({Workload::Moving, o.hot, o.hot_fraction, 0}); c.push_back({Workload::Burst, o.hot, o.hot_fraction, 0}); c.push_back({Workload::Alternating, o.hot, o.hot_fraction, 0}); c.push_back({Workload::Community, std::max<uint32_t>(o.n / 100, 1), o.hot_fraction, 0});
  }
  return c;
}
static int run_bench(const Opts& o, const GpuInfo& gi) {
  if (!gi.available) { std::puts("SKIP: no usable GPU; benchmark NOT run (no emulation)."); return 3; }
  Thresholds th_cal; CostModel cm; bool have_thr = false, have_cm = false; std::string thr_tr, cm_tr, err;
  if (!o.thr_path.empty()) { have_thr = load_thresholds(o.thr_path, th_cal, &thr_tr, &err); if (!have_thr) { std::fprintf(stderr, "thresholds: %s\n", err.c_str()); return 2; } }
  if (!o.model_path.empty()) { have_cm = load_cost_model(o.model_path, cm, &cm_tr, &err); if (!have_cm) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 2; } }
  // INTEGRITY GUARD: evaluation must use calibration artefacts fitted on the TRAIN split only.
  if (o.grid == "eval") for (auto* p : {&thr_tr, &cm_tr}) if (!p->empty() && *p != "train") { std::fprintf(stderr, "refusing eval: calibration artefact is not stamped trained_on=train\n"); return 2; }
  if (o.grid == "eval" && !have_thr && !have_cm) std::puts("note: eval grid without calibration files: rule/model/hybrid rows are skipped");
  std::vector<size_t> Bs; uint64_t gseed, seed; auto cases = grid_cases(o, Bs, gseed, seed);
  std::ofstream csv(o.out);
  csv << "split,gpu,workload,hot,hot_fraction,zipf,insert_fraction,graph_seed,n,m,batch_size,trial,batch_idx,strategy,chosen,prep_ms,reserve_ms,h2d_ms,kernel_ms,selector_ms,total_ms,"
         "relocated,n_cold,n_warm,n_hot,distinct_sources,max_per_source,gini,contention_est,mean_base_degree,threads\n";
  std::ofstream meta(o.out + ".meta.txt");
  meta << env_string(gi, o.threads) << "grid=" << o.grid << " graph_seed=" << gseed << " seed=" << seed << " reps=" << o.reps << " nbatches=" << o.nbatches
       << " insf=" << o.insf << " n=" << o.n << " m=" << o.m << "\nthresholds=" << o.thr_path << " trained_on=" << thr_tr << "\nmodel=" << o.model_path << " trained_on=" << cm_tr << "\n";
  CSR base = build_csr(o.n, generate_random_edges(o.n, o.m, gseed, o.threads));
  std::printf("graph: n=%u m=%llu (after dedup), grid=%s\n", base.n, (unsigned long long)base.m(), o.grid.c_str());
  const Thresholds th_fixed = Thresholds::defaults();   // baseline B7: uncalibrated fixed skew thresholds
  struct Sweep { uint64_t w, b; }; std::vector<Sweep> sweeps; if (o.sweep) for (uint64_t w : {4, 16, 64}) for (uint64_t b : {512, 2048, 8192}) sweeps.push_back({w, b});

  for (const Case& cs : cases) for (size_t B : Bs) {
    WorkloadSpec s; s.kind = cs.w; s.num_hot = std::max<uint32_t>(cs.hot, 1); s.hot_fraction = cs.frac; s.zipf_s = cs.zipf ? cs.zipf : 1.2; s.insert_fraction = o.insf; if (cs.w == Workload::Community) s.community_size = cs.hot;
    for (int trial = -1; trial < o.reps; ++trial) {   // trial -1 = warm-up, not recorded
      std::vector<Batch> bs; std::vector<BatchFeatures> fs;
      for (int j = 0; j < o.nbatches; ++j) {
        WorkloadSpec sj = s; sj.batch_index = uint32_t(j);   // non-stationary families depend on the batch's position in the stream
        bs.push_back(generate_batch(base.n, B, sj, seed + 1000ull * (trial + 2) + j, &base, o.threads));
        fs.push_back(compute_features_from_counts(count_by_source(bs.back(), base.n, o.threads), o.threads, &base));
      }
      auto emit = [&](const std::string& strat, const std::string& chosen, int j, const GpuTiming& t, double sel) {
        if (trial < 0) return;
        const BatchFeatures& f = fs[j]; char buf[768];
        std::snprintf(buf, sizeof buf, "%s,%s,%s,%u,%.3f,%.3f,%.2f,%llu,%u,%llu,%zu,%d,%d,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%llu,%llu,%llu,%llu,%llu,%.6f,%.4f,%.4f,%d\n",
          o.grid.c_str(), gi.name.c_str(), workload_name(cs.w), cs.hot, cs.frac, cs.zipf, o.insf, (unsigned long long)gseed, base.n, (unsigned long long)base.m(), B, trial, j,
          strat.c_str(), chosen.c_str(), t.prep_ms, t.reserve_ms, t.h2d_ms, t.kernel_ms, sel, t.total_ms + sel, t.relocated ? 1 : 0,
          (unsigned long long)t.n_cold, (unsigned long long)t.n_warm, (unsigned long long)t.n_hot, (unsigned long long)f.distinct_sources, (unsigned long long)f.max_per_source,
          f.gini, f.contention_est, f.mean_base_degree, o.threads);
        csv << buf;
      };
      if (o.cpu) {
        DeltaGraph a(base), c(base);
        for (int j = 0; j < o.nbatches; ++j) {
          GpuTiming t; auto t0 = Clock::now(); apply_sequential(a, bs[j]); t.total_ms = ms_since(t0); emit("cpu_seq", "-", j, t, 0);
          t0 = Clock::now(); apply_openmp(c, bs[j], o.threads); t.total_ms = ms_since(t0); emit("cpu_omp", "-", j, t, 0);
        }
      }
      auto run_fixed = [&](const char* name, Strategy st) {
        GpuDeltaGraph g(base);
        for (int j = 0; j < o.nbatches; ++j) emit(name, "-", j, g.apply(st, bs[j], o.threads), 0);
      };
      run_fixed("thread", Strategy::ThreadCentric); run_fixed("warp", Strategy::WarpCooperative); run_fixed("block", Strategy::BlockCooperative);
      auto run_selected = [&](const char* name, auto&& pick) {   // single kernel per batch; selector cost (counts + features + decision) charged
        GpuDeltaGraph g(base);
        for (int j = 0; j < o.nbatches; ++j) {
          auto t0 = Clock::now(); auto cnt = count_by_source(bs[j], base.n, o.threads);
          auto f = compute_features_from_counts(cnt, o.threads, &base); Strategy st = pick(f); double sel = ms_since(t0);
          emit(name, strategy_name(st), j, g.apply(st, bs[j], o.threads, st == Strategy::ThreadCentric ? &cnt : nullptr), sel);
        }
      };
      run_selected("fixed_thr", [&](const BatchFeatures& f) { return select_batch_strategy(f, th_fixed); });
      if (have_thr) run_selected("rule", [&](const BatchFeatures& f) { return select_batch_strategy(f, th_cal); });
      if (have_cm) run_selected("model", [&](const BatchFeatures& f) { return cm.select(f, true); });
      if (have_thr) { GpuDeltaGraph g(base); for (int j = 0; j < o.nbatches; ++j) emit("hybrid", "-", j, g.apply_hybrid(bs[j], o.threads, th_cal), 0); }
      for (const Sweep& sw_ : sweeps) {
        Thresholds t; t.warp_min_updates = sw_.w; t.block_min_updates = sw_.b; t.enable_block_kernel = true;
        GpuDeltaGraph g(base); std::string nm = "hybrid_w" + std::to_string(sw_.w) + "_b" + std::to_string(sw_.b);
        for (int j = 0; j < o.nbatches; ++j) emit(nm, "-", j, g.apply_hybrid(bs[j], o.threads, t), 0);
      }
    }
    std::printf("done %s hot=%u frac=%.2f zipf=%.2f B=%zu\n", workload_name(cs.w), cs.hot, cs.frac, cs.zipf, B); std::fflush(stdout);
  }
  std::printf("wrote %s (+ .meta.txt)\n", o.out.c_str());
  return 0;
}


// ---------- CPU-only benchmark: host-side pipeline stages (no GPU needed) ----------
static int run_cpubench(const Opts& o) {
  std::ofstream csv(o.out);
  csv << "workload,hot,hot_fraction,zipf,insert_fraction,n,m,batch_size,trial,batch_idx,threads,count_ms,features_ms,group_ms,partition_ms,seq_apply_ms,omp_apply_ms,distinct_sources,max_per_source,gini,contention_est,n_cold,n_warm,n_hot\n";
  std::ofstream meta(o.out + ".meta.txt");
  meta << env_string(query_gpu(), o.threads) << "command=cpubench n=" << o.n << " m=" << o.m << " reps=" << o.reps << " nbatches=" << o.nbatches << " insf=" << o.insf << " seed=" << o.seed << "\n"
       << "NOTE: CPU-only timings of host-side stages; no GPU involved. cpu_omp with threads>available cores is oversubscribed.\n";
  CSR base = build_csr(o.n, generate_random_edges(o.n, o.m, o.graph_seed, o.threads));
  std::vector<size_t> Bs; uint64_t gs, sd; Opts og = o; og.grid = "custom"; auto cases = grid_cases(og, Bs, gs, sd); Bs = o.batches;
  Thresholds th; th.warp_min_updates = 16; th.block_min_updates = 2048; th.enable_block_kernel = true;   // fixed, uncalibrated; only to exercise partition cost
  for (const Case& cs : cases) for (size_t B : Bs) {
    WorkloadSpec s; s.kind = cs.w; s.num_hot = std::max<uint32_t>(cs.hot, 1); s.hot_fraction = cs.frac; s.zipf_s = cs.zipf ? cs.zipf : 1.2; s.insert_fraction = o.insf;
    if (cs.w == Workload::Community) s.community_size = cs.hot;
    for (int trial = -1; trial < o.reps; ++trial) {
      DeltaGraph a(base), c(base);
      for (int j = 0; j < o.nbatches; ++j) {
        WorkloadSpec sj = s; sj.batch_index = uint32_t(j);
        Batch b = generate_batch(base.n, B, sj, o.seed + 1000ull * (trial + 2) + j, &base, o.threads);
        auto t0 = Clock::now(); auto cnt = count_by_source(b, base.n, o.threads); double tc = ms_since(t0);
        t0 = Clock::now(); auto f = compute_features_from_counts(cnt, o.threads, &base); double tf = ms_since(t0);
        t0 = Clock::now(); auto gb = group_by_source(b, base.n, o.threads); double tg = ms_since(t0); (void)gb;
        t0 = Clock::now(); auto pb = partition_batch(b, base.n, cnt, th, o.threads); double tp = ms_since(t0);
        t0 = Clock::now(); apply_sequential(a, b); double ts = ms_since(t0);
        t0 = Clock::now(); apply_openmp(c, b, o.threads); double to = ms_since(t0);
        if (trial < 0) continue;
        char buf[512];
        std::snprintf(buf, sizeof buf, "%s,%u,%.3f,%.3f,%.2f,%u,%llu,%zu,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%llu,%llu,%.6f,%.4f,%zu,%zu,%zu\n", workload_name(cs.w), cs.hot, cs.frac, cs.zipf, o.insf, base.n,
          (unsigned long long)base.m(), B, trial, j, o.threads, tc, tf, tg, tp, ts, to, (unsigned long long)f.distinct_sources, (unsigned long long)f.max_per_source, f.gini, f.contention_est,
          pb.cold.size(), pb.warm.size(), pb.hot.size());
        csv << buf;
      }
    }
    std::printf("cpubench done %s hot=%u B=%zu\n", workload_name(cs.w), cs.hot, B); std::fflush(stdout);
  }
  std::printf("wrote %s\n", o.out.c_str()); return 0;
}

int main(int argc, char** argv) {
  Opts o = parse(argc, argv); GpuInfo gi = query_gpu();
  try {
    if (o.cmd == "cpubench") return run_cpubench(o);
    if (o.cmd == "info") { std::fputs(env_string(gi, o.threads).c_str(), stdout); return gi.available ? 0 : 3; }
    std::fputs(env_string(gi, o.threads).c_str(), stdout);
    if (o.cmd == "test") return run_test(o, gi);
    if (o.cmd == "bench") return run_bench(o, gi);
    std::fprintf(stderr, "usage: skewswitch {info|test|bench|cpubench} [--grid train|eval|custom --thresholds f --model f --sweep 0|1 --cpu 0|1 --n N --m M --batches a,b --reps R --nbatches S --threads T --out f --seed S --graph-seed S --hot K --hotfrac P --zipf Z --insf F --quick 0|1]\n");
    return 2;
  } catch (const std::exception& e) { std::fprintf(stderr, "fatal: %s\n", e.what()); return 1; }
}
