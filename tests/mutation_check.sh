#!/bin/sh
# Re-runs the three deliberate-bug (mutation) checks against tests/test_delta_log.cpp and reports whether each mutation is detected.
cd "$(dirname "$0")/.."; CXX=${CXX:-g++}; F="-std=c++17 -O2 -fopenmp -Iinclude"
SRC="src/graph.cpp src/cpu_sequential.cpp src/cpu_openmp.cpp src/update_generator.cpp src/bfs.cpp src/skew_detector.cpp src/selector.cpp src/log_layout.cpp src/hybrid_executor.cpp"
run() { $CXX $F tests/test_delta_log.cpp $SRC -o /tmp/mut_test 2>/dev/null && /tmp/mut_test | grep -c "FAIL"; }
echo "baseline FAIL lines: $(run)"
cp src/log_layout.cpp /tmp/ll.bak; cp tests/test_delta_log.cpp /tmp/tdl.bak; cp src/hybrid_executor.cpp /tmp/he.bak
sed -i 's/return a.dst != b.dst ? a.dst < b.dst : (a.seq_op >> 1) < (b.seq_op >> 1);/return a.dst < b.dst;/; s/std::sort(r.begin(), r.end(), \[\](const DeltaRec& a/std::stable_sort(r.begin(), r.end(), [](const DeltaRec\& a/' src/log_layout.cpp
echo "M1 resolution ignores seq        -> FAIL lines: $(run)"; cp /tmp/ll.bak src/log_layout.cpp
sed -i 's/for (uint64_t i = lo; i < hi; ++i) last\[gb.sorted\[i\].dst\] = i;/for (uint64_t i = lo; i < hi; ++i) last.emplace(gb.sorted[i].dst, i);/' tests/test_delta_log.cpp
echo "M2 Kernel C keeps FIRST duplicate -> FAIL lines: $(run)"; cp /tmp/tdl.bak tests/test_delta_log.cpp
sed -i 's/return int(classify_source(cnt\[u.src\], t));/return int(classify_source(cnt[u.src] + (u.dst \& 1) * 100000, t));/' src/hybrid_executor.cpp
echo "M3 source straddles two classes  -> FAIL lines: $(run)"; cp /tmp/he.bak src/hybrid_executor.cpp
echo "restored baseline FAIL lines: $(run)"
