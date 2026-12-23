CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -fopenmp -Iinclude
CORE     := src/graph.cpp src/cpu_sequential.cpp src/cpu_openmp.cpp src/update_generator.cpp src/bfs.cpp src/skew_detector.cpp src/selector.cpp src/log_layout.cpp src/hybrid_executor.cpp
BUILD    := build
.PHONY: test_cpu clean
TESTS := test_graph_updates test_skew_detector test_selectors test_delta_log test_workloads
test_cpu: $(addprefix $(BUILD)/,$(TESTS))
	@for t in $(TESTS); do echo "=== $$t ==="; OMP_NUM_THREADS=4 ./$(BUILD)/$$t || exit 1; done
$(BUILD)/%: tests/%.cpp $(CORE) include/*.hpp tests/check.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(CORE) -o $@
# build/ is untracked; create it on demand (order-only prerequisite of every rule that writes into it)
$(BUILD):
	mkdir -p $@
clean:
	rm -rf $(BUILD)/*

# ---- GPU build (needs nvcc; set ARCH for your GPU, e.g. ARCH=-arch=sm_75 on a Colab T4) ----
NVCC     ?= nvcc
ARCH     ?= -arch=native
NVFLAGS  ?= -std=c++17 -O2 $(ARCH) -Iinclude -Isrc -Xcompiler -fopenmp -Xcompiler -Wall
CUSRC    := src/cuda_thread.cu src/cuda_warp.cu src/cuda_block.cu src/gpu_graph.cu
.PHONY: gpu
gpu: $(BUILD)/skewswitch
$(BUILD)/skewswitch: src/main.cpp $(CORE) $(CUSRC) include/*.hpp src/cuda_kernels.cuh | $(BUILD)
	$(NVCC) $(NVFLAGS) src/main.cpp $(CORE) $(CUSRC) -o $@

.PHONY: test_py test_all
test_py:
	python3 tests/test_pipeline.py
test_all: test_cpu test_py test_v1 test_v2

.PHONY: test_v1
test_v1:
	python3 tests/test_v1_analysis.py

.PHONY: test_v2
test_v2:
	python3 tests/test_v2_analysis.py
