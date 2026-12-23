# SkewSwitch

**Contention-aware adaptive CUDA kernels for streaming graph updates** (CUDA + OpenMP, C++17).

SkewSwitch applies batches of edge insertions and deletions to a dynamic graph stored as an immutable CSR base plus a per-source append-only delta log. It implements three GPU update kernels, a batch skew detector, rule-based and cost-model kernel selectors, and a hybrid executor. It evaluates them against CPU baselines and an offline oracle on held-out synthetic workloads.

> **Headline result (one Tesla T4, synthetic graphs).** The simplest kernel, Kernel A (thread-per-update), was the fastest fixed kernel in **708 of 720 evaluation batches (98.3%)**. No adaptive selector or hybrid strategy outperformed it. The calibrated rule degenerated to "always Kernel A" and paid selector overhead for no gain. This is a negative result for adaptive selection under the tested conditions. See [Results](#benchmark-results) and [Limitations](#limitations).

## Contents
[Motivation](#problem-and-motivation) · [Architecture](#architecture) · [Selection and calibration](#adaptive-kernel-selection-and-calibration) · [Stack](#technology-stack) · [Status](#implementation-status) · [Results](#benchmark-results) · [Observations](#key-experimental-observations) · [Limitations](#limitations) · [Layout](#repository-structure) · [Build/test](#build-and-test) · [Reproduction](#reproducing-the-benchmarks) · [Future work](#future-work) · [Docs](#documentation-index)

## Problem and motivation
A streaming graph receives batches of `(src, dst, insert|delete)` updates. A uniform batch spreads updates across many source vertices. A hotspot batch concentrates thousands of updates on a few. A single GPU update mechanism can then fail in two ways: thread-per-update suffers atomic contention on a hot source's slot counter, and cooperative kernels add grouping overhead that is wasted on uniform batches.

The project tests whether choosing the update kernel per batch, or per source within a batch, from cheap host-side skew statistics beats any fixed kernel. The research questions (RQ1–RQ6) are in [docs/proposal.md](docs/proposal.md).

## Architecture
![SkewSwitch architecture](docs/figures/architecture.png)

Flowchart and module map: [docs/architecture.md](docs/architecture.md). Authoritative semantics and definitions: [docs/methodology.md](docs/methodology.md).

**Data model.** A directed graph with `uint32` ids and an immutable CSR base. Each update appends a `DeltaRec{dst, seq<<1|op}` to its source's delta-log segment. The *last operation per edge wins*, decided by the global sequence number. Capacity is planned on the host from per-source counts, and a segment that overflows triggers a geometric relocation. Compaction into a new CSR is explicit.

| Strategy | Host preprocessing | Device mapping | Slot allocation |
|---|---|---|---|
| **Kernel A** – thread-per-update ([src/cuda_thread.cu](src/cuda_thread.cu)) | per-source histogram (capacity planning only) | one thread per update (256 threads/block) | `atomicAdd` on the source's tail counter; all updates to one source serialise on it |
| **Kernel B** – warp-per-source ([src/cuda_warp.cu](src/cuda_warp.cu)) | stable group-by-source (counting sort) | one warp per source group; lanes write consecutive records, looping for groups >32 | none; the warp owns the source |
| **Kernel C** – block-cooperative hotspot processing ([src/cuda_block.cu](src/cuda_block.cu)) | stable group-by-source and chunk prefix | one block per 1024-update chunk of one source (256 threads × 4 updates); a shared-memory table keeps the last update per destination | one `atomicAdd` per chunk, then a scan orders the kept records |
| **Hybrid** ([src/hybrid_executor.cpp](src/hybrid_executor.cpp), `apply_hybrid` in [src/gpu_graph.cu](src/gpu_graph.cu)) | classify each source as cold, warm or hot, then partition | A on cold, B on warm, C on hot, on 3 CUDA streams | each source belongs to exactly one class per batch, so sequence ranges stay disjoint |

Kernel C's in-chunk aggregation is safe because every update in a chunk shares `src` and sequence numbers increase within a source. Under last-operation-wins, only the highest-sequence record of an edge can affect the logical state.

## Adaptive kernel selection and calibration
**Skew features** (host, OpenMP; batch statistics, not hardware counters): valid updates `B`, distinct sources, max updates per source, Gini, `contention_est = Σ c_s² / B`, mean base degree and others ([methodology §5](docs/methodology.md)). The selector fast path uses counts only.

| Selector | Description |
|---|---|
| `fixed_thr` | uncalibrated placeholder thresholds (A/B only) |
| `rule` | batch-level `contention_est` thresholds fitted on training rows by grid search, minimising mean regret against the per-batch best fixed kernel |
| `model` | one log-linear time model per kernel (7 features), ridge strength chosen by leave-one-case-out CV |
| `hybrid` | per-source thresholds (`warp_min_updates`, `block_min_updates`) chosen from a 3×3 training sweep |
| `oracle` | offline per-batch minimum over A/B/C; not deployable, selector cost 0, excludes hybrid |

**Train/eval separation.** `--grid train` and `--grid eval` use disjoint base-graph seeds, batch seeds, batch sizes and workload parameters ([docs/experiment_protocol.md](docs/experiment_protocol.md) §1). `scripts/calibrate.py` accepts training rows only and writes `config/*.cfg` stamped `trained_on = train`. The eval grid refuses calibration files without that stamp, and `scripts/analyze.py` reads eval rows only. The shipped calibration is [config/thresholds.cfg](config/thresholds.cfg) and [config/cost_model.cfg](config/cost_model.cfg), with 60%-insert variants in [config/mixed/](config/mixed/).

## Technology stack
| Layer | Tools |
|---|---|
| Language/build | C++17, GNU Make, `g++` (OpenMP) for CPU targets, `nvcc` for the GPU binary |
| GPU | CUDA (kernels, streams, events); `compute-sanitizer` racecheck/memcheck for validation |
| CPU parallelism | OpenMP (grouping, histograms, features, partitioning, CPU baseline B2) |
| Analysis | Python 3 with NumPy, pandas, matplotlib (`scripts/`) |
| Execution environment | Google Colab notebook ([notebooks/SkewSwitch_Colab.ipynb](notebooks/SkewSwitch_Colab.ipynb)) |

## Implementation status
**Completed (CUDA only):**
- CSR + delta-log graph with CPU reference semantics, CPU sequential and OpenMP baselines, and a BFS check.
- Kernels A, B and C, the hybrid executor, the skew detector, the rule and cost-model selectors, calibration, and the train/eval benchmark harness.
- A full train → calibrate → held-out-evaluation run on one NVIDIA GPU, for insert-only and 60%-insert streams, plus OpenMP at T=1 and T=2.

**Not done:** HIP/ROCm port, any AMD GPU execution, any second GPU type, any real graph dataset (no loader exists), and delta-aware GPU queries (BFS runs on the compacted CSR).

**Tested hardware (single Colab session):**

| Item | Value |
|---|---|
| GPU | Tesla T4, compute capability 7.5, 14,912 MiB, 40 SMs |
| Driver / toolchain | 580.82.07 / nvcc 13.0.88, g++ 13.3.0 |
| Host | Intel Xeon @ 2.00 GHz, 2 vCPUs |
| Graph | synthetic uniform random digraph, n = 100,000, m ≈ 800,000 |

Source provenance: the benchmark binary was built from an archive whose `src/` and `include/` match the repository at the time of the run ([docs/evidence_audit.md](docs/evidence_audit.md) "Update 2"). The T4 test, sanitizer, benchmark and calibration logs are tracked in [results/logs/](results/logs/); see [results/README.md](results/README.md).

**Correctness evidence** (recorded in docs, one T4): 170/170 GPU checks pass, racecheck reports 0 hazards, and memcheck reports 0 errors. Racecheck covers shared memory only (Kernel C). No tool used here detects global-memory races.

## Benchmark results
All numbers are medians or counts from the held-out evaluation grid: 36 cells (18 workload cases × batch sizes 3×10⁴ and 3×10⁵), 720 paired batches, `total_ms` end to end. They were re-checked against `results/raw/eval.csv`. Every number is traced in [docs/results_traceability_v2.md](docs/results_traceability_v2.md). Claim-level evidence classes are in [docs/claim_evidence_audit.md](docs/claim_evidence_audit.md).

| Finding | Value |
|---|---|
| Fastest fixed kernel per batch | **A 708 (98.3%)**, B 9, C 3 |
| Adaptive/hybrid strategy beating the train-chosen default (A) in any cell | 0 of 144 strategy–cell pairs |
| Calibrated rule | constant "always A"; accuracy 98.3%, equal to the constant baseline |
| Cost-model accuracy | 91.8% (chose A in 667 batches, C in 53); held-out MAPE 20–53% |
| Hybrid beats the best fixed kernel | 6/720 batches (0.8%); median gap to oracle 148% |
| Median gap to the A/B/C oracle | A 0%, rule 46%, model 56%, B 123%, C 159%, hybrid 148% |
| Selector time | 0.83 ms at B=3×10⁴ (46% of A's end-to-end time), 3.46 ms at B=3×10⁵ (95%) |
| Kernel A end-to-end vs CPU sequential | 1.9–8.8× at 3×10⁴; 10.0–68.6× at 3×10⁵ (per cell) |
| OpenMP vs CPU sequential | T=1: 1.02–1.66×; T=2: 1.17–1.83× (2 vCPUs only) |
| 60%-insert stream | same pattern: A fastest in 98.3% |

**Reading the selector result.** The selector did **not** outperform the best fixed kernel. Always-A has a median oracle gap of 0% and the rule's gap is 46%. The rule picked A in all 720 batches, so its gap is selector overhead alone. The adaptive machinery is therefore a net loss on this hardware and workload set.

Figures (generated by [scripts/analyze_v2_eval.py](scripts/analyze_v2_eval.py)): [throughput](results/figures/fig_v2_throughput.png) · [oracle gap](results/figures/fig_v2_oracle_gap.png) · [kernel-only vs end-to-end](results/figures/fig_v2_kernel_vs_total.png) · [stage breakdown](results/figures/fig_v2_stage_breakdown.png) · [hybrid composition](results/figures/fig_v2_hybrid_composition.png) · [OpenMP](results/figures/fig_v2_openmp.png). Tables are in [results/tables/](results/tables/) (`v2_*.csv`). The 60%-insert tables are in [results/mixed/](results/mixed/).

## Key experimental observations
Statements marked *(hypothesis)* were not profiled; the repository records no hardware counters.

- **Host-side work dominates the cooperative strategies.** At B=3×10⁵ the median end-to-end time is A 3.65 ms, B 9.81 ms, C 15.80 ms and hybrid 14.05 ms. Host preparation is 6.76 ms for B and 7.22 ms for C. Kernel-only time is 0.18 ms for A and 6.18 ms for C.
- **Kernel-only and end-to-end winners differ** in 9 of 36 cells. B's kernel is faster than A's in 9 cells, but its preparation cost removes the advantage.
- **Log relocation occurred in 100% of GPU batches.** Reserve time is 73% (B=3×10⁴) and 43% (B=3×10⁵) of A's end-to-end time. The cause, a full re-layout, is a code-inspection *(hypothesis)*.
- **Same-address atomics were cheap on the T4.** Kernel A did not collapse under hotspots. Why is unexplained.
- **Cost-model degree feature is unidentifiable**: the training std of ln(1+mean base degree) is 0.0033 because all graphs have nearly constant mean degree.
- **Kernel C's slowness** is attributed to one work item per small group *(hypothesis)*.

## Limitations
Full list: [docs/limitations.md](docs/limitations.md).

- One GPU model (Tesla T4), one Colab session, a 2-vCPU host, no repetition across sessions, and OpenMP only up to T=2.
- Synthetic uniform random digraphs with near-constant mean degree; no real dataset or loader. Evaluation batch sizes are 3×10⁴ and 3×10⁵ only.
- Held-out evaluation shares workload *families* with training, and hybrid thresholds come from a 3×3 sweep. Results do not support claims about other GPUs, graphs or larger batches.
- Sanitizers do not detect global-memory races, and sanitizer runs used reduced sizes.
- The GPU BFS validates updates on a compacted CSR, not delta-aware queries. PageRank is not implemented.
- The novelty statement rests on a limited literature search.
- Logs from the CPU-only authoring environment (compile checks, no-GPU probes, mutation check, g++ test runs) are deliberately not tracked. Copies are inside the returned archive `results/gpu_t4_v2/skewswitch_results_as_returned.zip`, whose hash is in `SHA256SUMS.txt`.

## Repository structure
```
include/        headers (graph, updates, selectors, skew detector, delta-log layout, hybrid, GPU graph, BFS)
src/            CPU sources, CUDA kernels (cuda_thread/warp/block.cu), gpu_graph.cu, main.cpp driver
tests/          5 C++ suites + python workflow/analysis tests, mutation_check.sh, fixture generator
scripts/        calibrate.py, analyze*.py, omp_scaling.py, table/figure generators, ingest_results.sh
config/         calibrated thresholds and cost model (insert-only; mixed/ for 60%-insert)
results/        raw/ CSVs, tables/, figures/, processed/, mixed/, gpu_t4_v1/ (early snapshot), gpu_t4_v2/ (returned archive + hashes)
docs/           proposal, methodology, architecture, protocol, audits, traceability, limitations, figures/
notebooks/      Colab notebook
data/           sample_configurations
```

## Build and test
The Makefile defines these targets: `test_cpu`, `gpu`, `test_py`, `test_v1`, `test_v2`, `test_all`, `clean`.

```sh
make test_cpu                    # creates build/, then builds and runs 5 C++ suites (OMP_NUM_THREADS=4); no GPU needed
make test_py test_v1 test_v2     # python pipeline and analysis tests
make test_all                    # all of the above, no GPU needed
make gpu ARCH=-arch=sm_75        # builds build/skewswitch; needs nvcc. Default ARCH=-arch=native
                                 # (examples from the notebook: T4=sm_75, A100=sm_80, L4=sm_89)
./build/skewswitch info          # device/environment report
./build/skewswitch test          # GPU correctness suite (170 checks)
./build/skewswitch cpubench ...  # CPU-only host-stage benchmark (per the original README, runs without a GPU; binary comes from `make gpu`)
```
Requirements: `g++` with OpenMP and C++17, GNU Make, Python 3 (NumPy, pandas, matplotlib for the analysis scripts), and `nvcc` for the GPU target. `tests/test_cfg_compat.cpp` (checks that the C++ loaders accept the Python-written `config/*.cfg`) is not a standalone Makefile target. It is compiled and run by `tests/test_pipeline.py`, i.e. by `make test_py` and `make test_all`. Install the Python packages with `pip install -r requirements.txt`. The Makefile uses POSIX shell commands (`mkdir -p`, `rm -rf`, shell loops), so on Windows use WSL or MSYS2. The workflow `.github/workflows/ci.yml` runs the C++ CPU tests and the Python tests on Linux for every push and pull request; it does not build the CUDA code and gives no GPU validation.

## Reproducing the benchmarks
**Recorded results (no GPU needed).** Regenerate tables and figures from the stored raw CSVs:
```sh
python3 scripts/analyze.py --eval results/raw/eval.csv --model config/cost_model.cfg
python3 scripts/analyze_extra.py --eval results/raw/eval.csv --train results/raw/train.csv --calib results/processed/calibration_report.json
python3 scripts/analyze_v2_eval.py && python3 tests/test_v2_analysis.py
```
Early-snapshot (v1) replication: [docs/results_provenance.md](docs/results_provenance.md).

**Full pipeline on a GPU** (Colab, cell-by-cell guide in [docs/colab_instructions.md](docs/colab_instructions.md); notebook cell commands are recorded in [docs/experiment_matrix.md](docs/experiment_matrix.md)):
```sh
./build/skewswitch bench --grid train --sweep 1 --cpu 0 --reps 3 --nbatches 4 --out results/raw/train.csv
python3 scripts/calibrate.py --train results/raw/train.csv          # train rows only -> config/*.cfg
./build/skewswitch bench --grid eval --sweep 1 --thresholds config/thresholds.cfg --model config/cost_model.cfg --reps 5 --nbatches 4 --out results/raw/eval.csv
python3 scripts/analyze.py --eval results/raw/eval.csv --model config/cost_model.cfg    # eval rows only
```
Run the eval grid once per calibration; retuning after looking at eval invalidates it ([protocol](docs/experiment_protocol.md) §1). The 60%-insert stream adds `--insf 0.6` with separate train/eval/calibration files. OpenMP scaling uses `scripts/omp_scaling.py`. `scripts/ingest_results.sh <zip>` installs a returned results archive, regenerates tables, figures and traceability, and re-checks the key numbers (`tests/test_v2_analysis.py`).

## Future work
None of the following has been started or tested.

| Item | Motivation / note |
|---|---|
| **CUDA-to-HIP port** | Make the kernels and host code build with ROCm/HIP. |
| **AMD wavefront compatibility** | Kernel B hard-codes a 32-lane stride ([src/cuda_warp.cu](src/cuda_warp.cu)); AMD wavefronts are commonly 32 or 64 lanes depending on architecture, so the group-size logic needs parameterising and re-validating. |
| **Per-device calibration** | The calibrated rule collapsed to always-A on a T4; thresholds and models must be refit per device and may differ. |
| **Cross-vendor evaluation** | Repeat the held-out evaluation on a second NVIDIA GPU and on AMD hardware, with real graph datasets. |
| Cost-structure remedies | GPU-side grouping/feature extraction, amortised log capacity, Kernel C only on hot groups. Suggested by the stage breakdown but unvalidated. |
| Profiling | Explain the cheap same-address atomics and Kernel C's cost with hardware counters. |

## Documentation index
[proposal](docs/proposal.md) · [methodology](docs/methodology.md) · [architecture](docs/architecture.md) · [experiment protocol](docs/experiment_protocol.md) · [experiment matrix](docs/experiment_matrix.md) · [claim–evidence audit](docs/claim_evidence_audit.md) · [evidence audit](docs/evidence_audit.md) · [results traceability v2](docs/results_traceability_v2.md) / [v1](docs/results_traceability_v1.md) · [limitations](docs/limitations.md) · [concurrency audit](docs/audit.md) · [Colab instructions](docs/colab_instructions.md).
