# SkewSwitch (work in progress)
Contention-aware adaptive CUDA kernels for streaming graph updates (CUDA + OpenMP, C++17), CSR base + per-source delta log.

**Status (final):** the full evaluation (train → calibrate → held-out eval; insert-only and 60%-insert; OpenMP T=1,2) of the current repository was executed on a Tesla T4: see `results/gpu_t4_v2/`, `docs/evidence_audit.md`, `docs/results_traceability_v2.md`, `docs/claim_evidence_audit.md`. Headline: Kernel A is fastest in 98.3% of evaluation batches; no selector or hybrid strategy beat it. Not run: second GPU type, real graph dataset.

**Earlier status note:** a real Tesla T4 run of an *early core-scope snapshot* (Kernels A, B, default-threshold selector) is analysed in `results/gpu_t4_v1/` (see `docs/evidence_audit.md`, `docs/results_traceability_v1.md`); everything added afterwards (Kernel C, hybrid, cost model, calibration, new workloads) is unexecuted on a GPU.

**Earlier status note:** CPU logic and the host-side emulation of the GPU log algorithm are tested (268 checks + 30 workflow checks). All CUDA code compiles (nvcc 12.0, sm_75) but has **not been executed on a GPU** (none is available to the authoring environment). Only CPU-only host-stage measurements exist (`results/`); no GPU benchmark results exist yet. See `docs/traceability_matrix.md`, `docs/audit.md`, `docs/limitations.md`.

## Build & test
    make test_all                    # 5 C++ suites + python workflow tests, no GPU needed
    ./build/skewswitch cpubench ...  # CPU-only host-stage benchmark (no GPU)
    make gpu ARCH=-arch=sm_75        # needs nvcc; Colab T4=75, L4=89, A100=80
    ./build/skewswitch info|test|bench
Run the Colab notebook `notebooks/SkewSwitch_Colab.ipynb`; cell-by-cell guide with expected outputs: `docs/colab_instructions.md`.

## Pipeline (after GPU validation)
    skewswitch bench --grid train --sweep 1 --cpu 0 --out results/raw/train.csv
    python3 scripts/calibrate.py --train results/raw/train.csv          # train rows only -> config/*.cfg
    skewswitch bench --grid eval --thresholds config/thresholds.cfg --model config/cost_model.cfg --out results/raw/eval.csv
    python3 scripts/analyze.py --eval results/raw/eval.csv --model config/cost_model.cfg   # eval rows only

Docs: proposal, methodology (authoritative definitions), architecture (diagrams), experiment_protocol (planned vs executed), literature_survey, submission_checklist. Reports: `reports/` (shared body, IEEE and Springer wrappers; official classes needed to compile).

Paper draft: `reports/common/paper.tex` + `abstract.tex` (shared) with wrappers `reports/ieee/skewswitch_ieee.tex` (IEEEtran) and `reports/springer/skewswitch_springer.tex` (llncs); compile with `pdflatex; bibtex; pdflatex x2`. GPU results are `PENDING` boxes listed in `docs/pending_placeholders.md`.
