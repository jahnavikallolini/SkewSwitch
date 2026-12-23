# UPDATE (after the Colab upload)
The authoring environment still has no GPU (evidence below). However, a real **Tesla T4** run of an **early core-scope snapshot** (Kernels A, B, default-threshold selector) has been supplied and analysed: see `docs/evidence_audit.md`, `results/gpu_t4_v1/`. What remains blocked is GPU execution of everything added after that snapshot (Kernel C, hybrid, cost model, calibration/evaluation, newer workloads, 170-check suite).

# GPU execution blocker (evidence: `results/logs/gpu_probe.log`, `no_gpu_commands.log`, `nvcc_build.log`)
**Result: GPU execution was not possible in the authoring environment. No GPU experiment was run.**

| Route tried | Evidence | Outcome |
|---|---|---|
| Local GPU | no `/dev/nvidia*`, no `/dev/dri`, `nvidia-smi` absent, no `/proc/driver/nvidia`; PCI vendors seen: `0x1af4` (virtio), `0x8086` (Intel) only | none |
| CUDA driver | `skewswitch info`: "CUDA driver version is insufficient for CUDA runtime version" | none |
| Compile-only CUDA | nvcc 12.0 (+ g++-12 host): all four `.cu` units compile with no warnings (`nvcc_build.log`) | compile OK, **no execution possible** |
| Google Colab | `colab.research.google.com` → HTTP 000 (unreachable); also needs an interactive Google login | blocked |
| Other GPU services (Kaggle, Lightning, RunPod, Vast, Modal, Hugging Face, Lambda, Paperspace, Replicate) | all HTTP 000 | blocked |
| Reachable hosts | only GitHub and PyPI/apt mirrors (allow-listed egress); no GPU CI runner reachable; no credentials/tokens in the environment | none |
| Tools | session tools: shell, file view/edit, read-only web search/fetch, artifact publishing; no browser, no remote-execution tool | none |
| CPU emulation of CUDA | deliberately **not** used as GPU evidence (host emulation tests are labelled as such) | n/a |

Second blocker (R9): the environment exposes 1 usable CPU core (`nproc`=1), so OpenMP scaling at 1 and 2 threads cannot be measured meaningfully.

## Minimal action that unblocks everything
Open `notebooks/SkewSwitch_Colab.ipynb` on a Colab GPU runtime, run Cells 1–16 (one upload of `SkewSwitch_final.zip`), and return `skewswitch_results.zip`. Then `scripts/ingest_results.sh skewswitch_results.zip` regenerates all tables, figures, the paper's results section and both PDFs; interpretation text is then written against the real numbers.
