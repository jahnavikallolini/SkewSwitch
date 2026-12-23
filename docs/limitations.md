# Limitations (final)
* One Tesla T4 in one Colab session, a 2-vCPU host (all preprocessing is host-side), synthetic uniform random digraphs with nearly constant mean degree; evaluation batch sizes 3e4 and 3e5 (training 1e4–1e6); streams up to 40% deletions.
* No second GPU type, no real dataset (no loader), no repetition across sessions, no OpenMP beyond T=2.
* Calibrated rule degenerated to always-A; the degree feature of the cost model is unidentifiable; hybrid thresholds from a 3×3 sweep.
* Sanitizers: racecheck covers shared memory (Kernel C only); no tool detects global-memory races; sanitizer runs at reduced sizes.
* No hardware counters; mechanism explanations are hypotheses.
* GPU BFS validates updates on a compacted CSR, not delta-aware queries; PageRank not implemented.
* Literature: 10 verified in-window papers, two with incomplete author lists, three arXiv-only; novelty statement based on a limited search.
