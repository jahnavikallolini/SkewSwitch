# Literature survey — 10 verified in-window papers + background

**Window:** 2021–2026 (five years before the October 2026 submission). **Method:** targeted web searches (about a dozen queries plus a few page fetches: dynamic GPU graphs, skew-aware dynamic graph storage, GPU load balancing,
adaptive/runtime kernel selection) followed by checking the author list / venue / year against the arXiv or publisher/ACM-hosted pages that were returned.
**Reading depth:** abstracts, introductions and (for Seer) the full text were read; for the others, claims below are limited to what the abstracts/first pages state.
Entries flagged **[INCOMPLETE]** have a verified title/venue/year but an author list that must be completed from the publisher page before submission (IEEE style needs all authors up to six).

## Verified references (IEEE format)
[1] P. Pandey, B. Wheatman, H. Xu, and A. Buluç, "Terrace: A hierarchical graph container for skewed dynamic graphs," in *Proc. 2021 Int. Conf. Management of Data (SIGMOD '21)*, Virtual Event, China, Jun. 2021.
[2] Y. Chen *et al.*, "Atos: A task-parallel GPU scheduler for graph analytics," in *Proc. 51st Int. Conf. Parallel Processing (ICPP '22)*, Bordeaux, France, Aug./Sep. 2022. **[INCOMPLETE authors]** (arXiv:2112.00132 carries the title "Atos: A task-parallel GPU dynamic scheduling framework for dynamic irregular computations".)
[3] M. Osama, S. D. Porumbescu, and J. D. Owens, "A programming model for GPU load balancing," in *Proc. 28th ACM SIGPLAN Symp. Principles and Practice of Parallel Programming (PPoPP '23)*, Montreal, QC, Canada, Feb./Mar. 2023, doi: 10.1145/3572848.3577434.
[4] K. J. Concessao *et al.*, "Meerkat: A framework for dynamic graph algorithms on GPUs," arXiv:2305.17813, 2023. **[INCOMPLETE authors; preprint — publication venue not verified]**
[5] R. Krishnan S, V. K. Tavva, and R. Nasre, "GraphVine: A data structure to optimize dynamic graph processing on GPUs," arXiv:2306.08252, 2023 (preprint; publication venue not verified).
[6] H. Gao, X. Liao, Z. Shao, K. Li, J. Chen, and H. Jin, "A survey on dynamic graph processing on GPUs: Concepts, terminologies and systems," *Front. Comput. Sci.*, vol. 18, no. 4, 2024, doi: 10.1007/s11704-023-2656-1.
[7] R. Swann, M. Osama, K. Sangaiah, and J. Mahmud, "Seer: Predictive runtime kernel selection for irregular problems," arXiv:2403.17017, 2024 (preprint; publication venue not verified).
[8] J. Su, C. Hao, S. Sun, H. Zhang, S. Gao, J. Jiang, Y. Chen, C. Zhang, B. He, and M. Guo, "Revisiting the design of in-memory dynamic graph storage," *Proc. ACM Manag. Data*, vol. 3, no. 1 (SIGMOD), art. 70, Feb. 2025.

[9] P. Fuchs, D. Margan, and J. Giceva, "Sortledton: A universal, transactional graph data structure," *Proc. VLDB Endow.*, vol. 15, no. 6, pp. 1173–1186, 2022.
[10] Y. Lin, L. Zou, and X. Su, "Towards sufficient GPU-accelerated dynamic graph management: Survey and experiment," *Proc. VLDB Endow.*, vol. 18, no. 3, pp. 599–612, 2025.

## Background (outside the window; context only)
[B1] D. Merrill, M. Garland, and A. Grimshaw, "Scalable GPU graph traversal," in *Proc. 17th ACM SIGPLAN PPoPP*, Feb. 2012, pp. 117–128 — verified only via its citation inside [7] (listed there among warp-mapped load-balancing schedules); not read directly.
[B2] SEP-Graph (PPoPP 2019): "Finding shortest execution paths for graph processing under a hybrid framework on GPU" — title, venue, year and abstract verified (PPoPP 2019 page); **authors not verified, so not placed in the bibliography.**
Seen but **not cited**: Grapin, PVLDB 18(11):3854–3867, 2025 (out-of-memory GPU streaming graph processing; transfer-focused; authors not verified beyond first author); Teseo (VLDB 2021; title/venue seen, authors not verified). Candidate seen but **not cited** (authors/venue unverified): AutoSAGE, arXiv:2511.17594 (2025), an input-aware CUDA scheduler with a hub-aware "CTA-per-hub" split for sparse GNN kernels.

## Comparison table (only fields stated in the sources read; "n/v" = not verified)
| Ref | Problem | Approach / structure | Parallelisation | Evaluation (as stated) | Key finding (as stated) | Limitation for our purpose | Relevance |
|---|---|---|---|---|---|---|---|
| [1] Terrace | Fast batch updates **and** queries on skewed dynamic graphs | Hierarchical container: a vertex's neighbours live in different structures depending on its degree | CPU, Cilk | n/v (abstract: faster batch insertion vs. prior systems) | Adapts storage to degree skew | CPU; adaptation is per-vertex *storage tier*, not a per-batch choice of update execution | Closest *skew-aware dynamic-graph* prior art |
| [2] Atos | Irregular dynamic graph apps on GPU | Task-parallel dynamic scheduler; users control kernel strategy and granularity | GPU persistent/non-persistent schedulers | BFS, PageRank, coloring vs. BSP | Geomean 3.44x / 2.1x / 2.77x over a BSP GPU baseline | Targets traversal/analytics, not update batches | GPU load balancing; configurable kernel strategy |
| [3] Osama et al. | GPU load balancing for irregular problems | Abstraction separating work *mapping* from work *execution*; static and dynamic schedules (incl. thread/warp/block-level) | GPU | n/v | Reusable load-balancing schedules | Not specific to graph updates | Justifies thread/warp/block schedule family |
| [4] Meerkat | Dynamic graph algorithms on GPU | Hash-table neighbourhoods (builds on SlabGraph/SlabHash); iteration primitives | Warp-cooperative GPU | vs. Hornet; BFS/SSSP/TC/WCC/PR | 12.6x / 12.94x / 6.1x faster than Hornet for query / insert / delete | One representation and one execution model for all batches; notes that load imbalance in dynamic algorithms *varies across structural updates* | Strongest GPU dynamic baseline; motivates our problem |
| [5] GraphVine | Fast batch updates + low GPU memory | New GPU dynamic graph data structure | GPU | batch insert/delete, init time, memory | Reports large speedups in insert/delete and init vs. prior structures (abstract) | Single update mechanism (per abstract) | GPU baseline/comparison point |
| [6] Gao et al. | Survey of GPU dynamic graph processing | Taxonomy of graph *updating* and *computing* methods | – | survey | Challenges and future directions | Survey (abstract-level reading) | Positions SkewSwitch in the update-method taxonomy |
| [7] Seer | Choosing the best GPU kernel at runtime for irregular inputs | Decision-tree selector; accounts for **feature-collection cost** and preprocessing amortisation; compares with an **Oracle** | GPU (AMD MI100, ROCm) | SpMV on SuiteSparse; 80/20 split | Selector approaches Oracle; 2x over best single kernel | SpMV, not update batches; whole-input (not partitioned) selection; decision tree rather than time regression | Methodological template for selector + oracle + overhead accounting |
| [9] Sortledton | Universal transactional dynamic graph structure | Sorted-set neighbourhoods, multi-versioned, transactional (per abstract) | CPU, concurrent | n/v | Millions of transactional updates/s; 1.22x of CSR on common workloads, 2.1x CSR memory (abstract) | CPU; transactional focus | CPU update-throughput reference |
| [10] Lin et al. | Unified model and evaluation of GPU dynamic graph management | Conceptual model (components, primitives, optimisation choices); six GPU systems evaluated/extended | GPU | unified metrics and workloads (per abstract) | Hashing-based systems perform best for graph updates but may not suit all applications | Compares systems; does not propose per-batch kernel selection (per abstract) | Strongest evidence for what GPU update baselines look like |
| [8] Su et al. | What drives performance in in-memory dynamic graph storage | Common abstraction + test framework over 5 DGS systems, CSR and AdjLst as references | CPU, concurrency control studied | 8 real-world graphs | Memory overhead 3.3–10.8x (Aspen) vs. CSR; designs often ignore modern memory-access effects | CPU | Evidence that container design dominates update/scan cost |

## Prior-work check (requested): does a comparable technique already exist?
| Technique | Exists? | Evidence |
|---|---|---|
| Runtime kernel selection with oracle comparison and feature-cost accounting | **Yes** (SpMV) | Seer [7] |
| Degree-based thread/warp/block assignment | **Yes** (traversal, general schedules) | Merrill et al. [B1] (via [7]), Osama et al. [3] |
| Skew-aware adaptation of a dynamic graph | **Yes** (CPU storage tiers by degree) | Terrace [1] |
| Per-iteration adaptive execution modes on GPU | **Yes** (traversal) | SEP-Graph [B2] (authors unverified) |
| Hub-aware CTA-per-hub split | **Seen** (sparse GNN kernels, preprint) | AutoSAGE (not cited) |
| GPU dynamic-graph update path with one fixed mechanism | **Yes** | Meerkat [4], GraphVine [5], systems in [6], [10] |
| Per-batch kernel selection **and** per-source decomposition on a GPU delta-log update path, with held-out evaluation and offline oracle | **Not found** in the sources read | limited search; abstract-level reading for most; may exist |

## What the survey does and does not support
Supported by the sources read:
1. GPU dynamic-graph frameworks that we read about ([4], [5]) describe **one** update mechanism per system; [4] explicitly notes load imbalance in dynamic algorithms may vary across structural updates.
2. Skew-aware adaptation exists for dynamic graphs on the **CPU** and acts on per-vertex **storage** ([1]).
3. Runtime selection among GPU kernels with oracle comparison and explicit feature-cost accounting exists for **SpMV** ([7]); per-iteration adaptive execution exists for GPU graph **traversal** (SEP-Graph [B2]); thread/warp/block schedules are an established family ([3], [B1]).

**Therefore the novelty we may claim is narrow:** applying contention-aware, *per-batch* selection **and per-source decomposition of an update batch** to a GPU delta-log update path, measured against fixed kernels and an offline oracle, with held-out evaluation. We do **not** claim that degree/contention bucketing into thread/warp/block work is new — it parallels established schedules. The hybrid decomposition may well fail to beat the best single kernel; that is a hypothesis to test (RQ3).

**Search limits (must be stated in the report):** about a dozen queries and a few page fetches; full texts of [1]–[6], [8] were not read; GPU dynamic-graph systems other than Meerkat/GraphVine (e.g., slab-hash and paged designs from before 2021) were seen only in passing. The sentence "we found no prior GPU dynamic-graph update system that selects kernels per batch" is only defensible in that qualified form.

## Still open for the survey
- Verify authors for Teseo, Grapin, SEP-Graph, AutoSAGE if they are to be cited.
- Complete the author lists for [2] and [4]; confirm publication venues of [4], [5], [7] (replace arXiv citations if published).
- Read [4] in full for any skew/hot-vertex handling; skim [6] for coverage of update-strategy adaptivity.
- Optional extra in-window papers (not required to reach 8): GPU atomic-contention/histogramming work; hybrid CPU–GPU streaming updates.
