#!/usr/bin/env python3
"""Generates docs/figures/architecture.png and flowchart.png (matplotlib only). Diagrams describe the IMPLEMENTED design."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def box(ax, x, y, w, h, text, fc, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)
def arrow(ax, p, q, label=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1, color="#333"))
    if label: ax.text((p[0] + q[0]) / 2 + 0.01, (p[1] + q[1]) / 2 + 0.012, label, fontsize=6.5, color="#555")

# ---------------- architecture ----------------
fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.add_patch(plt.Rectangle((0.01, 0.52), 0.98, 0.46, fc="#eef4ff", ec="#6c8ebf", lw=1.2)); ax.text(0.02, 0.95, "HOST (C++17 + OpenMP)", fontsize=9, weight="bold")
ax.add_patch(plt.Rectangle((0.01, 0.02), 0.98, 0.46, fc="#f3ffee", ec="#82b366", lw=1.2)); ax.text(0.02, 0.45, "DEVICE (CUDA)", fontsize=9, weight="bold")
box(ax, 0.03, 0.78, 0.14, 0.12, "Graph + update\ngenerators\n(OpenMP, seeded)", "#fff")
box(ax, 0.21, 0.78, 0.14, 0.12, "count_by_source /\ngroup_by_source\n(OpenMP)", "#fff")
box(ax, 0.39, 0.78, 0.16, 0.12, "Skew detector\nB, distinct, max, avg,\nGini, contention_est,\nbase degree", "#fff", 7)
box(ax, 0.59, 0.78, 0.18, 0.12, "Selector\nrule-based | cost model\n(trained on TRAIN split)", "#ffe8c8")
box(ax, 0.81, 0.78, 0.16, 0.12, "partition_batch\ncold | warm | hot\n(per-source class)", "#ffe8c8")
box(ax, 0.21, 0.56, 0.22, 0.12, "LogLayout\ncapacity plan + relocation\n(reserve before launch)", "#fff")
box(ax, 0.47, 0.56, 0.22, 0.12, "CPU baselines\nsequential | OpenMP\n(DeltaGraph ref)", "#fff")
box(ax, 0.73, 0.56, 0.23, 0.12, "Validation\nstd::set reference, BFS,\nlogical_edges() equality", "#fff")
box(ax, 0.05, 0.28, 0.2, 0.12, "Kernel A  thread-centric\n1 thread / update\natomicAdd(tail[src])", "#fff")
box(ax, 0.29, 0.28, 0.2, 0.12, "Kernel B  warp-cooperative\n1 warp / source group\nno slot atomics", "#fff")
box(ax, 0.53, 0.28, 0.22, 0.12, "Kernel C  block-cooperative\n1 block / 1024-update chunk\nshared-mem dedupe, 1 atomic/chunk", "#fff", 7.5)
box(ax, 0.79, 0.28, 0.17, 0.12, "GPU BFS\n(on compacted CSR)", "#fff")
box(ax, 0.05, 0.08, 0.5, 0.12, "Per-source delta LOG  pool[seg_off[u] + slot] = (dst, seq<<1|op)\n logical edge = record with max seq per edge, else CSR base", "#fff")
box(ax, 0.6, 0.08, 0.36, 0.12, "Immutable CSR base  +  compact_in_place()\n(explicit compaction only)", "#fff")
for p, q in [((0.17, 0.84), (0.21, 0.84)), ((0.35, 0.84), (0.39, 0.84)), ((0.55, 0.84), (0.59, 0.84)), ((0.77, 0.84), (0.81, 0.84))]: arrow(ax, p, q)
arrow(ax, (0.32, 0.78), (0.32, 0.68)); arrow(ax, (0.32, 0.56), (0.32, 0.485)); ax.annotate("", xy=(0.5, 0.40), xytext=(0.5, 0.56), arrowprops=dict(arrowstyle="-|>", lw=0)); arrow(ax, (0.015, 0.52), (0.015, 0.48)); ax.text(0.34, 0.50, "H2D: batch buffers (cold | grouped warm | grouped hot + chunk prefix), then kernel launch", fontsize=7, color="#555", va="center")
arrow(ax, (0.15, 0.28), (0.25, 0.20)); arrow(ax, (0.39, 0.28), (0.35, 0.20)); arrow(ax, (0.64, 0.28), (0.5, 0.20)); arrow(ax, (0.58, 0.14), (0.60, 0.14), "fold")
ax.set_title("SkewSwitch architecture (hybrid mode runs A, B, C on three CUDA streams over disjoint sources)", fontsize=10)
fig.savefig("docs/figures/architecture.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------------- flowchart ----------------
steps = ["Incoming batch of updates (src,dst,op)", "Drop invalid updates; per-source counts  c_s  (OpenMP histogram)",
         "Features: B, distinct, max c_s, Gini, contention_est, base degree", "Selector / classifier  (thresholds & model trained on TRAIN split only)",
         "Mode?", "Reserve capacity: used+c_s <= cap ?  else relocate (geometric growth)", "Upload batch buffers (H2D)", "Launch kernel(s) on stream(s)",
         "Sync; commit seq range; (optionally compact_in_place if seq/capacity exhausted)", "Validate (test mode only): logical_edges() == CPU reference; BFS == reference", "Record CSV row: prep, reserve, h2d, kernel, selector, total"]
fig, ax = plt.subplots(figsize=(8, 11)); ax.set_xlim(0, 1); ax.set_ylim(0, len(steps) * 1.25 + 1.6); ax.axis("off")
y = len(steps) * 1.25 + 0.8
for i, s in enumerate(steps):
    if s == "Mode?":
        ax.add_patch(plt.Polygon([[0.5, y + 0.55], [0.82, y + 0.1], [0.5, y - 0.35], [0.18, y + 0.1]], fc="#ffe8c8", ec="#333")); ax.text(0.5, y + 0.1, "single kernel  vs  hybrid", ha="center", va="center", fontsize=8)
        ax.text(0.04, y + 0.1, "single:\nA | B | C\n(one kernel,\nwhole batch)", fontsize=7, va="center"); ax.text(0.86, y + 0.1, "hybrid:\ncold->A\nwarm->B\nhot->C\n(3 streams)", fontsize=7, va="center")
        ax.annotate("", xy=(0.5, y - 0.55), xytext=(0.5, y - 0.35), arrowprops=dict(arrowstyle="-|>")); y -= 1.25; continue
    box(ax, 0.1, y - 0.3, 0.8, 0.6, s, "#eef4ff" if i < 4 else ("#f3ffee" if i in (6, 7) else "#fff"), 8.5)
    if i < len(steps) - 1 and steps[i + 1] != "Mode?": ax.annotate("", xy=(0.5, y - 0.65), xytext=(0.5, y - 0.3), arrowprops=dict(arrowstyle="-|>"))
    elif i < len(steps) - 1: ax.annotate("", xy=(0.5, y - 0.35 - 0.0), xytext=(0.5, y - 0.3), arrowprops=dict(arrowstyle="-|>"))
    y -= 1.25
ax.set_title("SkewSwitch execution flow (per batch)", fontsize=11)
fig.savefig("docs/figures/flowchart.png", dpi=170, bbox_inches="tight"); plt.close(fig)
print("ok")
