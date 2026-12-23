#!/usr/bin/env python3
"""Generates SYNTHETIC benchmark CSVs ONLY to test scripts/calibrate.py and scripts/analyze.py mechanics.
Timings come from an invented formula, NOT from any GPU. The gpu column says SYNTHETIC-FIXTURE and the scripts
refuse such input unless --allow-synthetic is passed; outputs are stamped SYNTHETIC."""
import sys, itertools, numpy as np
rng = np.random.default_rng(0)
def gen(split, path, cases, Bs, gseed):
    rows = ["split,gpu,workload,hot,hot_fraction,zipf,insert_fraction,graph_seed,n,m,batch_size,trial,batch_idx,strategy,chosen,prep_ms,reserve_ms,h2d_ms,kernel_ms,selector_ms,total_ms,relocated,n_cold,n_warm,n_hot,distinct_sources,max_per_source,gini,contention_est,mean_base_degree,threads"]
    for (w, hot, frac, z), B in itertools.product(cases, Bs):
        for trial in range(3):
            for j in range(4):
                p = frac if w in ("hotspot", "mixed") else 0.0
                maxc = max(2, B * (p / max(hot, 1)) + B / 1e5); distinct = max(1, int(min(B, 1e5) * (1 - p) + hot)); cont = max(1.0, (maxc ** 2 * max(hot, 1) * (p > 0) + B * (1 - p) ** 2 * B / 1e5) / B)
                gini = min(0.99, p * 0.9); thr = 0.02 + B * 5e-6 * (1 + 0.002 * cont) ; warp = 0.15 + B * 4e-6 * (1 + 0.0004 * maxc); blk = 0.4 + B * 3.5e-6 * (1 + 0.00005 * maxc)
                t = {"thread": thr, "warp": warp, "block": blk}
                feat = f"{distinct},{int(maxc)},{gini:.4f},{cont:.3f},8.0"
                def row(name, chosen, tot, kern, sel=0.0, nc=0, nw=0, nh=0):
                    tot_ = tot * rng.lognormal(0, 0.03)
                    rows.append(f"{split},SYNTHETIC-FIXTURE,{w},{hot},{frac},{z},1.0,{gseed},100000,800000,{B},{trial},{j},{name},{chosen},0.1,0.0,0.1,{kern:.4f},{sel:.4f},{tot_+sel:.4f},0,{nc},{nw},{nh},{feat},1")
                for s, v in t.items(): row(s, "-", v + 0.3, v)
                row("cpu_seq", "-", B * 4e-4, 0); row("cpu_omp", "-", B * 3e-4, 0)
                best = min(t, key=t.get); worse = "thread" if cont < 4 else "warp"
                row("fixed_thr", worse, t[worse] + 0.3, t[worse], 0.05); row("rule", best, t[best] + 0.3, t[best], 0.05); row("model", best, t[best] + 0.3, t[best], 0.08)
                row("hybrid", "-", min(t.values()) * 0.9 + 0.5, min(t.values()) * 0.9, 0.0, int(B * (1 - p)), int(B * p * 0.3), int(B * p * 0.7))
                if split == "train":
                    for ww, bb in itertools.product((4, 16, 64), (512, 2048, 8192)): row(f"hybrid_w{ww}_b{bb}", "-", min(t.values()) * (0.9 + 0.01 * ww / 16 + 0.02 * bb / 8192) + 0.5, 0.1)
    open(path, "w").write("\n".join(rows) + "\n")
out = sys.argv[1]
gen("train", f"{out}/synthetic_train.csv", [("uniform", 0, 0, 0), ("powerlaw", 0, 0, 1.2), ("hotspot", 1, 0.9, 0), ("hotspot", 16, 0.6, 0), ("hotspot", 256, 0.3, 0), ("mixed", 16, 0.9, 0)], [10000, 100000, 1000000], 1)
gen("eval", f"{out}/synthetic_eval.csv", [("uniform", 0, 0, 0), ("powerlaw", 0, 0, 1.5), ("hotspot", 4, 0.99, 0), ("hotspot", 64, 0.45, 0), ("hotspot", 1024, 0.75, 0), ("mixed", 4, 0.9, 0)], [30000, 300000], 2)
