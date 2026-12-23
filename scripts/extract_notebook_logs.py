#!/usr/bin/env python3
"""Deterministically extract the recorded cell outputs of the Colab run into text logs and a parsed evidence.json.
  python3 scripts/extract_notebook_logs.py results/gpu_t4_v1/notebook/skewswitch_colab.ipynb results/gpu_t4_v1/logs
Only values literally present in the notebook outputs are parsed; nothing is inferred."""
import json, re, sys, os
nb_path, outdir = sys.argv[1], sys.argv[2]; os.makedirs(outdir, exist_ok=True)
nb = json.load(open(nb_path)); texts = []
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    out = ""
    for o in c.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain") or ""
        out += "".join(t) if isinstance(t, list) else t
    texts.append(out); open(os.path.join(outdir, f"colab_cell{i}_output.txt"), "w").write(out)
full = "\n".join(texts); ev = {}
m = re.search(r"^(Tesla [^,]+|[^,\n]+), (\d+\.\d+), (\d+) MiB, ([\d.]+)$", full, re.M); ev["gpu_name"], ev["compute_cap"], ev["mem_mib_smi"], ev["driver_smi"] = m.groups()
ev["nvcc"] = re.search(r"Cuda compilation tools, release ([\d.]+), (V[\d.]+)", full).groups(); ev["gxx"] = re.search(r"g\+\+ \(([^)]*)\) ([\d.]+)", full).group(2)
ev["nproc"] = int(re.search(r"^(\d+)\nModel name", full, re.M).group(1)); ev["cpu_model"] = re.search(r"Model name:\s+(.*)", full).group(1).strip()
g = re.search(r"GPU: (.*?) \| cc ([\d.]+) \| (\d+) MiB \| (\d+) SMs \| CUDA runtime (\d+) \| driver (\d+)", full); ev["gpu_info"] = dict(zip(["name", "cc", "mem_mib", "sms", "cuda_runtime", "cuda_driver_api"], g.groups()))
ev["omp_threads"] = int(re.search(r"omp threads \(max\) = (\d+), using (\d+)", full).group(2)); ev["omp"] = re.search(r"OpenMP (\d+)", full).group(1)
ev["nvcc_command"] = re.search(r"^nvcc .*$", full, re.M).group(0)
ev["cpu_tests"] = [int(x) for x in re.findall(r"RESULT: (\d+) checks passed, 0 failed", texts[2])]; ev["cpu_suites"] = re.findall(r"=== (\w+) ===", texts[2])
ev["gpu_checks"] = re.findall(r"RESULT: (\d+) GPU checks passed, (\d+) failed", texts[4])[0]; ev["gpu_checks"] = [int(x) for x in ev["gpu_checks"]]
ev["racecheck_summary"] = re.search(r"RACECHECK SUMMARY: (.*)", texts[5]).group(1); ev["memcheck_summary"] = re.search(r"ERROR SUMMARY: (.*)", texts[5]).group(1)
ev["sanitizer_gpu_checks_under_tool"] = [int(x) for x in re.findall(r"RESULT: (\d+) GPU checks passed", texts[5])]
ev["bench_graph"] = re.search(r"graph: n=(\d+) m=(\d+)", texts[6]).groups(); ev["bench_done_lines"] = re.findall(r"done (\w+) B=(\d+)", texts[6]); ev["bench_command"] = re.search(r'sh\("(\./build/skewswitch bench[^"]*)"', "".join(nb["cells"][6]["source"])).group(1)
json.dump(ev, open(os.path.join(outdir, "evidence.json"), "w"), indent=2); print(json.dumps(ev, indent=1)[:1800])
