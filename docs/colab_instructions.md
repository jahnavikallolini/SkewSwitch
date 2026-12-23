# Running the notebook on Colab — by code cell (14 code cells; markdown cells are headings)
Prep: Runtime → Change runtime type → **GPU**; upload `SkewSwitch_final.zip` when asked (code cell 2); keep the tab open. **Stop rule:** if cell 5 shows any `FAIL`/`fatal`, skip cells 7+ and send `results/logs/*`.
| # | Cell | Expected output | Common failures → action |
|---|---|---|---|
| 1 | Diagnostics | GPU name, compute capability, nvcc 12.x, g++, `nproc`, `compute capability -> sm_XX` | `No GPU runtime` → switch runtime type |
| 2 | Get code + hardware capture | file picker; `%cd SkewSwitch`; writes `results/raw/hardware_gpu_host.txt` | nested folder → `%cd SkewSwitch` again |
| 3 | CPU tests (`make test_all`) | `RESULT:` lines 63, 37, 9, 129, 30 and the 30-check workflow suite, all `0 failed` (log: `results/logs/cpu_tests.log`) | any FAIL/compile error → send log |
| 4 | Build GPU binary + `info` | `GPU: <name> \| cc X.Y \| … MiB \| N SMs \| CUDA runtime … \| driver …` | `Unsupported gpu architecture` → send `CC` + nvcc version; `error:` → send text |
| 5 | GPU correctness | `RESULT: 170 GPU checks passed, 0 failed` (log: `results/logs/gpu_test.log`) | `FAIL: <tag>`, `fatal: CUDA error`, `INTERNAL: device tail exceeds reserved capacity` → send immediately (real bug) |
| 6 | racecheck + memcheck (`--quick 1`) | `RACECHECK SUMMARY: 0 hazards`; `ERROR SUMMARY: 0 errors` (logs saved). racecheck covers shared memory only | >20 min → interrupt and tell me |
| 7 | Smoke benchmark | `wrote results/raw/smoke.csv`, header + rows | `fatal:` → send |
| 8 | TRAIN benchmark (+hybrid 3×3 sweep) | 54 `done …` lines, `results/raw/train.csv` | too slow → `--reps 2` |
| 9 | Calibrate (train only) | JSON report; `config/thresholds.cfg`, `config/cost_model.cfg` (`trained_on = train`) | `not enough train rows` → cell 8 incomplete |
| 10 | EVAL benchmark (held-out; run once) | 36 `done …` lines, `results/raw/eval.csv` | `refusing eval` → rerun cell 9. **Never retune after seeing eval** |
| 11 | Analysis (`analyze.py`, `analyze_extra.py`) | tables/figures in `results/tables`, `results/figures` | `expected only split='eval'` → wrong CSV |
| 12 | R8 mixed (60% insert): own train → calibrate → eval | `results/mixed/…` | as above |
| 13 | OpenMP scaling T=1,2 | speedup/efficiency table | Colab has ~2 vCPUs: do not extrapolate |
| 14 | Package | downloads `skewswitch_results.zip` | – |
## Then
Return `skewswitch_results.zip`. `scripts/ingest_results.sh skewswitch_results.zip` unpacks the archive, regenerates the tables, figures and traceability, and re-checks the key numbers with `tests/test_v2_analysis.py`.
