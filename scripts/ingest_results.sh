#!/bin/sh
# Ingest skewswitch_results.zip produced on a GPU runtime, regenerate tables, figures and traceability,
# and re-check the key numbers against an independent recomputation.
# Usage: scripts/ingest_results.sh /path/to/skewswitch_results.zip      (run from the repository root)
# Note: the archive is unpacked over the working tree (unzip -o), overwriting results/ and config/ files.
set -e
unzip -o "$1" -d .
python3 scripts/analyze.py --eval results/raw/eval.csv --model config/cost_model.cfg
python3 scripts/analyze_extra.py --eval results/raw/eval.csv --train results/raw/train.csv --calib results/processed/calibration_report.json
[ -f results/raw/omp_t1.csv ] && python3 scripts/omp_scaling.py results/raw/omp_t1.csv results/raw/omp_t2.csv || true
python3 scripts/analyze_v2_eval.py
python3 tests/test_v2_analysis.py
echo "Done: tables in results/tables, figures in results/figures, traceability in docs/results_traceability_v2.md."
