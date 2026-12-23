#!/bin/sh
# Ingest skewswitch_results.zip produced on a GPU runtime and regenerate tables, figures and BOTH papers.
# Usage: scripts/ingest_results.sh /path/to/skewswitch_results.zip      (run from the repository root)
set -e
unzip -o "$1" -d .
python3 scripts/analyze.py --eval results/raw/eval.csv --model config/cost_model.cfg
python3 scripts/analyze_extra.py --eval results/raw/eval.csv --train results/raw/train.csv --calib results/processed/calibration_report.json
[ -f results/raw/omp_t1.csv ] && python3 scripts/omp_scaling.py results/raw/omp_t1.csv results/raw/omp_t2.csv || true
python3 scripts/make_cpu_table.py > /dev/null
python3 scripts/make_gpu_tex.py
for d in ieee springer; do (cd reports/$d && f=$(ls *.tex) && b=${f%.tex} && pdflatex -interaction=nonstopmode $f && bibtex $b && pdflatex -interaction=nonstopmode $f && pdflatex -interaction=nonstopmode $f) ; done
echo "Now write reports/common/analysis_R1.tex ... analysis_R11.tex (interpretation against the generated tables), rewrite the abstract/conclusion, and rerun."
