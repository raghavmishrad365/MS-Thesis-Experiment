#!/bin/bash
# Pre-freeze smoke test of the Dry Bean prompt, label template and parser (2 October 2026): both models at FP16,
# both prompt kinds, 7 test instances outside the Dry Bean core set (one per predicted class). Never scored in the study.
# Usage (from code/): bash scripts/run_drybean_smoke.sh > outputs/logs/_drybean_smoke.out 2>&1
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
SET=outputs/validation/instances_drybean_smoke.json
echo "=== start $(date)"
for m in phi3_mini llama3_8b; do
  $PY scripts/run_generation.py --dataset dry_bean --model $m --precision FP16 --instances $SET --kind both
done
echo "=== done $(date)"
