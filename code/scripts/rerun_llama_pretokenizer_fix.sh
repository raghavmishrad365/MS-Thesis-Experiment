#!/bin/bash
# Re-runs every Llama-3-8B pre-freeze run after the pre-tokenizer fix of 1 October 2026
# (configs/experiment.yaml models.llama3_8b.kv_overrides).
# Superseded logs are kept under outputs/logs/_superseded_* and outputs/results/scores/_superseded/.
# Usage (from code/): bash scripts/rerun_llama_pretokenizer_fix.sh > outputs/logs/_rerun_llama_pretok.out 2>&1
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
echo "=== start $(date)"
echo "=== Llama FP16 pilot explanations (first 30 of the pilot pool, as before)"
$PY scripts/run_generation.py --dataset online_shoppers --model llama3_8b --precision FP16 --instances pilot --kind explanation --limit 30
echo "=== Llama FP16 label check v0.3 (10 pilot instances)"
$PY scripts/run_generation.py --dataset online_shoppers --model llama3_8b --precision FP16 --instances outputs/validation/instances_labelcheck_v03.json --kind label
echo "=== scoring the Llama pilot"
$PY scripts/score_condition.py --dataset online_shoppers --model llama3_8b --precision FP16 --instances pilot
echo "=== Llama anchors"
for p in INT4 INT8 FP16; do $PY scripts/run_anchor.py --model llama3_8b --precision $p; done
echo "=== done $(date)"
