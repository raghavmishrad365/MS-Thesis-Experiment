"""Run one condition (dataset, model, precision) for one instance set and one or both prompt kinds.

Usage (from code/), examples:
  uv run python scripts/run_generation.py --dataset online_shoppers --model phi3_mini --precision FP16 --instances pilot
  uv run python scripts/run_generation.py --dataset online_shoppers --model llama3_8b --precision INT8 --instances core --kind both
  uv run python scripts/run_generation.py ... --limit 5            # first five ids only (smoke)
  uv run python scripts/run_generation.py ... --site colab --n-gpu-layers -1

Runs are resumable: an
instance id already present in the log is skipped, so a crash or a Colab timeout loses
nothing. One log file per condition and prompt kind under outputs/logs/. Every parameter
comes from configs/experiment.yaml; the command line only chooses the condition, the
instance set, the site and the thread or GPU-layer counts, which affect speed only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import ConditionRun  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["online_shoppers", "dry_bean"])
    ap.add_argument("--model", required=True, choices=["phi3_mini", "llama3_8b"])
    ap.add_argument("--precision", required=True, choices=["FP16", "INT8", "INT4", "BNB8", "BNB4", "HF16"],
                    help="BNB8, BNB4 = bitsandbytes cross-check on Colab; HF16 = the same transformers path unquantized; see thesis.hf_engine")
    ap.add_argument("--instances", default="core", help="core | pilot | crosscheck | path to an instances json")
    ap.add_argument("--kind", default="both", choices=["both", "explanation", "label"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=None, help="at most this many not-yet-done instances per prompt kind (chunked Colab sessions)")
    ap.add_argument("--site", default="local", choices=["local", "colab"])
    ap.add_argument("--n-threads", type=int, default=None)
    ap.add_argument("--n-gpu-layers", type=int, default=None)
    ap.add_argument("--models-dir", default=None, help="override the models directory (Colab)")
    args = ap.parse_args()

    cfg = load_config()
    kinds = ["explanation", "label"] if args.kind == "both" else [args.kind]
    results = {}
    for kind in kinds:
        run = ConditionRun(args.dataset, args.model, args.precision, args.instances, kind, args.site, cfg,
                           n_threads=args.n_threads, n_gpu_layers=args.n_gpu_layers,
                           models_dir=Path(args.models_dir) if args.models_dir else None)
        results[kind] = run.run(limit=args.limit, max_new=args.max_new)
        print(json.dumps(results[kind]), flush=True)
    # one summary file per site, so pushes from Colab never conflict with local commits
    summary_path = OUTPUTS_DIR / "logs" / ("_run_summaries.jsonl" if args.site == "local" else f"_run_summaries_{args.site}.jsonl")
    with open(summary_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"dataset": args.dataset, "model": args.model, "precision": args.precision,
                             "instances": args.instances, "site": args.site, "results": results}) + "\n")


if __name__ == "__main__":
    main()
