"""Capability anchor (WikiText-2 perplexity) at one precision level.

Usage (from code/):
  uv run python scripts/run_anchor.py --model phi3_mini --precision INT4
  uv run python scripts/run_anchor.py --model llama3_8b --precision FP16 --site colab --n-gpu-layers -1
  uv run python scripts/run_anchor.py --model phi3_mini --precision INT4 --n-windows 2   # quick check only

Appends the record to outputs/results/anchor/capability_anchor.json, or capability_anchor_colab.json with
--site colab (one entry per model and precision). A record made with fewer windows than the config is marked
partial and must be rerun.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.anchor import append_record, perplexity  # noqa: E402
from thesis.data import load_config  # noqa: E402
from thesis.generation import kv_overrides_for, model_file_for  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["phi3_mini", "llama3_8b"])
    ap.add_argument("--precision", required=True, choices=["FP16", "INT8", "INT4"])
    ap.add_argument("--site", default="local", choices=["local", "colab"])
    ap.add_argument("--n-threads", type=int, default=None)
    ap.add_argument("--n-gpu-layers", type=int, default=None)
    ap.add_argument("--n-windows", type=int, default=None)
    ap.add_argument("--models-dir", default=None)
    args = ap.parse_args()
    cfg = load_config()
    rt = cfg["generation"]["runtime"]
    n_threads = args.n_threads if args.n_threads is not None else rt["n_threads_local"]
    n_gpu = args.n_gpu_layers if args.n_gpu_layers is not None else rt["n_gpu_layers_local"]
    path = model_file_for(cfg, args.model, args.precision, Path(args.models_dir) if args.models_dir else None)
    rec = perplexity(path, cfg, n_threads, n_gpu, args.site, args.n_windows, kv_overrides=kv_overrides_for(cfg, args.model))
    rec["partial"] = bool(args.n_windows and args.n_windows < cfg["capability_anchor"]["n_windows"])
    out = append_record(args.model, args.precision, rec, site=args.site)
    print(f"{args.model} {args.precision}: perplexity {rec['perplexity']:.3f} over {rec['n_tokens_scored']} tokens "
          f"({rec['n_windows']} windows, {rec['scoring_seconds']} s, {rec['tokens_per_second']} tok/s){' PARTIAL' if rec['partial'] else ''}; written {out.name}")


if __name__ == "__main__":
    main()
