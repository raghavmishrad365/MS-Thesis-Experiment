"""Deterministic reference attribution for every test instance.

Usage (from code/):  uv run python scripts/build_reference.py [--dataset online_shoppers|dry_bean|all]

Writes outputs/reference/<dataset>_reference.jsonl (one record per test instance: prediction,
SHAP values, full |SHAP| ranking, top-five list, sign per feature, genuine-driver sets at the
5 percent threshold and the 2.5 and 10 percent sensitivity thresholds) and a summary JSON.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import load_config  # noqa: E402
from thesis.reference import build_reference  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all", choices=["online_shoppers", "dry_bean", "all"])
    args = ap.parse_args()
    cfg = load_config()
    names = ["online_shoppers", "dry_bean"] if args.dataset == "all" else [args.dataset]
    for name in names:
        s = build_reference(name, cfg)
        print(f"{name}: {s['n_instances']} instances; additivity max {s['additivity']['max_abs_residual']:.2e}; "
              f"predicted {s['predicted_label_counts']}")
        for t, d in s["genuine_set_size_distribution"].items():
            print(f"  genuine set size at {t}: mean {d['mean']:.2f} median {d['median']:.0f} min {d['min']} max {d['max']} counts {d['counts']}")
        print(f"  written outputs/reference/{s['records_file']}")


if __name__ == "__main__":
    main()
