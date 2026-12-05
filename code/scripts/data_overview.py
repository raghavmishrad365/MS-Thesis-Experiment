"""Data overview: exploratory facts and preparation steps of both datasets, from the files.

Usage (from code/):  uv run python scripts/data_overview.py

Written on 15 October 2026 (dataset, exploratory analysis and data preparation at a high level). Reads the raw data files, the split manifests, the classifier results, the
reference summaries and the instance files, and writes outputs/results/data_overview.json. The feature types follow
the encoding decision of 27 August 2026 in src/thesis/classifier.py (Month, VisitorType and Weekend encoded; the
integer-coded OperatingSystems, Browser, Region and TrafficType kept as integers: seven categorical features).
Nothing is typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

RES = OUTPUTS_DIR / "results"
CATEGORICAL = {"online_shoppers": ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"],
               "dry_bean": []}
RAW = {"online_shoppers": lambda: pd.read_csv(EXPERIMENTS_DIR / "data" / "raw" / "online_shoppers_intention.csv"),
       "dry_bean": lambda: pd.read_excel(EXPERIMENTS_DIR / "data" / "raw" / "Dry_Bean_Dataset.xlsx")}


def best_auc(candidate: dict) -> float:
    """Validation AUC of the candidate's best configuration (the selection metric of the pilot)."""
    return float(candidate["best_validation"]["auc"])


def main() -> None:
    out = {}
    for ds in ("online_shoppers", "dry_bean"):
        man = json.loads((EXPERIMENTS_DIR / "data" / "processed" / ds / "manifest.json").read_text(encoding="utf-8"))
        raw = RAW[ds]()
        feats = [c for c in man["columns"] if c != man["target"]]
        dist = man["class_distribution"]
        n = sum(dist.values())
        ref = json.loads((OUTPUTS_DIR / "reference" / f"{ds}_reference_summary.json").read_text(encoding="utf-8"))
        mas = sorted(ref["mean_abs_shap_per_feature"].items(), key=lambda kv: -kv[1])
        core = json.loads((EXPERIMENTS_DIR / "data" / "processed" / ds / "instances_core.json").read_text(encoding="utf-8"))
        out[ds] = {
            "uci_id": man["uci_id"], "rows": man["rows"], "features": len(feats),
            "categorical_features": len(CATEGORICAL[ds]), "numerical_features": len(feats) - len(CATEGORICAL[ds]),
            "missing_values": int(raw.isna().sum().sum()), "duplicate_rows": int(raw.duplicated().sum()),
            "classes": len(dist), "class_distribution": dist,
            "largest_class": max(dist, key=dist.get), "largest_class_share": max(dist.values()) / n,
            "smallest_class": min(dist, key=dist.get), "smallest_class_share": min(dist.values()) / n,
            "split_rows": {k: v["rows"] for k, v in eval(str(man["splits"])).items()} if isinstance(man["splits"], str) else
                          {k: v["rows"] for k, v in man["splits"].items()},
            "split_fractions": man["split_fractions"], "seed": man["seed"],
            "test_instances_explained_by_treeshap": ref["n_instances"],
            "additivity_max_abs_residual": ref["additivity"]["max_abs_residual"],
            "mean_abs_shap_top": mas[:5],
            "genuine_set_median_5pct": ref["genuine_set_size_distribution"]["0.05"]["median"],
            "largest_single_feature_share_mean": ref["largest_single_feature_share"]["mean"],
            "core_instances": len(core["row_ids"]), "core_true_label_counts": core["true_label_counts"],
        }
    pilot = json.loads((RES / "pilot_online_shoppers.json").read_text(encoding="utf-8"))
    out["online_shoppers"]["classifier"] = {
        "candidates": {k: best_auc(v) for k, v in pilot["candidates"].items()}, "budget_per_candidate": pilot["budget_per_candidate"],
        "winner": pilot["winner"], "winner_validation_auc": pilot["winner_validation_auc"], "winner_test_auc": pilot["winner_test_metrics"]["auc"],
        "class_weight_scale_pos_weight": pilot["scale_pos_weight"]}
    db = json.loads((RES / "dry_bean_classifier.json").read_text(encoding="utf-8"))
    out["dry_bean"]["classifier"] = {"algorithm": db["algorithm"], "test_accuracy": db["test"]["accuracy"], "test_macro_f1": db["test"]["macro_f1"]}
    cross = json.loads((EXPERIMENTS_DIR / "data" / "processed" / "online_shoppers" / "instances_crosscheck.json").read_text(encoding="utf-8"))
    pilot_pool = json.loads((EXPERIMENTS_DIR / "data" / "processed" / "online_shoppers" / "instances_pilot.json").read_text(encoding="utf-8"))
    out["online_shoppers"]["crosscheck_instances"] = len(cross["row_ids"])
    out["online_shoppers"]["pilot_instances"] = len(pilot_pool["row_ids"])
    path = RES / "data_overview.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
