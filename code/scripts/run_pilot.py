"""Classifier pilot on Online Shoppers and TreeSHAP additivity check.

Usage (from code/):  uv run python scripts/run_pilot.py [--budget N]

Fits XGBoost, LightGBM and Random Forest with an identical randomized-search budget,
selects the winner by validation AUC, reports test AUC once for the winner, runs exact
TreeSHAP on the test split and records the additivity residual. Writes
outputs/results/pilot_online_shoppers.json and saves the winner under outputs/classifier/.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.classifier import (  # noqa: E402
    dump_json, encode_online_shoppers, environment, evaluate, run_pilot, save_model, treeshap_additivity,
)
from thesis.data import EXPERIMENTS_DIR, load_config, load_split, OUTPUTS_DIR, project_rel  # noqa: E402

OUT = OUTPUTS_DIR / "results" / "pilot_online_shoppers.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=None, help="overrides classifier_pilot.search_budget")
    args = ap.parse_args()

    cfg = load_config()
    budget = args.budget or cfg["classifier_pilot"]["search_budget"]
    if not budget:
        raise SystemExit("search budget is unset: set classifier_pilot.search_budget in configs/experiment.yaml or pass --budget")

    X_train, y_train = encode_online_shoppers(load_split("online_shoppers", "train"))
    X_val, y_val = encode_online_shoppers(load_split("online_shoppers", "validation"))
    X_test, y_test = encode_online_shoppers(load_split("online_shoppers", "test"))
    print(f"train {X_train.shape} val {X_val.shape} test {X_test.shape}; budget {budget} per candidate", flush=True)

    pilot = run_pilot(X_train, y_train, X_val, y_val, cfg["classifier_pilot"]["candidates"], budget, cfg["seed"])
    for name, res in pilot["candidates"].items():
        v = res["best_validation"]
        print(f"  {name:14s} best val AUC {v['auc']:.4f}  AP {v['average_precision']:.4f}  F1 {v['f1']:.4f}  "
              f"(trial {res['best_trial']}, {res['best_params']})", flush=True)
    winner = pilot["winner"]
    model = pilot["candidates"][winner]["_model"]
    print(f"WINNER: {winner} (validation AUC {pilot['winner_validation_auc']:.4f})", flush=True)

    test_metrics = evaluate(model, X_test, y_test)
    print(f"  test AUC (winner only) {test_metrics['auc']:.4f}", flush=True)

    print("  TreeSHAP on test split ...", flush=True)
    additivity = treeshap_additivity(model, X_test)
    print(f"  additivity max abs residual {additivity['max_abs_residual']:.2e} over {additivity['n_instances']} instances "
          f"in {additivity['seconds']} s", flush=True)

    model_path = save_model(model, OUTPUTS_DIR / "classifier" / f"online_shoppers_{winner}")
    print(f"  saved winner to {project_rel(model_path)} ({model_path.stat().st_size/1e6:.1f} MB)", flush=True)

    record = {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": "online_shoppers",
        "features": list(X_train.columns),
        "n_train": int(len(X_train)), "n_validation": int(len(X_val)), "n_test": int(len(X_test)),
        "selection_metric": cfg["classifier_pilot"]["selection_metric"],
        "budget_per_candidate": budget,
        "seed": pilot["seed"],
        "scale_pos_weight": pilot["scale_pos_weight_or_balanced"],
        "candidates": {k: {kk: vv for kk, vv in v.items() if kk != "_model"} for k, v in pilot["candidates"].items()},
        "winner": winner,
        "winner_validation_auc": pilot["winner_validation_auc"],
        "winner_test_metrics": test_metrics,
        "winner_model_file": model_path.name,
        "treeshap_additivity_test": additivity,
        "environment": environment(),
    }
    dump_json(record, OUT)
    print(f"written {project_rel(OUT)}")


if __name__ == "__main__":
    main()
