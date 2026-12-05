"""Dry Bean default classifier (Phase 4 robustness check; trained in Phase 2 so its instance ids can be frozen).

Usage (from code/):  uv run python scripts/train_dry_bean.py

Proposal section 6: the Dry Bean robustness check uses sensible default settings and no deep
tuning. The parameters live in configs/experiment.yaml (dry_bean_classifier). Validation and
test metrics are recorded once in outputs/results/dry_bean_classifier.json; the booster is
saved to the configured model file so TreeSHAP can explain it.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.classifier import dump_json, encode_dry_bean, environment, evaluate_multiclass, train_dry_bean_default  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, load_split, OUTPUTS_DIR, project_path, project_rel  # noqa: E402

OUT = OUTPUTS_DIR / "results" / "dry_bean_classifier.json"


def main() -> None:
    cfg = load_config()
    dcfg = cfg["dry_bean_classifier"]
    X_train, y_train, classes = encode_dry_bean(load_split("dry_bean", "train"))
    X_val, y_val, _ = encode_dry_bean(load_split("dry_bean", "validation"))
    X_test, y_test, _ = encode_dry_bean(load_split("dry_bean", "test"))
    model = train_dry_bean_default(X_train, y_train, dcfg["params"], cfg["seed"])
    val = evaluate_multiclass(model, X_val, y_val)
    test = evaluate_multiclass(model, X_test, y_test)
    print(f"validation accuracy {val['accuracy']:.4f} macro-F1 {val['macro_f1']:.4f}; test accuracy {test['accuracy']:.4f}")
    model_path = project_path(dcfg["model_file"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(model_path)
    dump_json({
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": "dry_bean", "algorithm": dcfg["algorithm"], "params": dcfg["params"], "seed": cfg["seed"],
        "features": list(X_train.columns), "classes": classes,
        "n_train": int(len(X_train)), "n_validation": int(len(X_val)), "n_test": int(len(X_test)),
        "validation": val, "test": test, "model_file": model_path.name, "environment": environment(),
    }, OUT)
    print(f"written {project_rel(OUT)} and {project_rel(model_path)}")


if __name__ == "__main__":
    main()
