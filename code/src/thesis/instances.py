"""Instance selection: the committed ids that every condition explains.

Instances are sampled by class so both outcomes are represented: 300 per core condition, 200 for
Dry Bean and for the bitsandbytes cross-check. Parameters in configs/experiment.yaml
(instance_selection, datasets.<name>.n_explained, cross_check). Rules set on 19 September 2026
and confirmed before the freeze:

- stratify on the true label with proportional allocation (the same key the
  70/15/15 split used); the predicted label of every selected instance is recorded so the
  mix of predicted outcomes is known;
- the 200 cross-check instances are a stratified subset of the core 300, so the
  GGUF and bitsandbytes arms are compared on identical instances;
- the FP16 pilot pool (60 instances, balanced by class) is drawn from the test rows that are
  NOT in the core set, so template and parser tuning never touches a scored instance.

Every selection is written as JSON with the row_ids in order, the seed and the rule used.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from thesis.data import EXPERIMENTS_DIR, PROCESSED_DIR, load_split
from thesis.reference import load_reference


def _stratified_subset(frame: pd.DataFrame, n: int, key: str, seed: int) -> pd.DataFrame:
    if n >= len(frame):
        return frame.copy()
    picked, _ = train_test_split(frame, train_size=n, stratify=frame[key], random_state=seed)
    return picked.sort_values("row_id").reset_index(drop=True)


def _balanced_subset(frame: pd.DataFrame, n: int, key: str, seed: int) -> pd.DataFrame:
    classes = sorted(frame[key].unique())
    per = n // len(classes)
    extra = n - per * len(classes)
    rng = np.random.RandomState(seed)
    parts = []
    for i, c in enumerate(classes):
        pool = frame[frame[key] == c]
        k = per + (1 if i < extra else 0)
        if k > len(pool):
            raise ValueError(f"class {c} has only {len(pool)} rows, {k} requested")
        idx = rng.choice(pool.index.values, size=k, replace=False)
        parts.append(frame.loc[idx])
    return pd.concat(parts).sort_values("row_id").reset_index(drop=True)


def select(frame: pd.DataFrame, n: int, key: str, allocation: str, seed: int) -> pd.DataFrame:
    if allocation == "proportional":
        return _stratified_subset(frame, n, key, seed)
    if allocation == "balanced":
        return _balanced_subset(frame, n, key, seed)
    raise ValueError(allocation)


def _record(name: str, dataset: str, picked: pd.DataFrame, rule: dict) -> dict:
    return {
        "name": name,
        "dataset": dataset,
        "selected_at": time.strftime("%Y-%m-%d %H:%M"),
        "n": int(len(picked)),
        "rule": rule,
        "true_label_counts": {str(k): int(v) for k, v in picked["true_label_name"].value_counts().sort_index().items()},
        "predicted_label_counts": {str(k): int(v) for k, v in picked["predicted_label_name"].value_counts().sort_index().items()},
        "row_ids": [int(x) for x in picked["row_id"]],
    }


def select_instances(dataset: str, cfg: dict, processed_dir: Path = PROCESSED_DIR) -> dict[str, dict]:
    icfg = cfg["instance_selection"]
    seed = cfg["seed"]
    refs = load_reference(dataset)
    test = load_split(dataset, "test")[["row_id"]].copy()
    test["true_label"] = [refs[r]["true_label"] for r in test["row_id"]]
    test["true_label_name"] = [refs[r]["true_label_name"] for r in test["row_id"]]
    test["predicted_label"] = [refs[r]["predicted_label"] for r in test["row_id"]]
    test["predicted_label_name"] = [refs[r]["predicted_label_name"] for r in test["row_id"]]
    key = "true_label" if icfg["stratify_by"] == "true_label" else "predicted_label"

    out = {}
    n_core = cfg["datasets"][dataset]["n_explained"]
    core = select(test, n_core, key, icfg["allocation"], seed)
    out["core"] = _record("core", dataset, core, {"stratify_by": icfg["stratify_by"], "allocation": icfg["allocation"], "seed": seed, "source": "test split"})

    if dataset == "online_shoppers":
        remaining = test[~test["row_id"].isin(core["row_id"])]
        pilot = select(remaining, icfg["pilot_pool_size"], key, icfg["pilot_pool_allocation"], seed)
        out["pilot"] = _record("pilot", dataset, pilot, {"stratify_by": icfg["stratify_by"], "allocation": icfg["pilot_pool_allocation"], "seed": seed, "source": "test split minus core"})
        ccfg = cfg["cross_check"]
        if ccfg["instances_subset_of_core"]:
            cross = select(core, ccfg["n_instances"], key, "proportional", seed)
            src = "stratified subset of core"
        else:
            cross = select(remaining[~remaining["row_id"].isin(pilot["row_id"])], ccfg["n_instances"], key, "proportional", seed)
            src = "test split minus core and pilot"
        out["crosscheck"] = _record("crosscheck", dataset, cross, {"stratify_by": icfg["stratify_by"], "allocation": "proportional", "seed": seed, "source": src})

    out_dir = processed_dir / dataset
    for name, rec in out.items():
        with open(out_dir / f"instances_{name}.json", "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2)
    return out


def load_instances(dataset: str, name: str, processed_dir: Path = PROCESSED_DIR) -> dict:
    path = Path(name) if name.endswith(".json") else processed_dir / dataset / f"instances_{name}.json"
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
