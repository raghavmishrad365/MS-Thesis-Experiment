"""Deterministic reference attribution: exact TreeSHAP per test instance, driver sets and rankings.

Parameters come from configs/experiment.yaml (reference_attribution): the top-k for rank
agreement (5), the genuine-driver threshold (5 percent of the instance's total absolute SHAP
mass) with the 2.5 and 10 percent sensitivity sets stored alongside, and the sign frame.

Sign frame (set on 19 September 2026, confirmed on 1 October 2026): for the binary task the explained
output is the log-odds of the positive class (a purchase), so a positive SHAP value means the
feature pushes the prediction toward a purchase. For the multi-class task the reference is the
SHAP vector of the predicted class, so a positive value pushes toward that class.

One record per test instance is written to outputs/reference/<dataset>_reference.jsonl and a
summary (driver-set sizes, additivity, provenance) to <dataset>_reference_summary.json.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import shap

from thesis.classifier import encode_dry_bean, encode_online_shoppers
from thesis.data import EXPERIMENTS_DIR, load_config, load_split, sha256_file, OUTPUTS_DIR, project_path

REFERENCE_DIR = OUTPUTS_DIR / "reference"


def load_booster(dataset: str, cfg: dict) -> tuple[lightgbm.Booster, Path]:
    if dataset == "online_shoppers":
        path = OUTPUTS_DIR / "classifier" / "online_shoppers_lightgbm.txt"
    elif dataset == "dry_bean":
        path = project_path(cfg["dry_bean_classifier"]["model_file"])
    else:
        raise ValueError(dataset)
    if not path.exists():
        raise FileNotFoundError(f"classifier not found: {path}")
    return lightgbm.Booster(model_file=str(path)), path


def encode(dataset: str, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return (X, y, class_names). class_names[i] is the human label for encoded class i."""
    if dataset == "online_shoppers":
        X, y = encode_online_shoppers(df)
        return X, y, ["No purchase", "Purchase"]
    if dataset == "dry_bean":
        X, y, classes = encode_dry_bean(df)
        return X, y, classes
    raise ValueError(dataset)


def predict(dataset: str, booster: lightgbm.Booster, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (predicted class, probability matrix, raw score matrix)."""
    if dataset == "online_shoppers":
        raw = booster.predict(X, raw_score=True).reshape(-1, 1)
        p1 = 1.0 / (1.0 + np.exp(-raw[:, 0]))
        proba = np.column_stack([1 - p1, p1])
        pred = (p1 >= 0.5).astype(int)
        return pred, proba, raw
    raw = booster.predict(X, raw_score=True)
    proba = booster.predict(X)
    pred = proba.argmax(axis=1)
    return pred, proba, raw


def shap_matrix(dataset: str, booster: lightgbm.Booster, X: pd.DataFrame, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Exact TreeSHAP values for the explained output, one row per instance.

    Binary: values for the positive-class log-odds. Multi-class: the row for the predicted class.
    Returns (values [n, features], expected value per instance [n], frame description).
    """
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(X, check_additivity=False)
    expected = explainer.expected_value
    if dataset == "online_shoppers":
        if isinstance(values, list):
            values = values[1]
            expected = expected[1]
        elif values.ndim == 3:
            values = values[:, :, 1]
            expected = expected[1]
        return values, np.full(len(X), float(np.ravel([expected])[0])), "positive_class_log_odds"
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    n = np.arange(len(X))
    picked = values[n, :, pred]
    expected = np.asarray(expected, dtype=float)[pred]
    return picked, expected, "predicted_class_log_odds"


def driver_set(abs_values: np.ndarray, threshold: float) -> np.ndarray:
    mass = abs_values.sum()
    if mass == 0:
        return np.zeros_like(abs_values, dtype=bool)
    return abs_values >= threshold * mass


def build_records(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, class_names: list[str],
                  pred: np.ndarray, proba: np.ndarray, raw: np.ndarray, values: np.ndarray, expected: np.ndarray,
                  cfg: dict) -> list[dict]:
    rcfg = cfg["reference_attribution"]
    thresholds = [rcfg["driver_threshold"], *rcfg["sensitivity_thresholds"]]
    features = list(X.columns)
    records = []
    for i in range(len(X)):
        v = values[i]
        a = np.abs(v)
        mass = float(a.sum())
        order = np.argsort(-a, kind="stable")           # full ranking by |SHAP|, ties broken by column order
        rank = np.empty(len(features), dtype=int)
        rank[order] = np.arange(1, len(features) + 1)
        top = [features[j] for j in order[: rcfg["top_k_rank"]]]
        sets = {}
        for t in thresholds:
            mask = driver_set(a, t)
            sets[f"{t:g}"] = [features[j] for j in order if mask[j]]
        k = int(pred[i])
        rec = {
            "row_id": int(df["row_id"].iloc[i]),
            "true_label": int(y.iloc[i]),
            "true_label_name": class_names[int(y.iloc[i])],
            "predicted_label": k,
            "predicted_label_name": class_names[k],
            "predicted_probability": float(proba[i, k]),
            "raw_score": float(raw[i, k]) if raw.shape[1] > 1 else float(raw[i, 0]),
            "expected_value": float(expected[i]),
            "shap": {f: float(v[j]) for j, f in enumerate(features)},
            "abs_mass": mass,
            "share": {f: (float(a[j] / mass) if mass > 0 else 0.0) for j, f in enumerate(features)},
            "rank": {f: int(rank[j]) for j, f in enumerate(features)},
            "sign": {f: int(np.sign(v[j])) for j, f in enumerate(features)},
            "top_k": top,
            "genuine": sets,
            "genuine_size": {kk: len(s) for kk, s in sets.items()},
        }
        records.append(rec)
    return records


def build_reference(dataset: str, cfg: dict | None = None, out_dir: Path = REFERENCE_DIR) -> dict:
    cfg = cfg or load_config()
    df = load_split(dataset, "test")
    X, y, class_names = encode(dataset, df)
    booster, model_path = load_booster(dataset, cfg)
    pred, proba, raw = predict(dataset, booster, X)
    t0 = time.time()
    values, expected, frame = shap_matrix(dataset, booster, X, pred)
    seconds = time.time() - t0
    explained = raw[np.arange(len(X)), pred] if raw.shape[1] > 1 else raw[:, 0]
    resid = np.abs(values.sum(axis=1) + expected - explained)
    records = build_records(df, X, y, class_names, pred, proba, raw, values, expected, cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"{dataset}_reference.jsonl"
    with open(rec_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    rcfg = cfg["reference_attribution"]
    thresholds = [rcfg["driver_threshold"], *rcfg["sensitivity_thresholds"]]
    size_dist = {}
    for t in thresholds:
        sizes = pd.Series([r["genuine_size"][f"{t:g}"] for r in records])
        size_dist[f"{t:g}"] = {
            "mean": float(sizes.mean()), "median": float(sizes.median()), "min": int(sizes.min()), "max": int(sizes.max()),
            "counts": {str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
        }
    top_share = pd.Series([max(r["share"].values()) for r in records])
    summary = {
        "dataset": dataset,
        "built_at": time.strftime("%Y-%m-%d %H:%M"),
        "n_instances": len(records),
        "features": list(X.columns),
        "class_names": class_names,
        "classifier_file": model_path.name,
        "classifier_sha256": sha256_file(model_path),
        "explained_output": frame,
        "sign_frame": rcfg["sign_frame"][dataset],
        "top_k_rank": rcfg["top_k_rank"],
        "driver_threshold": rcfg["driver_threshold"],
        "sensitivity_thresholds": rcfg["sensitivity_thresholds"],
        "additivity": {"max_abs_residual": float(resid.max()), "mean_abs_residual": float(resid.mean()), "seconds": round(seconds, 2)},
        "predicted_label_counts": {class_names[int(k)]: int(v) for k, v in pd.Series(pred).value_counts().sort_index().items()},
        "true_label_counts": {class_names[int(k)]: int(v) for k, v in y.value_counts().sort_index().items()},
        "genuine_set_size_distribution": size_dist,
        "largest_single_feature_share": {"mean": float(top_share.mean()), "median": float(top_share.median())},
        "mean_abs_shap_per_feature": {f: float(np.abs(values[:, j]).mean()) for j, f in enumerate(X.columns)},
        "records_file": rec_path.name,
        "records_sha256": sha256_file(rec_path),
        "environment": {"python": platform.python_version(), "shap": shap.__version__, "lightgbm": lightgbm.__version__, "numpy": np.__version__},
    }
    with open(out_dir / f"{dataset}_reference_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def load_reference(dataset: str, out_dir: Path = REFERENCE_DIR) -> dict[int, dict]:
    """Return the reference records keyed by row_id."""
    path = out_dir / f"{dataset}_reference.jsonl"
    refs = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            refs[r["row_id"]] = r
    return refs


def load_reference_summary(dataset: str, out_dir: Path = REFERENCE_DIR) -> dict:
    with open(out_dir / f"{dataset}_reference_summary.json", "r", encoding="utf-8") as fh:
        return json.load(fh)
