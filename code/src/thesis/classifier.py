"""Classifier pilot: XGBoost, LightGBM and Random Forest on Online Shoppers, selection by validation AUC.

Tree ensembles only, so TreeSHAP gives exact attributions; winner by validation AUC; class
weighting for the 15.47 percent positive rate. The search budget is read from
configs/experiment.yaml classifier_pilot.search_budget; the same budget is used for every
candidate so the comparison is fair.

Feature encoding decision (27 August 2026): the 17 features stay as 17 columns so that
TreeSHAP attributions map one-to-one onto the feature names the language model will see.
Month is ordinal by calendar order, VisitorType is integer-coded, Weekend is 0/1; the
integer-coded categoricals in the raw data (OperatingSystems, Browser, Region, TrafficType)
are left as integers. Tree ensembles split on these codes without needing one-hot columns.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterSampler
from xgboost import XGBClassifier

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_CODES = {"Returning_Visitor": 0, "New_Visitor": 1, "Other": 2}

ONLINE_SHOPPERS_FEATURES = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
    "SpecialDay", "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend",
]


DRY_BEAN_FEATURES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation", "Eccentricity",
    "ConvexArea", "EquivDiameter", "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]
DRY_BEAN_CLASSES = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]  # alphabetical, fixed


def encode_dry_bean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return (X with the 16 numeric columns, y as class index, class names in index order)."""
    X = df[DRY_BEAN_FEATURES].astype(float).copy()
    codes = {c: i for i, c in enumerate(DRY_BEAN_CLASSES)}
    y = df["Class"].map(codes)
    if y.isna().any():
        raise ValueError(f"unmapped Class values: {sorted(df.loc[y.isna(), 'Class'].unique())}")
    return X, y.astype(int), list(DRY_BEAN_CLASSES)


def train_dry_bean_default(X_train: pd.DataFrame, y_train: pd.Series, params: dict, seed: int, n_jobs: int = -1) -> LGBMClassifier:
    """Sensible-default LightGBM for the robustness check (no deep tuning)."""
    model = LGBMClassifier(**params, random_state=seed, n_jobs=n_jobs, verbose=-1)
    model.fit(X_train, y_train)
    return model


def evaluate_multiclass(model, X: pd.DataFrame, y: pd.Series) -> dict:
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)
    return {
        "accuracy": float((pred == y.values).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "macro_auc_ovr": float(roc_auc_score(y, proba, multi_class="ovr", average="macro")),
    }


def encode_online_shoppers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X with 17 numeric columns, y as 0/1) for the Online Shoppers split."""
    X = df[ONLINE_SHOPPERS_FEATURES].copy()
    X["Month"] = X["Month"].map({m: i for i, m in enumerate(MONTH_ORDER)})
    if X["Month"].isna().any():
        raise ValueError(f"unmapped Month values: {sorted(df.loc[X['Month'].isna(), 'Month'].unique())}")
    X["VisitorType"] = X["VisitorType"].map(VISITOR_CODES)
    if X["VisitorType"].isna().any():
        raise ValueError(f"unmapped VisitorType values: {sorted(df.loc[X['VisitorType'].isna(), 'VisitorType'].unique())}")
    X["Weekend"] = X["Weekend"].astype(int)
    X = X.astype(float)
    y = df["Revenue"].astype(int)
    return X, y


SEARCH_SPACES = {
    "xgboost": {
        "n_estimators": [200, 400, 800],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_lambda": [1.0, 3.0, 10.0],
    },
    "lightgbm": {
        "n_estimators": [200, 400, 800],
        "num_leaves": [15, 31, 63, 127],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_samples": [10, 20, 50],
        "reg_lambda": [0.0, 1.0, 10.0],
    },
    "random_forest": {
        "n_estimators": [200, 400, 800],
        "max_depth": [None, 8, 12, 16],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": ["sqrt", 0.5, None],
    },
}


def make_model(name: str, params: dict, seed: int, pos_weight: float, n_jobs: int):
    if name == "xgboost":
        return XGBClassifier(
            **params, objective="binary:logistic", tree_method="hist", eval_metric="auc",
            scale_pos_weight=pos_weight, random_state=seed, n_jobs=n_jobs, verbosity=0,
        )
    if name == "lightgbm":
        return LGBMClassifier(
            **params, objective="binary", subsample_freq=1, class_weight="balanced",
            random_state=seed, n_jobs=n_jobs, verbose=-1,
        )
    if name == "random_forest":
        return RandomForestClassifier(**params, class_weight="balanced", random_state=seed, n_jobs=n_jobs)
    raise ValueError(name)


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(y, proba)),
        "average_precision": float(average_precision_score(y, proba)),
        "f1": float(f1_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "positive_rate_predicted": float(pred.mean()),
    }


def _jsonable(params: dict) -> dict:
    return {k: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in params.items()}


def run_pilot(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
    candidates: list[str], budget: int, seed: int, n_jobs: int = -1,
) -> dict:
    """Randomized search with an identical budget per candidate; selection by validation AUC."""
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    results = {}
    for name in candidates:
        sampler = ParameterSampler(SEARCH_SPACES[name], n_iter=budget, random_state=seed)
        trials = []
        best = None
        for i, params in enumerate(sampler):
            t0 = time.time()
            model = make_model(name, params, seed, pos_weight, n_jobs)
            model.fit(X_train, y_train)
            fit_seconds = time.time() - t0
            val = evaluate(model, X_val, y_val)
            trial = {"trial": i, "params": _jsonable(params), "validation": val, "fit_seconds": round(fit_seconds, 1)}
            trials.append(trial)
            if best is None or val["auc"] > best["validation"]["auc"]:
                best = {**trial, "model": model}
        results[name] = {
            "budget": budget,
            "best_trial": best["trial"],
            "best_params": best["params"],
            "best_validation": best["validation"],
            "train_metrics_of_best": evaluate(best["model"], X_train, y_train),
            "trials": trials,
            "_model": best["model"],
        }
    winner = max(results, key=lambda k: results[k]["best_validation"]["auc"])
    return {
        "seed": seed,
        "scale_pos_weight_or_balanced": pos_weight,
        "candidates": results,
        "winner": winner,
        "winner_validation_auc": results[winner]["best_validation"]["auc"],
    }


def raw_output(model, X: pd.DataFrame) -> np.ndarray:
    """The model output TreeSHAP explains: log-odds for boosters, positive-class probability for RF."""
    if isinstance(model, XGBClassifier):
        return model.predict(X, output_margin=True)
    if isinstance(model, LGBMClassifier):
        return model.predict(X, raw_score=True)
    return model.predict_proba(X)[:, 1]


def treeshap_additivity(model, X: pd.DataFrame) -> dict:
    """Exact TreeSHAP on X and the additivity residual against the model's own output."""
    import shap

    explainer = shap.TreeExplainer(model)
    t0 = time.time()
    values = explainer.shap_values(X, check_additivity=False)
    seconds = time.time() - t0
    expected = explainer.expected_value
    if isinstance(values, list):  # RF binary returns [class0, class1]
        values = values[1]
        expected = expected[1]
    elif values.ndim == 3:  # newer shap: (n, features, classes)
        values = values[:, :, 1]
        expected = expected[1]
    reconstructed = values.sum(axis=1) + float(expected)
    target = raw_output(model, X)
    resid = np.abs(reconstructed - target)
    return {
        "n_instances": int(len(X)),
        "n_features": int(X.shape[1]),
        "expected_value": float(expected),
        "model_output_explained": "log_odds" if isinstance(model, (XGBClassifier, LGBMClassifier)) else "probability",
        "max_abs_residual": float(resid.max()),
        "mean_abs_residual": float(resid.mean()),
        "seconds": round(seconds, 2),
        "shap_version": shap.__version__,
        "mean_abs_shap_per_feature": {c: float(v) for c, v in zip(X.columns, np.abs(values).mean(axis=0))},
    }


def save_model(model, path_stem: Path) -> Path:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, XGBClassifier):
        path = path_stem.with_suffix(".ubj")
        model.save_model(path)
    elif isinstance(model, LGBMClassifier):
        path = path_stem.with_suffix(".txt")
        model.booster_.save_model(path)
    else:
        import joblib

        path = path_stem.with_suffix(".joblib")
        joblib.dump(model, path, compress=3)
    return path


def environment() -> dict:
    import lightgbm
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "os": f"{platform.system()} {platform.release()}",
    }


def dump_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
