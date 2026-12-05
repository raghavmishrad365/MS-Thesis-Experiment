"""Condition-level aggregation, bootstrap intervals, degradation curves and the degradation ratio.

Every metric is a mean with a 1,000-resample bootstrap interval; degradation is normalised to
FP16; the ratio is reported only when the label-matching accuracy drop exceeds the
one-percentage-point floor, absolute drops otherwise.
Parameters from configs/experiment.yaml (analysis).

Aggregation rule: metrics defined per driver (sign agreement, hallucinated and omitted rates)
are pooled over drivers (micro average) and the bootstrap resamples instances, so the interval
reflects instance-to-instance variation; the mean of per-instance rates (macro) is reported
alongside for transparency. Rank agreement and label-matching accuracy are instance means.
"""
from __future__ import annotations

import numpy as np


def _micro(records: list[dict], num_key: str, den_key: str, t: str) -> float | None:
    num = sum(r["by_threshold"][t][num_key] for r in records)
    den = sum(r["by_threshold"][t][den_key] for r in records)
    return (num / den) if den else None


def _stats_from(records: list[dict], t: str, key_map: dict) -> dict:
    taus = [r["rank"]["tau"] for r in records if r["rank"]["tau"] is not None]
    out = {"rank_agreement": (float(np.mean(taus)) if taus else None)}
    for name, (num, den) in key_map.items():
        out[name] = _micro(records, num, den, t)
    return out


KEY_MAP = {
    "sign_agreement": ("sign_matches", "sign_n"),
    "hallucinated_rate": ("hallucinated", "n_named"),
    "omitted_rate": ("omitted", "n_genuine"),
}


def _with_named(records: list[dict]) -> list[dict]:
    # hallucinated rate denominator is n_named, which lives at the top level; copy it per threshold
    for r in records:
        for t in r["by_threshold"]:
            r["by_threshold"][t].setdefault("n_named", r["n_named"])
    return records


def aggregate_explanations(records: list[dict], n_total: int, n_failed: int, cfg: dict, threshold: str) -> dict:
    """records: per-instance score dicts for format-passing instances only."""
    records = _with_named(records)
    acfg = cfg["analysis"]
    n_res = int(acfg["bootstrap_resamples"])
    rng = np.random.RandomState(int(acfg.get("bootstrap_seed", 42)))
    point = _stats_from(records, threshold, KEY_MAP)
    boots = {k: [] for k in point}
    n = len(records)
    if n:
        for _ in range(n_res):
            idx = rng.randint(0, n, size=n)
            sample = [records[i] for i in idx]
            s = _stats_from(sample, threshold, KEY_MAP)
            for k, v in s.items():
                if v is not None:
                    boots[k].append(v)
    result = {
        "threshold": threshold,
        "n_total": n_total, "n_format_failed": n_failed, "n_scored": n,
        "format_failure_rate": (n_failed / n_total) if n_total else None,
        "effective_n": {
            "rank_agreement": sum(1 for r in records if r["rank"]["tau"] is not None),
            "sign_agreement": sum(1 for r in records if r["by_threshold"][threshold]["sign_n"] > 0),
            "hallucinated_rate": sum(1 for r in records if r["n_named"] > 0),
            "omitted_rate": sum(1 for r in records if r["by_threshold"][threshold]["n_genuine"] > 0),
        },
        "metrics": {},
        "macro": {
            "sign_agreement": _macro(records, threshold, "sign_rate"),
            "hallucinated_rate": _macro(records, threshold, "hallucinated_rate"),
            "omitted_rate": _macro(records, threshold, "omitted_rate"),
        },
        "named_drivers": {
            "mean": float(np.mean([r["n_named"] for r in records])) if n else None,
            "recognised_mean": float(np.mean([r["n_recognised"] for r in records])) if n else None,
            "unrecognised_total": int(sum(r["n_unrecognised"] for r in records)),
        },
        "bootstrap": {"resamples": n_res, "seed": int(acfg.get("bootstrap_seed", 42)), "interval": "percentile 2.5 to 97.5"},
    }
    for k, v in point.items():
        b = np.array(boots[k]) if boots[k] else None
        result["metrics"][k] = {
            "value": v,
            "ci_low": (float(np.percentile(b, 2.5)) if b is not None and len(b) else None),
            "ci_high": (float(np.percentile(b, 97.5)) if b is not None and len(b) else None),
        }
    return result


def _macro(records: list[dict], t: str, key: str) -> float | None:
    vals = [r["by_threshold"][t][key] for r in records if r["by_threshold"][t][key] is not None]
    return float(np.mean(vals)) if vals else None


def aggregate_labels(records: list[dict], n_total: int, cfg: dict) -> dict:
    acfg = cfg["analysis"]
    n_res = int(acfg["bootstrap_resamples"])
    rng = np.random.RandomState(int(acfg.get("bootstrap_seed", 42)))
    parseable = [r for r in records if r["format_ok"]]
    n_failed = n_total - len(parseable)
    matches = np.array([1.0 if r["match"] else 0.0 for r in parseable])
    acc = float(matches.mean()) if len(matches) else None
    boots = []
    if len(matches):
        for _ in range(n_res):
            boots.append(float(matches[rng.randint(0, len(matches), size=len(matches))].mean()))
    return {
        "n_total": n_total, "n_label_format_failed": n_failed, "n_scored": len(parseable),
        "label_format_failure_rate": (n_failed / n_total) if n_total else None,
        "accuracy": {"value": acc,
                     "ci_low": (float(np.percentile(boots, 2.5)) if boots else None),
                     "ci_high": (float(np.percentile(boots, 97.5)) if boots else None)},
        "accuracy_counting_failures_as_misses": (float(matches.sum() / n_total) if n_total else None),
        "stated_label_counts": _counts([r["stated"] for r in parseable]),
    }


def _counts(values: list) -> dict:
    out = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


# ---- degradation (Phase 4) -------------------------------------------------------------------

HIGHER_IS_BETTER = {"rank_agreement": True, "sign_agreement": True, "hallucinated_rate": False, "omitted_rate": False}


def faithfulness_scale(metric: str, value: float | None) -> float | None:
    """Map every metric to a higher-is-better scale so drops are comparable: rates become 1 - rate."""
    if value is None:
        return None
    return value if HIGHER_IS_BETTER[metric] else 1.0 - value


def relative_drop(fp16: float | None, level: float | None) -> float | None:
    if fp16 is None or level is None or fp16 == 0:
        return None
    return (fp16 - level) / fp16


def degradation(fp16_metrics: dict, level_metrics: dict, fp16_acc: float | None, level_acc: float | None, cfg: dict) -> dict:
    """Normalised drops for each faithfulness metric and the ratio, applying the accuracy floor."""
    floor = float(cfg["analysis"]["ratio_floor_accuracy_points"])
    acc_drop_points = (None if fp16_acc is None or level_acc is None else 100.0 * (fp16_acc - level_acc))
    acc_rel = relative_drop(fp16_acc, level_acc)
    out = {"accuracy_fp16": fp16_acc, "accuracy_level": level_acc, "accuracy_drop_points": acc_drop_points,
           "accuracy_relative_drop": acc_rel, "floor_points": floor,
           "ratio_defined": (acc_drop_points is not None and acc_drop_points >= floor), "metrics": {}}
    for m in HIGHER_IS_BETTER:
        f16 = faithfulness_scale(m, fp16_metrics.get(m, {}).get("value"))
        lv = faithfulness_scale(m, level_metrics.get(m, {}).get("value"))
        rel = relative_drop(f16, lv)
        out["metrics"][m] = {
            "fp16_value": fp16_metrics.get(m, {}).get("value"), "level_value": level_metrics.get(m, {}).get("value"),
            "absolute_drop_on_faithfulness_scale": (None if f16 is None or lv is None else f16 - lv),
            "relative_drop": rel,
            "degradation_ratio": (rel / acc_rel) if (out["ratio_defined"] and rel is not None and acc_rel) else None,
        }
    return out
