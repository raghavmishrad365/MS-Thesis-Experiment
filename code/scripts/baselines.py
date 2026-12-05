"""Post-freeze analysis: random and constant global top-five baselines for the four faithfulness metrics.

Added after the freeze (30 October 2026) to put the FP16 values in context; computed on the existing logs.
Parameters in configs/post_freeze.yaml (baselines); scoring uses the frozen metric code and the frozen
configs/experiment.yaml unchanged.

Usage (from code/):  uv run python scripts/baselines.py

For every dataset, on the core instances and against the same TreeSHAP reference as the study:
- random: five distinct features drawn uniformly per instance, directions by coin toss; repeated
  `simulations` times; reports the mean over simulations and the 2.5 to 97.5 percentile range of the
  condition-level value (what chance alone gives at this n), plus the exact expectations of the two
  membership rates.
- constant top five: the same five features for every instance, ordered by mean |SHAP| over the
  training split (explained output as in the reference: positive-class log-odds for Online Shoppers,
  predicted class for Dry Bean), each with the sign it takes in most training rows. Scored with the
  frozen aggregation and its 1,000-resample bootstrap interval.
Writes outputs/results/post_freeze/baselines.json and baselines.md. No study log is read or changed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.analysis import KEY_MAP, _stats_from, _with_named, aggregate_explanations  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, load_split, OUTPUTS_DIR  # noqa: E402
from thesis.metrics import score_explanation  # noqa: E402
from thesis.reference import encode, load_booster, load_reference, predict, shap_matrix  # noqa: E402

POST_FREEZE = EXPERIMENTS_DIR / "configs" / "post_freeze.yaml"
OUT = OUTPUTS_DIR / "results" / "post_freeze"
DATASETS = {"online_shoppers": "Online Shoppers", "dry_bean": "Dry Bean"}
METRICS = ["rank_agreement", "sign_agreement", "hallucinated_rate", "omitted_rate"]


def core_refs(dataset: str, instances: str) -> list[dict]:
    ids = json.load(open(EXPERIMENTS_DIR / "data" / "processed" / dataset / f"instances_{instances}.json", encoding="utf-8"))["row_ids"]
    ref = load_reference(dataset)
    return [ref[int(i)] for i in ids]


def constant_list(dataset: str, cfg: dict, split: str) -> tuple[list[str], dict[str, int], dict[str, float]]:
    df = load_split(dataset, split)
    X, _, _ = encode(dataset, df)
    booster, _ = load_booster(dataset, cfg)
    pred, _, _ = predict(dataset, booster, X)
    values, _, _ = shap_matrix(dataset, booster, X, pred)
    feats = list(X.columns)
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(-mean_abs, kind="stable")[: int(cfg["reference_attribution"]["top_k_rank"])]
    top = [feats[j] for j in order]
    signs = {}
    for j in order:
        pos, neg = int((values[:, j] > 0).sum()), int((values[:, j] < 0).sum())
        signs[feats[j]] = 1 if pos >= neg else -1
    return top, signs, {feats[j]: float(mean_abs[j]) for j in order}


def parsed(drivers: list[str], directions: dict[str, int]) -> dict:
    return {"named": list(drivers), "drivers": list(drivers), "directions": dict(directions), "unrecognised": []}


def main() -> None:
    cfg = load_config()
    bcfg = yaml.safe_load(open(POST_FREEZE, encoding="utf-8"))["baselines"]
    t = f"{cfg['reference_attribution']['driver_threshold']:g}"
    rcfg, ccfg = bcfg["random"], bcfg["constant_top5"]
    report = {"config": bcfg, "threshold": t, "datasets": {}}
    for ds, title in DATASETS.items():
        refs = core_refs(ds, bcfg["instances"])
        feats = list(refs[0]["shap"].keys())
        n_feat, k = len(feats), int(rcfg["n_named"])

        top, signs, mean_abs = constant_list(ds, cfg, ccfg["rank_split"])
        const_records = [score_explanation(parsed(top, signs), r, cfg) for r in refs]
        const = aggregate_explanations(const_records, len(refs), 0, cfg, t)

        rng = np.random.RandomState(int(rcfg["seed"]))
        sims = {m: [] for m in METRICS}
        for _ in range(int(rcfg["simulations"])):
            recs = []
            for r in refs:
                drawn = [feats[j] for j in rng.choice(n_feat, size=k, replace=False)]
                dirs = {f: int(rng.choice([1, -1])) for f in drawn}
                recs.append(score_explanation(parsed(drawn, dirs), r, cfg))
            point = _stats_from(_with_named(recs), t, KEY_MAP)
            for m in METRICS:
                if point[m] is not None:
                    sims[m].append(point[m])
        g = np.array([len(r["genuine"][t]) for r in refs])
        report["datasets"][ds] = {
            "n_instances": len(refs), "n_features": n_feat, "mean_genuine_set_size": float(g.mean()),
            "random": {
                "simulations": int(rcfg["simulations"]),
                "metrics": {m: {"mean": float(np.mean(v)), "p2_5": float(np.percentile(v, 2.5)), "p97_5": float(np.percentile(v, 97.5))}
                            for m, v in sims.items()},
                "exact_expectation": {"hallucinated_rate": float(np.mean(1 - g / n_feat)), "omitted_rate": 1 - k / n_feat},
            },
            "constant_top5": {"split": ccfg["rank_split"], "features": top, "signs": signs, "mean_abs_shap": mean_abs,
                              "metrics": const["metrics"], "effective_n": const["effective_n"]},
        }
        print(f"{title}: top five {top}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "baselines.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    names = {"rank_agreement": "Rank agreement", "sign_agreement": "Sign agreement", "hallucinated_rate": "Hallucinated-driver rate", "omitted_rate": "Omitted-driver rate"}
    lines = [f"Random and constant top-five baselines on the core instances, threshold {float(t) * 100:g} percent", "",
             "| Dataset | Baseline | " + " | ".join(names.values()) + " |", "|---|---|" + "---|" * len(names)]
    for ds, d in report["datasets"].items():
        rnd = d["random"]["metrics"]
        lines.append(f"| {DATASETS[ds]} | Random five of {d['n_features']} | " + " | ".join(
            f"{rnd[m]['mean']:.3f} [{rnd[m]['p2_5']:.3f}, {rnd[m]['p97_5']:.3f}]" for m in names) + " |")
        cm = d["constant_top5"]["metrics"]
        lines.append(f"| {DATASETS[ds]} | Constant top five | " + " | ".join(
            f"{cm[m]['value']:.3f} [{cm[m]['ci_low']:.3f}, {cm[m]['ci_high']:.3f}]" for m in names) + " |")
    lines += ["", "Random: mean over simulations with the 2.5 to 97.5 percentile range of the condition-level value. "
              "Constant top five: point value with the 1,000-resample bootstrap interval."]
    for ds, d in report["datasets"].items():
        lines.append(f"{DATASETS[ds]} constant list (training split, by mean |SHAP|): " + ", ".join(
            f"{f} ({'increases' if d['constant_top5']['signs'][f] > 0 else 'decreases'})" for f in d["constant_top5"]["features"]) + ".")
    (OUT / "baselines.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
