"""Post-freeze analysis: re-score the Dry Bean narratives with perfectly correlated features treated as one feature.

Added after the freeze (5 November 2026): a no-generation re-score of Dry Bean that treats ShapeFactor3 and
Compactness as one feature. Settings in configs/post_freeze.yaml (drybean_rescore). No
narrative is generated and no frozen value changes: the frozen parser reads the study logs and the frozen metric code scores them
against a modified copy of each reference record.

Usage (from code/):  uv run python scripts/drybean_merged_rescore.py

Why: the exploratory analysis (scripts/eda.py) shows three pairs of Dry Bean features with a Spearman correlation of 1.00 to two decimals. The trees split
on one member of each pair and never on the other, so TreeSHAP gives the other member nothing, and a narrative naming it counts as
hallucinated although it names a perfect stand-in. Each pair is merged here: the SHAP values are added (one member is zero), ranks,
signs and genuine sets are recomputed, a named member maps to the merged feature, and a second mention of the merged feature is
dropped so its first position and direction count, as the parser does for a repeated feature. The correlations are positive, so a
stated direction carries over unchanged.
Scoring schemes: as_frozen (the study's values, reproduced as a check), primary (ShapeFactor3 with Compactness), all_pairs.
Writes outputs/results/post_freeze/drybean_merged_rescore.json and .md.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.analysis import KEY_MAP, _stats_from, _with_named  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import features_for, log_path_for, read_log  # noqa: E402
from thesis.metrics import score_explanation, thresholds_of  # noqa: E402
from thesis.parser import NarrativeParser, load_rules  # noqa: E402
from thesis.reference import driver_set, load_reference  # noqa: E402

OUT = OUTPUTS_DIR / "results" / "post_freeze"
MODELS = {"phi3_mini": "Phi-3-Mini", "llama3_8b": "Llama-3-8B"}
METRICS = ["rank_agreement", "sign_agreement", "hallucinated_rate", "omitted_rate"]
NAMES = {"rank_agreement": "Rank agreement", "sign_agreement": "Sign agreement", "hallucinated_rate": "Hallucinated-driver rate", "omitted_rate": "Omitted-driver rate"}


def merged_ref(ref: dict, pairs: list[list[str]], cfg: dict) -> dict:
    """A reference record in which the second member of each pair is folded into the first."""
    r = copy.deepcopy(ref)
    shap = dict(r["shap"])
    for keep, drop in pairs:
        shap[keep] = shap[keep] + shap.pop(drop)
    feats = list(shap)
    a = np.array([abs(shap[f]) for f in feats])
    order = np.argsort(-a, kind="stable")
    rank = np.empty(len(feats), dtype=int)
    rank[order] = np.arange(1, len(feats) + 1)
    rc = cfg["reference_attribution"]
    sets = {}
    for t in [rc["driver_threshold"], *rc["sensitivity_thresholds"]]:
        mask = driver_set(a, t)
        sets[f"{t:g}"] = [feats[j] for j in order if mask[j]]
    r.update({"shap": shap, "rank": {f: int(rank[j]) for j, f in enumerate(feats)}, "sign": {f: int(np.sign(shap[f])) for f in feats},
              "top_k": [feats[j] for j in order[: rc["top_k_rank"]]], "genuine": sets})
    return r


def merged_parse(parsed: dict, pairs: list[list[str]]) -> dict:
    """Map named members to the kept feature and keep the first mention of each, with its direction."""
    to = {drop: keep for keep, drop in pairs}
    named, drivers, directions, seen = [], [], {}, set()
    recognised = set(parsed["drivers"])
    for n in parsed["named"]:
        m = to.get(n, n)
        if m in seen:
            continue
        seen.add(m)
        named.append(m)
        if n in recognised:
            drivers.append(m)
            if n in parsed["directions"]:
                directions[m] = parsed["directions"][n]
    return {"named": named, "drivers": drivers, "directions": directions, "unrecognised": parsed["unrecognised"]}


def scores(ds: str, model: str, prec: str, refs: dict, pairs: list[list[str]], parser, cfg: dict) -> dict[int, dict]:
    _, recs, _ = read_log(log_path_for(ds, model, prec, "core", "explanation"))
    out = {}
    for r in recs:
        p = parser.parse(r["final_text"]).as_dict()
        rid = r["row_id"]
        if pairs:
            out[rid] = score_explanation(merged_parse(p, pairs), merged_ref(refs[rid], pairs, cfg), cfg)
        else:
            out[rid] = score_explanation(p, refs[rid], cfg)
    return out


def point(recs: list[dict], t: str) -> dict:
    return _stats_from(_with_named(recs), t, KEY_MAP)


def paired(base: dict, comp: dict, t: str, resamples: int, permutations: int, seed: int, lo: float, hi: float) -> dict:
    ids = sorted(set(base) & set(comp))
    rng = np.random.RandomState(seed)
    b = [base[i] for i in ids]
    c = [comp[i] for i in ids]
    n = len(ids)
    pb, pc = point(b, t), point(c, t)
    res = {m: {"base": pb[m], "compared": pc[m], "difference": pc[m] - pb[m]} for m in METRICS}
    idx = rng.randint(0, n, size=(resamples, n))
    boot = {m: [] for m in METRICS}
    for row in idx:
        sb, sc = point([b[i] for i in row], t), point([c[i] for i in row], t)
        for m in METRICS:
            if sb[m] is not None and sc[m] is not None:
                boot[m].append(sc[m] - sb[m])
    null = {m: [] for m in METRICS}
    for _ in range(permutations):
        s = rng.rand(n) < 0.5
        x = [c[i] if s[i] else b[i] for i in range(n)]
        y = [b[i] if s[i] else c[i] for i in range(n)]
        sx, sy = point(x, t), point(y, t)
        for m in METRICS:
            if sx[m] is not None and sy[m] is not None:
                null[m].append(sy[m] - sx[m])
    for m in METRICS:
        res[m]["ci_low"], res[m]["ci_high"] = float(np.percentile(boot[m], lo)), float(np.percentile(boot[m], hi))
        arr = np.abs(np.array(null[m]))
        res[m]["p_permutation"] = (1 + int((arr >= abs(res[m]["difference"]) - 1e-12).sum())) / (1 + len(arr))
    return res


def holm(rows: list[dict]) -> None:
    tests = [(r, m) for r in rows for m in METRICS]
    ps = np.array([r["metrics"][m]["p_permutation"] for r, m in tests])
    running = 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        r, m = tests[i]
        r["metrics"][m]["p_holm"] = running


def main() -> None:
    cfg = load_config()
    pf = yaml.safe_load(open(EXPERIMENTS_DIR / "configs" / "post_freeze.yaml", encoding="utf-8"))
    rc, pc = pf["drybean_rescore"], pf["paired"]
    ds = "dry_bean"
    t = f"{cfg['reference_attribution']['driver_threshold']:g}"
    assert t in thresholds_of(cfg)
    refs = load_reference(ds)
    for _, drop in rc["all_pairs"]:
        assert all(abs(r["shap"][drop]) == 0.0 for r in refs.values()), f"{drop} has a non-zero attribution"
    parser = NarrativeParser(ds, features_for(ds), load_rules())
    resamples, permutations = int(pc["resamples"]), int(pc["permutations"])
    lo, hi = pc["interval"]
    report = {"settings": rc, "threshold": t, "resamples": resamples, "permutations": permutations, "schemes": {}}
    for scheme, pairs in (("as_frozen", []), ("primary", rc["primary"]), ("all_pairs", rc["all_pairs"])):
        cond = {(m, p): scores(ds, m, p, refs, pairs, parser, cfg) for m in MODELS for p in ("FP16", "INT8", "INT4")}
        levels = {f"{m}|{p}": point(list(v.values()), t) for (m, p), v in cond.items()}
        named_first = {}
        for (m, p), v in cond.items():
            firsts = [r["drivers"][0] for r in v.values() if r["drivers"]]
            top = max(set(firsts), key=firsts.count)
            named_first[f"{m}|{p}"] = {"feature": top, "share": firsts.count(top) / len(firsts)}
        rows = []
        for m, mn in MODELS.items():
            for p in ("INT8", "INT4"):
                rows.append({"label": f"{mn} FP16 to {p}", "metrics": paired(cond[(m, "FP16")], cond[(m, p)], t, resamples, permutations, int(pc["seed"]), lo, hi)})
        holm(rows)
        report["schemes"][scheme] = {"pairs": pairs, "levels": levels, "first_driver": named_first, "paired": rows}
        print(scheme, {k: round(v["rank_agreement"], 3) for k, v in levels.items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "drybean_merged_rescore.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"Dry Bean re-scored with perfectly correlated features as one feature, threshold {float(t) * 100:g} percent", "",
             "| Scheme | Model | Precision | " + " | ".join(NAMES.values()) + " |", "|---|---|---|" + "---|" * len(NAMES)]
    titles = {"as_frozen": "As in the study", "primary": "ShapeFactor3 with Compactness", "all_pairs": "All three pairs"}
    for scheme, d in report["schemes"].items():
        for m, mn in MODELS.items():
            for p in ("FP16", "INT8", "INT4"):
                lv = d["levels"][f"{m}|{p}"]
                lines.append(f"| {titles[scheme]} | {mn} | {p} | " + " | ".join(f"{lv[k]:.3f}" for k in NAMES) + " |")
    (OUT / "drybean_merged_rescore.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
