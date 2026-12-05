"""Faithfulness metrics and label-matching accuracy, scored per instance from a parsed narrative.

Parameters from
configs/experiment.yaml (reference_attribution thresholds, analysis.rank_agreement rules).

Definitions implemented (per instance, then aggregated in analysis.py):
- Rank agreement: Kendall's tau-b between the narrative's order of its recognised drivers and
  the reference rank of those same drivers. Only the first max_named_drivers (5) recognised
  drivers enter; instances with fewer than min_named_drivers (4) are excluded from this metric
  and counted in the effective n (computed over four when exactly four are named).
  Reference rank basis (set before the freeze): full_shap_rank uses each driver's position in
  the |SHAP| ordering of all features; top_five_only keeps only drivers inside the SHAP top five.
- Sign agreement: among correctly identified drivers (named AND genuine at the threshold) that
  carry a stated direction, the share whose direction matches the SHAP sign. Scored per driver.
- Hallucinated-driver rate: share of named drivers (recognised or not) that are not genuine
  drivers at the threshold. An unrecognised (invented) feature name is always hallucinated.
- Omitted-driver rate: share of genuine drivers at the threshold that the narrative did not name.
- Label-matching: the stated label equals the classifier's predicted label.
All three thresholds (5, 2.5 and 10 percent) are scored so the sensitivity analysis reads from
the same records.
"""
from __future__ import annotations

from scipy.stats import kendalltau


def thresholds_of(cfg: dict) -> list[str]:
    r = cfg["reference_attribution"]
    return [f"{t:g}" for t in (r["driver_threshold"], *r["sensitivity_thresholds"])]


def rank_agreement(drivers: list[str], ref: dict, cfg: dict) -> dict:
    rules = cfg["analysis"]["rank_agreement"]
    k_max = int(rules["max_named_drivers"])
    k_min = int(rules["min_named_drivers"])
    basis = rules["reference_rank_basis"]
    considered = drivers[:k_max]
    if basis == "full_shap_rank":
        pairs = [(i + 1, ref["rank"][d]) for i, d in enumerate(considered)]
    elif basis == "top_five_only":
        top = {f: i + 1 for i, f in enumerate(ref["top_k"])}
        pairs = [(i + 1, top[d]) for i, d in enumerate(considered) if d in top]
    else:
        raise ValueError(basis)
    if len(pairs) < k_min:
        return {"tau": None, "n_compared": len(pairs), "excluded_reason": f"{len(pairs)} drivers compared, minimum {k_min}"}
    narr = [p[0] for p in pairs]
    refr = [p[1] for p in pairs]
    tau = kendalltau(narr, refr).statistic
    return {"tau": (None if tau != tau else float(tau)), "n_compared": len(pairs), "excluded_reason": None}


def score_explanation(parsed: dict, ref: dict, cfg: dict) -> dict:
    named = list(parsed["named"])
    drivers = list(parsed["drivers"])
    directions = dict(parsed["directions"])
    n_named = len(named)
    out = {
        "n_named": n_named,
        "n_recognised": len(drivers),
        "n_unrecognised": len(parsed["unrecognised"]),
        "drivers": drivers,
        "rank": rank_agreement(drivers, ref, cfg),
        "by_threshold": {},
    }
    for t in thresholds_of(cfg):
        genuine = list(ref["genuine"][t])
        gset = set(genuine)
        identified = [d for d in drivers if d in gset]
        with_dir = [d for d in identified if d in directions]
        sign_matches = sum(1 for d in with_dir if directions[d] == ref["sign"][d])
        hallucinated = n_named - len(identified)
        omitted = [g for g in genuine if g not in set(drivers)]
        out["by_threshold"][t] = {
            "n_genuine": len(genuine),
            "n_identified": len(identified),
            "hallucinated": hallucinated,
            "hallucinated_rate": (hallucinated / n_named) if n_named else None,
            "omitted": len(omitted),
            "omitted_rate": (len(omitted) / len(genuine)) if genuine else None,
            "omitted_drivers": omitted,
            "sign_n": len(with_dir),
            "sign_matches": sign_matches,
            "sign_rate": (sign_matches / len(with_dir)) if with_dir else None,
        }
    return out


def score_label(parsed: dict, ref: dict) -> dict:
    ok = bool(parsed.get("format_ok"))
    return {"format_ok": ok, "stated": parsed.get("label"), "predicted": ref["predicted_label_name"],
            "match": (parsed.get("label") == ref["predicted_label_name"]) if ok else None}
