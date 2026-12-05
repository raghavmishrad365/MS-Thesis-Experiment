import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.analysis import aggregate_explanations, aggregate_labels, degradation, faithfulness_scale  # noqa: E402
from thesis.metrics import rank_agreement, score_explanation, score_label  # noqa: E402

CFG = {
    "reference_attribution": {"driver_threshold": 0.05, "sensitivity_thresholds": [0.025, 0.10]},
    "analysis": {"bootstrap_resamples": 200, "bootstrap_seed": 1, "ratio_floor_accuracy_points": 1.0,
                 "rank_agreement": {"min_named_drivers": 4, "max_named_drivers": 5, "reference_rank_basis": "full_shap_rank", "statistic": "kendall_tau_b"}},
}
FEATURES = ["A", "B", "C", "D", "E", "F", "G"]
REF = {
    "predicted_label_name": "Purchase",
    "rank": {f: i + 1 for i, f in enumerate(FEATURES)},        # A is rank 1 ... G is rank 7
    "sign": {"A": 1, "B": -1, "C": 1, "D": -1, "E": 1, "F": 1, "G": -1},
    "top_k": ["A", "B", "C", "D", "E"],
    "genuine": {"0.05": ["A", "B", "C"], "0.025": ["A", "B", "C", "D", "E"], "0.1": ["A", "B"]},
}


def parsed(named, directions):
    drivers = [n for n in named if n in FEATURES]
    return {"named": named, "drivers": drivers, "directions": directions, "unrecognised": [n for n in named if n not in FEATURES]}


def test_perfect_agreement():
    p = parsed(["A", "B", "C", "D", "E"], {"A": 1, "B": -1, "C": 1, "D": -1, "E": 1})
    s = score_explanation(p, REF, CFG)
    assert abs(s["rank"]["tau"] - 1.0) < 1e-9 and s["rank"]["n_compared"] == 5
    t = s["by_threshold"]["0.05"]
    assert t["hallucinated"] == 2 and abs(t["hallucinated_rate"] - 0.4) < 1e-9   # D and E are named but not genuine at 5 percent
    assert t["omitted"] == 0 and t["sign_rate"] == 1.0 and t["sign_n"] == 3
    assert s["by_threshold"]["0.025"]["hallucinated"] == 0


def test_reversed_order_gives_negative_tau():
    p = parsed(["E", "D", "C", "B", "A"], {})
    s = score_explanation(p, REF, CFG)
    assert abs(s["rank"]["tau"] + 1.0) < 1e-9
    assert s["by_threshold"]["0.05"]["sign_n"] == 0 and s["by_threshold"]["0.05"]["sign_rate"] is None


def test_four_driver_rule_and_exclusion():
    assert rank_agreement(["A", "B", "C", "D"], REF, CFG)["n_compared"] == 4
    r = rank_agreement(["A", "B", "C"], REF, CFG)
    assert r["tau"] is None and "minimum 4" in r["excluded_reason"]


def test_only_first_five_drivers_enter_rank():
    r = rank_agreement(["A", "B", "C", "D", "E", "F", "G"], REF, CFG)
    assert r["n_compared"] == 5


def test_top_five_only_basis_drops_outsiders():
    cfg = {**CFG, "analysis": {**CFG["analysis"], "rank_agreement": {**CFG["analysis"]["rank_agreement"], "reference_rank_basis": "top_five_only"}}}
    r = rank_agreement(["A", "G", "B", "F", "C"], REF, cfg)
    assert r["n_compared"] == 3 and r["tau"] is None


def test_invented_feature_is_hallucinated_and_sign_wrong_counts():
    p = parsed(["A", "Loyalty", "B"], {"A": 1, "B": 1})
    s = score_explanation(p, REF, CFG)
    t = s["by_threshold"]["0.05"]
    assert t["hallucinated"] == 1 and t["omitted"] == 1 and t["omitted_drivers"] == ["C"]
    assert t["sign_matches"] == 1 and t["sign_n"] == 2


def test_label_scoring():
    assert score_label({"format_ok": True, "label": "Purchase"}, REF)["match"] is True
    assert score_label({"format_ok": False, "label": None}, REF)["match"] is None


def test_aggregation_and_bootstrap_shapes():
    recs = [score_explanation(parsed(["A", "B", "C", "D", "E"], {"A": 1, "B": -1, "C": 1}), REF, CFG) for _ in range(5)]
    recs.append(score_explanation(parsed(["A", "B"], {"A": -1, "B": -1}), REF, CFG))
    agg = aggregate_explanations(recs, n_total=8, n_failed=2, cfg=CFG, threshold="0.05")
    assert agg["n_scored"] == 6 and agg["n_format_failed"] == 2 and abs(agg["format_failure_rate"] - 0.25) < 1e-9
    assert agg["effective_n"]["rank_agreement"] == 5
    m = agg["metrics"]
    assert abs(m["rank_agreement"]["value"] - 1.0) < 1e-9
    assert abs(m["sign_agreement"]["value"] - (15 + 1) / (15 + 2)) < 1e-9
    assert m["hallucinated_rate"]["ci_low"] <= m["hallucinated_rate"]["value"] <= m["hallucinated_rate"]["ci_high"]
    labs = aggregate_labels([{"format_ok": True, "match": True, "stated": "Purchase"}] * 3 + [{"format_ok": False, "match": None, "stated": None}], 4, CFG)
    assert labs["accuracy"]["value"] == 1.0 and labs["n_label_format_failed"] == 1 and labs["accuracy_counting_failures_as_misses"] == 0.75


def test_degradation_ratio_floor():
    fp16 = {"rank_agreement": {"value": 0.8}, "sign_agreement": {"value": 0.9}, "hallucinated_rate": {"value": 0.2}, "omitted_rate": {"value": 0.1}}
    lvl = {"rank_agreement": {"value": 0.4}, "sign_agreement": {"value": 0.9}, "hallucinated_rate": {"value": 0.4}, "omitted_rate": {"value": 0.1}}
    d = degradation(fp16, lvl, 0.90, 0.85, CFG)
    assert d["ratio_defined"] and abs(d["accuracy_drop_points"] - 5.0) < 1e-9
    assert abs(d["metrics"]["rank_agreement"]["degradation_ratio"] - (0.5 / (0.05 / 0.9))) < 1e-9
    assert abs(d["metrics"]["hallucinated_rate"]["relative_drop"] - 0.25) < 1e-9   # (0.8 - 0.6) / 0.8 on the faithfulness scale
    d2 = degradation(fp16, lvl, 0.90, 0.895, CFG)
    assert not d2["ratio_defined"] and d2["metrics"]["rank_agreement"]["degradation_ratio"] is None
    assert d2["metrics"]["rank_agreement"]["absolute_drop_on_faithfulness_scale"] == 0.4
    assert faithfulness_scale("omitted_rate", 0.3) == 0.7
