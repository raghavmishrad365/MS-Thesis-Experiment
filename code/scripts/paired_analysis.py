"""Post-freeze analysis: paired statistics on the per-instance score files.

Added after the freeze (30 October 2026); computed on the existing logs. Parameters in configs/post_freeze.yaml
(paired); the frozen configs/experiment.yaml and the frozen metric code are only read.

Usage (from code/):  uv run python scripts/paired_analysis.py

The design is paired: every precision explains the same instances. For each comparison (a base condition
against a compared condition on the same row ids) this script reports, per metric:
- the difference (compared minus base) with a paired bootstrap interval (the same resampled instances on
  both sides, `resamples` draws), its standard error and the minimum detectable change at the configured
  power;
- a two-sided paired permutation p-value (the two conditions swapped within each instance), with Holm
  adjustment over the primary metrics of the table (four faithfulness metrics and label accuracy);
- a standardised paired effect size d_z from the per-instance values.
Metrics: the four frozen metrics with the frozen aggregation (rank agreement as an instance mean; sign,
hallucinated and omitted as rates pooled over drivers), label accuracy, and as secondary metrics rank
agreement on the top-five-only basis, balanced accuracy and Cohen's kappa between stated and
predicted labels. For the core comparisons it also bootstraps the degradation ratio (share of resamples
in which the accuracy drop reaches the one-point floor, and the interval over those), the difference
between the relative faithfulness drop and the relative accuracy drop, and the ratio of the relative
faithfulness drop to the relative perplexity rise from the Colab anchor.
Tables: core Online Shoppers, core Dry Bean, and the Phi-3-Mini cross-check on the 200 shared instances.
Writes outputs/results/post_freeze/paired_*.json and .md. No study log or score file is changed.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.metrics import rank_agreement  # noqa: E402
from thesis.reference import load_reference  # noqa: E402

POST_FREEZE = EXPERIMENTS_DIR / "configs" / "post_freeze.yaml"
SCORES = OUTPUTS_DIR / "results" / "scores"
ANCHOR = OUTPUTS_DIR / "results" / "anchor" / "capability_anchor_colab.json"
OUT = OUTPUTS_DIR / "results" / "post_freeze"
MODELS = {"phi3_mini": "Phi-3-Mini", "llama3_8b": "Llama-3-8B"}
DATASETS = {"online_shoppers": "Online Shoppers", "dry_bean": "Dry Bean"}
PRIMARY = ["rank_agreement", "sign_agreement", "hallucinated_rate", "omitted_rate", "label_accuracy"]
SECONDARY = ["rank_agreement_top5", "balanced_accuracy", "label_kappa"]
NAMES = {"rank_agreement": "Rank agreement", "sign_agreement": "Sign agreement", "hallucinated_rate": "Hallucinated-driver rate",
         "omitted_rate": "Omitted-driver rate", "label_accuracy": "Label accuracy", "rank_agreement_top5": "Rank agreement (top-five basis)",
         "balanced_accuracy": "Balanced accuracy", "label_kappa": "Kappa (stated against predicted label)"}
HIGHER_IS_BETTER = {"rank_agreement": True, "sign_agreement": True, "hallucinated_rate": False, "omitted_rate": False}
RATIO_SPEC = {"rank_agreement": ("tau", "tau_mask"), "rank_agreement_top5": ("tau5", "tau5_mask"), "sign_agreement": ("sign_matches", "sign_n"),
              "hallucinated_rate": ("hallucinated", "n_named"), "omitted_rate": ("omitted", "n_genuine"), "label_accuracy": ("match", "one")}
CONDITION_LABEL = {"FP16": "GGUF FP16", "INT8": "GGUF Q8_0", "INT4": "GGUF Q4_K_M", "HF16": "transformers FP16", "BNB8": "bitsandbytes 8-bit", "BNB4": "bitsandbytes 4-bit"}


def load_condition(dataset: str, model: str, precision: str, instances: str, ref: dict, cfg5: dict, classes: list[str]) -> pd.DataFrame:
    df = pd.read_csv(SCORES / f"{dataset}__{model}__{precision}__{instances}_instances.csv")
    ex = df[df["kind"] == "explanation"].set_index("row_id")
    lb = df[df["kind"] == "label"].set_index("row_id")
    if ex["format_failed"].astype(bool).any() or lb["format_failed"].astype(bool).any():
        raise SystemExit(f"{dataset} {model} {precision}: format failures present; this script assumes none (all study conditions had none)")
    out = pd.DataFrame(index=ex.index)
    out["tau"] = ex["tau"].fillna(0.0)
    out["tau_mask"] = ex["tau"].notna().astype(float)
    tau5 = []
    for rid, drivers in ex["drivers"].items():
        names = [] if pd.isna(drivers) else [d.strip() for d in str(drivers).split(">") if d.strip()]
        names = [d for d in names if d in ref[int(rid)]["rank"]]
        tau5.append(rank_agreement(names, ref[int(rid)], cfg5)["tau"])
    out["tau5"] = [0.0 if v is None else v for v in tau5]
    out["tau5_mask"] = [0.0 if v is None else 1.0 for v in tau5]
    for c in ("sign_matches", "sign_n", "hallucinated", "n_named", "omitted", "n_genuine"):
        out[c] = ex[c].astype(float)
    out["match"] = lb["label_match"].reindex(out.index).map(lambda v: 1.0 if str(v) == "True" else 0.0)
    out["one"] = 1.0
    pred = ex["predicted_label"].astype(str)
    stated = lb["stated_label"].reindex(out.index).astype(str)
    for k, c in enumerate(classes):
        out[f"pred_{k}"] = (pred == c).astype(float)
        out[f"stated_{k}"] = (stated == c).astype(float)
    return out


def metric_values(get, metric: str, n_classes: int) -> np.ndarray:
    """Condition-level metric for each row of the component matrices returned by get(name) (R x n)."""
    if metric in RATIO_SPEC:
        num, den = RATIO_SPEC[metric]
        d = get(den).sum(axis=1)
        return np.divide(get(num).sum(axis=1), d, out=np.full(d.shape, np.nan), where=d > 0)
    if metric == "balanced_accuracy":
        recalls = []
        for k in range(n_classes):
            d = get(f"pred_{k}").sum(axis=1)
            hit = (get("match") * (get(f"pred_{k}") > 0)).sum(axis=1)
            recalls.append(np.divide(hit, d, out=np.full(d.shape, np.nan), where=d > 0))
        return np.nanmean(np.vstack(recalls), axis=0)
    if metric == "label_kappa":
        n = get("one").sum(axis=1)
        po = get("match").sum(axis=1) / n
        pe = sum((get(f"pred_{k}").sum(axis=1) / n) * (get(f"stated_{k}").sum(axis=1) / n) for k in range(n_classes))
        return np.divide(po - pe, 1 - pe, out=np.full(n.shape, np.nan), where=(1 - pe) > 1e-12)
    raise ValueError(metric)


def per_instance(c: pd.DataFrame, metric: str) -> pd.Series:
    if metric in RATIO_SPEC:
        num, den = RATIO_SPEC[metric]
        return (c[num] / c[den]).where(c[den] > 0)
    return pd.Series(np.nan, index=c.index)


def faith(metric: str, v):
    return v if HIGHER_IS_BETTER.get(metric, True) else 1 - v


def compare(base: pd.DataFrame, comp: pd.DataFrame, pcfg: dict, n_classes: int, seed: int) -> dict:
    ids = base.index.intersection(comp.index)
    b, c = base.loc[ids], comp.loc[ids]
    n = len(ids)
    rng = np.random.RandomState(seed)
    R, P = int(pcfg["resamples"]), int(pcfg["permutations"])
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=R).astype(float)
    S = rng.rand(P, n) < 0.5
    lo, hi = pcfg["interval"]
    z = norm.ppf(1 - pcfg["alpha"] / 2) + norm.ppf(pcfg["power"])
    one = np.ones((1, n))
    out = {"n": n, "metrics": {}, "_boot": {}}
    for m in PRIMARY + SECONDARY:
        vb = float(metric_values(lambda k: one * b[k].values, m, n_classes)[0])
        vc = float(metric_values(lambda k: one * c[k].values, m, n_classes)[0])
        den = RATIO_SPEC.get(m, ("", "one"))[1]
        eff = [int((b[den] > 0).sum()), int((c[den] > 0).sum())]
        if min(eff) < int(pcfg["min_effective_n"]):
            out["metrics"][m] = {"base": vb, "compared": vc, "difference": vc - vb, "effective_n": eff, "ci_low": None, "ci_high": None,
                                 "se": None, "mdc": None, "p_permutation": None, "d_z": None, "insufficient": True}
            continue
        bb = metric_values(lambda k: W * b[k].values, m, n_classes)
        bc = metric_values(lambda k: W * c[k].values, m, n_classes)
        diff = bc - bb
        diff = diff[~np.isnan(diff)]
        pa = metric_values(lambda k: np.where(S, b[k].values, c[k].values), m, n_classes)
        pb = metric_values(lambda k: np.where(S, c[k].values, b[k].values), m, n_classes)
        null = pb - pa
        obs = vc - vb
        p = (1 + int(np.sum(np.abs(null[~np.isnan(null)]) >= abs(obs) - 1e-12))) / (1 + int(np.sum(~np.isnan(null))))
        db, dc = per_instance(b, m), per_instance(c, m)
        dd = (dc - db).dropna()
        dz = float(dd.mean() / dd.std(ddof=1)) if len(dd) > 2 and dd.std(ddof=1) > 0 else None
        se = float(np.std(diff, ddof=1))
        out["metrics"][m] = {"base": vb, "compared": vc, "difference": obs, "effective_n": eff, "ci_low": float(np.percentile(diff, lo)),
                             "ci_high": float(np.percentile(diff, hi)), "se": se, "mdc": z * se, "p_permutation": p,
                             "d_z": dz, "n_paired_per_instance": int(len(dd))}
        out["_boot"][m] = (bb, bc)
    ps = [out["metrics"][m]["p_permutation"] for m in PRIMARY]
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    for m, a in zip(PRIMARY, adj):
        out["metrics"][m]["p_holm_table"] = a
    return out


def holm_table(rows: list[dict]) -> None:
    """Holm over every primary test in one table (all comparisons and metrics), stored as p_holm."""
    tests = [(r, m) for r in rows for m in PRIMARY]
    ps = np.array([r["metrics"][m]["p_permutation"] for r, m in tests])
    order = np.argsort(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        r, m = tests[i]
        r["metrics"][m]["p_holm"] = running


def ratio_block(res: dict, cfg: dict, pcfg: dict, ppl: dict | None) -> dict:
    floor = float(cfg["analysis"]["ratio_floor_accuracy_points"])
    ab, ac = res["_boot"]["label_accuracy"]
    acc_b, acc_c = res["metrics"]["label_accuracy"]["base"], res["metrics"]["label_accuracy"]["compared"]
    acc_rel = (acc_b - acc_c) / acc_b
    boot_acc_rel = (ab - ac) / ab
    boot_points = 100 * (ab - ac)
    defined = boot_points >= floor
    lo, hi = pcfg["interval"]
    out = {"accuracy_drop_points": 100 * (acc_b - acc_c), "accuracy_relative_drop": acc_rel,
           "accuracy_drop_points_ci": [float(np.percentile(boot_points, lo)), float(np.percentile(boot_points, hi))],
           "share_of_resamples_ratio_defined": float(defined.mean()), "metrics": {}}
    for m in HIGHER_IS_BETTER:
        fb, fc = faith(m, res["metrics"][m]["base"]), faith(m, res["metrics"][m]["compared"])
        rel = (fb - fc) / fb if fb else None
        bb, bc = res["_boot"][m]
        bfb, bfc = faith(m, bb), faith(m, bc)
        with np.errstate(divide="ignore", invalid="ignore"):
            brel = (bfb - bfc) / bfb
        ratio = brel[defined] / boot_acc_rel[defined]
        gap = brel - boot_acc_rel
        entry = {"relative_drop": rel, "relative_drop_ci": [float(np.nanpercentile(brel, lo)), float(np.nanpercentile(brel, hi))],
                 "ratio_point": (rel / acc_rel if (rel is not None and acc_rel and 100 * (acc_b - acc_c) >= floor) else None),
                 "ratio_ci_over_defined": ([float(np.percentile(ratio, lo)), float(np.percentile(ratio, hi))] if len(ratio) else None),
                 "relative_gap": (rel - acc_rel) if rel is not None else None,
                 "relative_gap_ci": [float(np.nanpercentile(gap, lo)), float(np.nanpercentile(gap, hi))]}
        if ppl:
            entry["perplexity_relative_rise"] = ppl["rel"]
            entry["ratio_to_perplexity"] = (rel / ppl["rel"]) if (rel is not None and ppl["rel"] > 0) else None
            entry["ratio_to_perplexity_ci"] = ([float(np.nanpercentile(brel / ppl["rel"], lo)), float(np.nanpercentile(brel / ppl["rel"], hi))]
                                               if ppl["rel"] > 0 else None)
        out["metrics"][m] = entry
    return out


def f3(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.3f}" if abs(v) < 100 else f"{v:+.1f}"


def pfmt(p) -> str:
    return "" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def write_tables(name: str, title: str, rows: list[dict]) -> None:
    lines = [title, "", "| Comparison | Metric | Base | Compared | Difference [95% paired CI] | MDC | p (perm.) | p (Holm) | d_z |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for m in PRIMARY + SECONDARY:
            e = r["metrics"][m]
            dz_str = "" if e["d_z"] is None else f"{e['d_z']:+.2f}"
            if e.get("insufficient"):
                lines.append(f"| {r['label']} | {NAMES[m]} (secondary) | {e['base']:.3f} | {e['compared']:.3f} | defined on {e['effective_n'][0]} and "
                             f"{e['effective_n'][1]} instances only | | | | |")
                continue
            lines.append(f"| {r['label']} | {NAMES[m]}{'' if m in PRIMARY else ' (secondary)'} | {e['base']:.3f} | {e['compared']:.3f} | "
                         f"{f3(e['difference'])} [{f3(e['ci_low'])}, {f3(e['ci_high'])}] | {e['mdc']:.3f} | {pfmt(e['p_permutation'])} | "
                         f"{pfmt(e.get('p_holm'))} | {dz_str} |")
    lines += ["", "Difference = compared minus base, on the metric's own scale (for the two rates a positive difference is worse). "
              "MDC = minimum detectable change at 80 percent power and a two-sided 5 percent level. p (Holm) adjusts the primary metrics "
              "over the whole table; secondary metrics are unadjusted. d_z = mean of per-instance differences over their standard deviation "
              "(per-instance rates; not defined for balanced accuracy and kappa)."]
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_config()
    pcfg = yaml.safe_load(open(POST_FREEZE, encoding="utf-8"))["paired"]
    cfg5 = copy.deepcopy(cfg)
    cfg5["analysis"]["rank_agreement"]["reference_rank_basis"] = pcfg["rank_basis_sensitivity"]
    anchor = json.load(open(ANCHOR, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    seed = int(pcfg["seed"])
    report = {"config": pcfg, "tables": {}}

    for ds, dtitle in DATASETS.items():
        ref = load_reference(ds)
        summary = json.load(open(OUTPUTS_DIR / "reference" / f"{ds}_reference_summary.json", encoding="utf-8"))
        classes = summary["class_names"]
        rows, ratios = [], []
        for model, mtitle in MODELS.items():
            base = load_condition(ds, model, "FP16", "core", ref, cfg5, classes)
            for prec in ("INT8", "INT4"):
                res = compare(base, load_condition(ds, model, prec, "core", ref, cfg5, classes), pcfg, len(classes), seed)
                res["label"] = f"{mtitle} FP16 to {prec}"
                p16, pl = anchor[model]["FP16"]["perplexity"], anchor[model][prec]["perplexity"]
                rb = ratio_block(res, cfg, pcfg, {"fp16": p16, "level": pl, "rel": (pl - p16) / p16})
                ratios.append({"label": res["label"], **rb})
                rows.append(res)
        holm_table(rows)
        report["tables"][f"{ds}_core"] = {"rows": [{k: v for k, v in r.items() if k != "_boot"} for r in rows], "ratios": ratios}
        write_tables(f"paired_{ds}_core", f"Paired comparisons from FP16, {dtitle}, core instances", rows)
        rl = [f"Degradation ratio and alternatives, {dtitle}, core instances (paired bootstrap)", "",
              "| Comparison | Metric | Relative faithfulness drop [CI] | Accuracy drop, points [CI] | Ratio | Ratio CI (defined resamples) | Share defined | Faithfulness minus accuracy relative drop [CI] | Ratio to perplexity rise [CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for rb in ratios:
            for m, e in rb["metrics"].items():
                ci = e["ratio_ci_over_defined"]
                rl.append(f"| {rb['label']} | {NAMES[m]} | {f3(e['relative_drop'])} [{f3(e['relative_drop_ci'][0])}, {f3(e['relative_drop_ci'][1])}] | "
                          f"{rb['accuracy_drop_points']:+.2f} [{rb['accuracy_drop_points_ci'][0]:+.2f}, {rb['accuracy_drop_points_ci'][1]:+.2f}] | "
                          f"{f3(e['ratio_point'])} | {'' if ci is None else f'[{f3(ci[0])}, {f3(ci[1])}]'} | {rb['share_of_resamples_ratio_defined']:.2f} | "
                          f"{f3(e['relative_gap'])} [{f3(e['relative_gap_ci'][0])}, {f3(e['relative_gap_ci'][1])}] | "
                          f"{f3(e.get('ratio_to_perplexity'))} [{f3((e.get('ratio_to_perplexity_ci') or [None, None])[0])}, {f3((e.get('ratio_to_perplexity_ci') or [None, None])[1])}] |")
        rl += ["", "Relative drops are on the higher-is-better scale (rates as 1 minus rate), so a positive value is a loss. The ratio is defined only "
               "where the accuracy drop reaches the one-point floor; its interval is taken over the resamples in which it is defined, and the share "
               "of such resamples is shown. Perplexity rise from the Colab anchor (one value per build, so its own uncertainty is not included)."]
        (OUT / f"ratio_{ds}_core.md").write_text("\n".join(rl) + "\n", encoding="utf-8")

    # cross-check: Phi-3-Mini on the 200 shared instances
    ds = "online_shoppers"
    ref = load_reference(ds)
    classes = json.load(open(OUTPUTS_DIR / "reference" / f"{ds}_reference_summary.json", encoding="utf-8"))["class_names"]
    ids = json.load(open(EXPERIMENTS_DIR / "data" / "processed" / ds / "instances_crosscheck.json", encoding="utf-8"))["row_ids"]
    cond = {}
    for prec in ("FP16", "INT8", "INT4"):
        cond[prec] = load_condition(ds, "phi3_mini", prec, "core", ref, cfg5, classes).loc[ids]
    for prec in ("HF16", "BNB8", "BNB4"):
        cond[prec] = load_condition(ds, "phi3_mini", prec, "crosscheck", ref, cfg5, classes).loc[ids]
    pairs = [("FP16", "INT8"), ("FP16", "INT4"), ("HF16", "BNB8"), ("HF16", "BNB4"), ("FP16", "HF16"), ("INT8", "BNB8"), ("INT4", "BNB4")]
    rows = []
    for a, b in pairs:
        res = compare(cond[a], cond[b], pcfg, len(classes), seed)
        res["label"] = f"{CONDITION_LABEL[a]} to {CONDITION_LABEL[b]}"
        rows.append(res)
    holm_table(rows)
    report["tables"]["online_shoppers_crosscheck"] = {"rows": [{k: v for k, v in r.items() if k != "_boot"} for r in rows]}
    write_tables("paired_online_shoppers_crosscheck", "Paired comparisons, Phi-3-Mini on the 200 cross-check instances", rows)

    def clean(o):   # undefined values (NaN) are written as null, so the file is valid JSON for every reader
        if isinstance(o, float) and o != o:
            return None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    with open(OUT / "paired_analysis.json", "w", encoding="utf-8") as fh:
        json.dump(clean(report), fh, indent=2, allow_nan=False)
    for f in sorted(OUT.glob("*.md")):
        print(f.name)


if __name__ == "__main__":
    main()
