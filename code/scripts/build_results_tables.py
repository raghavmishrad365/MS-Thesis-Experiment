"""Results tables and figures across conditions, from the score files only (Phase 3).

Usage (from code/):
  uv run python scripts/build_results_tables.py --dataset online_shoppers --instances core
  uv run python scripts/build_results_tables.py --dataset online_shoppers --instances pilot   # pipeline check only

Reads outputs/results/scores/<dataset>__<model>__<precision>__<instances>.json for every model and
precision that has been scored and writes, under outputs/results/tables/:
  <dataset>_<instances>_faithfulness.csv and .md   four metrics with intervals, n, failures, effective n
  <dataset>_<instances>_label_matching.csv and .md accuracy with interval, label failures
  <dataset>_<instances>_degradation.csv and .md    relative drops from FP16 and the ratio where the floor is met
  <dataset>_<instances>_sensitivity.csv and .md    hallucinated and omitted rates at every threshold
and under charts/:
  <dataset>_<instances>_fig_metrics.png            four panels, metric against precision, one line per model
  <dataset>_<instances>_fig_degradation.png        normalised faithfulness and accuracy against precision
Nothing here is typed; a missing condition leaves a blank row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.analysis import HIGHER_IS_BETTER, degradation, faithfulness_scale  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR, project_rel  # noqa: E402

SCORES = OUTPUTS_DIR / "results" / "scores"
TABLES = OUTPUTS_DIR / "results" / "tables"
FIGS = EXPERIMENTS_DIR / "charts"
PRECISIONS = ["FP16", "INT8", "INT4"]
MODELS = {"phi3_mini": "Phi-3-Mini", "llama3_8b": "Llama-3-8B"}
METRICS = {"rank_agreement": "Rank agreement (tau)", "sign_agreement": "Sign agreement", "hallucinated_rate": "Hallucinated-driver rate", "omitted_rate": "Omitted-driver rate"}
INK, MUTED, GRID = "#222222", "#8A8A8A", "#DDDDDD"
COLOURS = {"phi3_mini": "#1F4E79", "llama3_8b": "#B5651D"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def load_scores(dataset: str, instances: str) -> dict:
    out = {}
    for model in MODELS:
        for prec in PRECISIONS:
            p = SCORES / f"{dataset}__{model}__{prec}__{instances}.json"
            if p.exists():
                out[(model, prec)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def fmt(m: dict | None) -> str:
    if not m or m.get("value") is None:
        return ""
    if m.get("ci_low") is None:
        return f"{m['value']:.3f}"
    return f"{m['value']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def write_table(df: pd.DataFrame, stem: str, caption: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{stem}.csv", index=False)
    with open(TABLES / f"{stem}.md", "w", encoding="utf-8") as fh:
        fh.write(f"{caption}\n\n")
        fh.write("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for _, row in df.iterrows():
            fh.write("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="online_shoppers")
    ap.add_argument("--instances", default="core")
    args = ap.parse_args()
    cfg = load_config()
    t0 = f"{cfg['reference_attribution']['driver_threshold']:g}"
    scores = load_scores(args.dataset, args.instances)
    if not scores:
        raise SystemExit("no score files for that dataset and instance set")
    stem = f"{args.dataset}_{args.instances}"

    # faithfulness table
    rows = []
    for (model, prec), s in scores.items():
        e = s.get("explanation")
        if not e:
            continue
        a = e["by_threshold"][t0]
        m = a["metrics"]
        rows.append({"Model": MODELS[model], "Precision": prec, "n": a["n_total"], "Format failed": a["n_format_failed"], "Retries": e["retries"],
                     "Rank agreement": fmt(m["rank_agreement"]), "eff n (rank)": a["effective_n"]["rank_agreement"],
                     "Sign agreement": fmt(m["sign_agreement"]), "eff n (sign)": a["effective_n"]["sign_agreement"],
                     "Hallucinated rate": fmt(m["hallucinated_rate"]), "Omitted rate": fmt(m["omitted_rate"]),
                     "Named (mean)": f"{a['named_drivers']['mean']:.2f}", "Unrecognised": a["named_drivers"]["unrecognised_total"]})
    faith = pd.DataFrame(rows)
    write_table(faith, f"{stem}_faithfulness", f"Faithfulness metrics at the {float(t0)*100:g} percent threshold with 95 percent bootstrap intervals ({args.dataset}, {args.instances})")

    # label matching, with the majority-class rate as context (added on 15 October 2026): the accuracy that
    # always giving the most common classifier prediction of the instance set would score, and each build's most frequent answer
    from thesis.instances import load_instances
    from thesis.reference import load_reference
    refs = load_reference(args.dataset)
    preds = [refs[int(i)]["predicted_label_name"] for i in load_instances(args.dataset, args.instances)["row_ids"]]
    top = max(set(preds), key=preds.count)
    majority = preds.count(top) / len(preds)
    rows = []
    for (model, prec), s in scores.items():
        l = s.get("label")
        if not l:
            continue
        stated = {k: v for k, v in (l.get("stated_label_counts") or {}).items() if k not in (None, "None", "null")}
        common = max(stated, key=stated.get) if stated else None
        rows.append({"Model": MODELS[model], "Precision": prec, "n": l["n_total"], "Label failed": l["n_label_format_failed"], "Retries": l["retries"],
                     "Accuracy": fmt(l["accuracy"]), "Accuracy (failures as misses)": f"{l['accuracy_counting_failures_as_misses']:.3f}" if l["accuracy_counting_failures_as_misses"] is not None else "",
                     "Majority-class rate": f"{majority:.3f} ({top})",
                     "Most frequent answer": f"{common} ({stated[common] / l['n_total']:.2f})" if common else ""})
    labels = pd.DataFrame(rows)
    write_table(labels, f"{stem}_label_matching", f"Label-matching accuracy with 95 percent bootstrap intervals ({args.dataset}, {args.instances})")

    # degradation
    rows = []
    for model in MODELS:
        base = scores.get((model, "FP16"))
        if not base or "explanation" not in base:
            continue
        for prec in ("INT8", "INT4"):
            lv = scores.get((model, prec))
            if not lv or "explanation" not in lv:
                continue
            deg = degradation(base["explanation"]["by_threshold"][t0]["metrics"], lv["explanation"]["by_threshold"][t0]["metrics"],
                              (base.get("label") or {}).get("accuracy", {}).get("value"), (lv.get("label") or {}).get("accuracy", {}).get("value"), cfg)
            for mk, ml in METRICS.items():
                dm = deg["metrics"][mk]
                rows.append({"Model": MODELS[model], "Precision": prec, "Metric": ml,
                             "FP16": f"{dm['fp16_value']:.3f}" if dm["fp16_value"] is not None else "", "Level": f"{dm['level_value']:.3f}" if dm["level_value"] is not None else "",
                             "Absolute drop (faithfulness scale)": f"{dm['absolute_drop_on_faithfulness_scale']:.3f}" if dm["absolute_drop_on_faithfulness_scale"] is not None else "",
                             "Relative drop": f"{dm['relative_drop']:.3f}" if dm["relative_drop"] is not None else "",
                             "Accuracy drop (points)": f"{deg['accuracy_drop_points']:.2f}" if deg["accuracy_drop_points"] is not None else "",
                             "Ratio": f"{dm['degradation_ratio']:.2f}" if dm["degradation_ratio"] is not None else ("below floor" if deg["accuracy_drop_points"] is not None else "")})
    write_table(pd.DataFrame(rows), f"{stem}_degradation", f"Degradation relative to FP16; ratio only where the accuracy drop reaches the {cfg['analysis']['ratio_floor_accuracy_points']:g}-point floor ({args.dataset}, {args.instances})")

    # sensitivity
    rows = []
    for (model, prec), s in scores.items():
        e = s.get("explanation")
        if not e:
            continue
        for t, a in e["by_threshold"].items():
            m = a["metrics"]
            rows.append({"Model": MODELS[model], "Precision": prec, "Threshold": f"{float(t)*100:g} percent",
                         "Hallucinated rate": fmt(m["hallucinated_rate"]), "Omitted rate": fmt(m["omitted_rate"]), "Sign agreement": fmt(m["sign_agreement"])})
    write_table(pd.DataFrame(rows), f"{stem}_sensitivity", f"Threshold sensitivity of the membership metrics ({args.dataset}, {args.instances})")

    # figures
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5 / 2.54, 11 / 2.54), dpi=300)
    for ax, (mk, ml) in zip(axes.ravel(), METRICS.items()):
        for model in MODELS:
            xs, ys, lo, hi = [], [], [], []
            for i, prec in enumerate(PRECISIONS):
                s = scores.get((model, prec))
                if not s or "explanation" not in s:
                    continue
                m = s["explanation"]["by_threshold"][t0]["metrics"][mk]
                if m["value"] is None:
                    continue
                xs.append(i); ys.append(m["value"]); lo.append(m["ci_low"] if m["ci_low"] is not None else m["value"]); hi.append(m["ci_high"] if m["ci_high"] is not None else m["value"])
            if xs:
                ax.plot(xs, ys, marker="o", color=COLOURS[model], label=MODELS[model], linewidth=1.4, markersize=4)
                ax.fill_between(xs, lo, hi, color=COLOURS[model], alpha=0.15, linewidth=0)
        ax.set_xticks(range(3)); ax.set_xticklabels(PRECISIONS); ax.set_title(ml, fontsize=10, color=INK); ax.grid(axis="y", color=GRID, linewidth=0.6)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / f"{stem}_fig_metrics.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(15.5 / 2.54, 7 / 2.54), dpi=300)
    for model in MODELS:
        base = scores.get((model, "FP16"))
        if not base or "explanation" not in base:
            continue
        for mk, style in (("rank_agreement", "-"), ("sign_agreement", "--"), ("hallucinated_rate", ":"), ("omitted_rate", "-.")):
            xs, ys = [], []
            f16 = faithfulness_scale(mk, base["explanation"]["by_threshold"][t0]["metrics"][mk]["value"])
            for i, prec in enumerate(PRECISIONS):
                s = scores.get((model, prec))
                if not s or "explanation" not in s or not f16:
                    continue
                v = faithfulness_scale(mk, s["explanation"]["by_threshold"][t0]["metrics"][mk]["value"])
                if v is None:
                    continue
                xs.append(i); ys.append(v / f16)
            if xs:
                ax.plot(xs, ys, style, color=COLOURS[model], linewidth=1.2, label=f"{MODELS[model]}: {METRICS[mk]}")
        acc16 = (base.get("label") or {}).get("accuracy", {}).get("value")
        if acc16:
            xs, ys = [], []
            for i, prec in enumerate(PRECISIONS):
                s = scores.get((model, prec))
                v = (s or {}).get("label", {}).get("accuracy", {}).get("value") if s else None
                if v is not None:
                    xs.append(i); ys.append(v / acc16)
            ax.plot(xs, ys, marker="s", color=COLOURS[model], linewidth=2.0, markersize=4, label=f"{MODELS[model]}: label-matching accuracy")
    ax.axhline(1.0, color=MUTED, linewidth=0.8); ax.set_xticks(range(3)); ax.set_xticklabels(PRECISIONS); ax.set_ylabel("Normalised to FP16")
    ax.legend(frameon=False, fontsize=6, ncol=2); ax.grid(axis="y", color=GRID, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIGS / f"{stem}_fig_degradation.png"); plt.close(fig)

    # relative drop from FP16 by metric (RQ4); rank agreement is left out because its FP16 value is
    # near zero for both models on Online Shoppers, where a relative drop is not meaningful
    bar_metrics = ["sign_agreement", "hallucinated_rate", "omitted_rate"]
    groups = [(m, p) for m in MODELS for p in PRECISIONS[1:] if scores.get((m, "FP16")) and scores.get((m, p))]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    width = 0.8 / max(len(bar_metrics), 1)
    for j, mk in enumerate(bar_metrics):
        vals = []
        for model, prec in groups:
            f16 = faithfulness_scale(mk, scores[(model, "FP16")]["explanation"]["by_threshold"][t0]["metrics"][mk]["value"])
            v = faithfulness_scale(mk, scores[(model, prec)]["explanation"]["by_threshold"][t0]["metrics"][mk]["value"])
            vals.append((f16 - v) / f16 if f16 and v is not None else 0.0)
        ax.bar([i + (j - 1) * width for i in range(len(groups))], vals, width, label=METRICS[mk],
               color=["#1F4E79", "#B5651D", "#6B8E23"][j])
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{MODELS[m]}\n{p}" for m, p in groups], fontsize=7)
    ax.set_ylabel("Relative drop from FP16"); ax.legend(frameon=False, fontsize=7); ax.grid(axis="y", color=GRID, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIGS / f"{stem}_fig_relative_drop.png"); plt.close(fig)
    print(f"tables under {project_rel(TABLES)}, figures under {project_rel(FIGS)} for {stem}")
    print(faith.to_string(index=False))


if __name__ == "__main__":
    main()
