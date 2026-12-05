"""Score one condition (or every logged condition) from its logs; never from anything typed by hand.

Usage (from code/):
  uv run python scripts/score_condition.py --dataset online_shoppers --model phi3_mini --precision FP16 --instances pilot
  uv run python scripts/score_condition.py --all

Metric definitions in src/thesis/metrics.py. Reads the explanation and
label logs of a condition, re-parses every final narrative with the frozen parser rules (so a
parser fix before the freeze re-scores old logs consistently), scores each instance against the
reference records at the 5, 2.5 and 10 percent thresholds, aggregates with bootstrap intervals,
and writes outputs/results/scores/<condition>.json plus a per-instance CSV.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.analysis import aggregate_explanations, aggregate_labels  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import LOGS_DIR, features_for, log_path_for, read_log  # noqa: E402
from thesis.metrics import score_explanation, score_label, thresholds_of  # noqa: E402
from thesis.parser import LabelParser, NarrativeParser, load_rules  # noqa: E402
from thesis.prompts import load_descriptions  # noqa: E402
from thesis.reference import load_reference  # noqa: E402

SCORES_DIR = OUTPUTS_DIR / "results" / "scores"


def score_condition(dataset: str, model: str, precision: str, instances: str, cfg: dict) -> dict | None:
    exp_path = log_path_for(dataset, model, precision, instances, "explanation")
    lab_path = log_path_for(dataset, model, precision, instances, "label")
    if not exp_path.exists() and not lab_path.exists():
        return None
    refs = load_reference(dataset)
    features = features_for(dataset)
    rules = load_rules()
    parser = NarrativeParser(dataset, features, rules)
    label_parser = LabelParser(load_descriptions(cfg)[dataset]["label_options"], rules)
    condition = f"{dataset}__{model}__{precision}__{instances}"
    result = {"condition": condition, "dataset": dataset, "model": model, "precision": precision, "instances": instances,
              "parser_version": rules["version"], "thresholds": thresholds_of(cfg)}
    rows = []

    if exp_path.exists():
        header, recs, resumes = read_log(exp_path)
        scored = []
        n_failed = 0
        for r in recs:
            parsed = parser.parse(r["final_text"])            # re-parse with the current rules
            if not parsed.format_ok:
                n_failed += 1
                rows.append({"row_id": r["row_id"], "kind": "explanation", "format_failed": True, "n_attempts": r["n_attempts"]})
                continue
            s = score_explanation(parsed.as_dict(), refs[r["row_id"]], cfg)
            s["row_id"] = r["row_id"]
            scored.append(s)
            t = thresholds_of(cfg)[0]
            rows.append({"row_id": r["row_id"], "kind": "explanation", "format_failed": False, "n_attempts": r["n_attempts"],
                         "predicted_label": r["predicted_label_name"], "n_named": s["n_named"], "n_recognised": s["n_recognised"],
                         "tau": s["rank"]["tau"], "tau_excluded": s["rank"]["excluded_reason"],
                         "n_genuine": s["by_threshold"][t]["n_genuine"], "hallucinated": s["by_threshold"][t]["hallucinated"],
                         "omitted": s["by_threshold"][t]["omitted"], "sign_n": s["by_threshold"][t]["sign_n"],
                         "sign_matches": s["by_threshold"][t]["sign_matches"], "drivers": " > ".join(s["drivers"]),
                         "completion_tokens": r["attempts"][-1]["completion_tokens"], "seconds": r["attempts"][-1]["seconds"]})
        result["explanation"] = {
            "log": exp_path.name, "run_ids": sorted({r.get("run_id") for r in recs if r.get("run_id")}),
            "n_resumes": len(resumes), "header_environment": (header or {}).get("environment"),
            "model_file_sha256": (header or {}).get("model_file", {}).get("sha256"),
            "retries": sum(1 for r in recs if r["n_attempts"] > 1),
            "by_threshold": {t: aggregate_explanations(scored, len(recs), n_failed, cfg, t) for t in thresholds_of(cfg)},
            "generation": {
                "mean_completion_tokens": float(pd.Series([r["attempts"][-1]["completion_tokens"] for r in recs]).mean()) if recs else None,
                "mean_seconds": float(pd.Series([sum(a["seconds"] for a in r["attempts"]) for r in recs]).mean()) if recs else None,
                "finish_reasons": dict(pd.Series([r["attempts"][-1]["finish_reason"] for r in recs]).value_counts()) if recs else {},
            },
        }
        result["explanation"]["generation"]["finish_reasons"] = {str(k): int(v) for k, v in result["explanation"]["generation"]["finish_reasons"].items()}

    if lab_path.exists():
        header, recs, resumes = read_log(lab_path)
        scored = []
        for r in recs:
            parsed = label_parser.parse(r["final_text"])
            s = score_label(parsed, refs[r["row_id"]])
            scored.append(s)
            rows.append({"row_id": r["row_id"], "kind": "label", "format_failed": not s["format_ok"], "n_attempts": r["n_attempts"],
                         "predicted_label": s["predicted"], "stated_label": s["stated"], "label_match": s["match"],
                         "completion_tokens": r["attempts"][-1]["completion_tokens"], "seconds": r["attempts"][-1]["seconds"]})
        result["label"] = {
            "log": lab_path.name, "run_ids": sorted({r.get("run_id") for r in recs if r.get("run_id")}), "n_resumes": len(resumes),
            "model_file_sha256": (header or {}).get("model_file", {}).get("sha256"),
            "retries": sum(1 for r in recs if r["n_attempts"] > 1),
            **aggregate_labels(scored, len(recs), cfg),
        }

    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCORES_DIR / f"{condition}.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    pd.DataFrame(rows).to_csv(SCORES_DIR / f"{condition}_instances.csv", index=False)
    return result


def print_summary(res: dict) -> None:
    print(f"== {res['condition']}")
    if "explanation" in res:
        e = res["explanation"]
        for t, a in e["by_threshold"].items():
            m = a["metrics"]
            fmt = lambda k: ("n/a" if m[k]["value"] is None else f"{m[k]['value']:.3f} [{m[k]['ci_low']:.3f}, {m[k]['ci_high']:.3f}]")
            print(f"  t={t}: n={a['n_total']} failed={a['n_format_failed']} scored={a['n_scored']} eff_n(tau)={a['effective_n']['rank_agreement']} | "
                  f"tau {fmt('rank_agreement')} sign {fmt('sign_agreement')} halluc {fmt('hallucinated_rate')} omit {fmt('omitted_rate')}")
        print(f"  retries {e['retries']}; mean tokens {e['generation']['mean_completion_tokens']:.0f}; mean s {e['generation']['mean_seconds']:.1f}; finish {e['generation']['finish_reasons']}")
    if "label" in res:
        l = res["label"]
        a = l["accuracy"]
        acc = "n/a" if a["value"] is None else f"{a['value']:.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}]"
        print(f"  label: n={l['n_total']} failed={l['n_label_format_failed']} accuracy {acc}; retries {l['retries']}; stated {l['stated_label_counts']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--model")
    ap.add_argument("--precision")
    ap.add_argument("--instances", default="core")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    if args.all:
        seen = set()
        for p in sorted(LOGS_DIR.glob("*__*__*__*__*.jsonl")):
            parts = p.stem.split("__")
            if len(parts) != 5:
                continue
            key = tuple(parts[:4])
            if key in seen:
                continue
            seen.add(key)
            res = score_condition(*key, cfg)
            if res:
                print_summary(res)
        return
    res = score_condition(args.dataset, args.model, args.precision, args.instances, cfg)
    if res is None:
        raise SystemExit("no logs for that condition")
    print_summary(res)


if __name__ == "__main__":
    main()
