"""Post-freeze sensitivity check: do the paired changes from FP16 depend on the untidy narratives?

Added after the freeze (6 November 2026). Untidy narratives have almost no validation by a person and
cluster in Phi-3-Mini at INT4, so the core comparisons are repeated without them. Settings in configs/post_freeze.yaml
(untidy_exclusion, paired). Nothing is generated and no frozen value changes: the frozen parser reads the study logs and the frozen metric
code scores them. The marks are those of scripts/build_untidy_validation.py.

Usage (from code/):  uv run python scripts/untidy_exclusion_check.py

An instance leaves a comparison when its narrative is untidy at FP16 or at the compared level, so both sides keep the same instances. This
tests whether a result depends on those narratives. It is not a correction: untidiness may itself be an effect of quantization, so the
instances left are not a random subset, and the all-narrative results of Tables 4.9 and 4.15 remain the primary ones.
Writes outputs/results/post_freeze/untidy_exclusion.json and .md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_untidy_validation import marks  # noqa: E402
from drybean_merged_rescore import METRICS, MODELS, NAMES, holm, paired, point  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import features_for, log_path_for, read_log  # noqa: E402
from thesis.metrics import score_explanation  # noqa: E402
from thesis.parser import NarrativeParser, load_rules  # noqa: E402
from thesis.reference import load_reference  # noqa: E402

OUT = OUTPUTS_DIR / "results" / "post_freeze"
TITLES = {"online_shoppers": "Online Shoppers", "dry_bean": "Dry Bean"}


def condition(ds: str, model: str, prec: str, parser, refs: dict, cfg: dict) -> tuple[dict, set]:
    """Scores by instance and the instances whose narrative is untidy."""
    _, recs, _ = read_log(log_path_for(ds, model, prec, "core", "explanation"))
    scores, untidy = {}, set()
    for r in recs:
        parsed = parser.parse(r["final_text"])
        scores[r["row_id"]] = score_explanation(parsed.as_dict(), refs[r["row_id"]], cfg)
        if marks(r, parsed):
            untidy.add(r["row_id"])
    return scores, untidy


def main() -> None:
    cfg = load_config()
    pf = yaml.safe_load(open(EXPERIMENTS_DIR / "configs" / "post_freeze.yaml", encoding="utf-8"))
    ue, pa = pf["untidy_exclusion"], pf["paired"]
    t = f"{cfg['reference_attribution']['driver_threshold']:g}"
    rules = load_rules()
    published = json.load(open(OUT / "paired_analysis.json", encoding="utf-8"))["tables"]
    report = {"rule": ue["rule"], "threshold": t, "datasets": {}}
    lines = ["Paired change from FP16 without untidy narratives (all narratives first, then without them; Holm within each dataset)", "",
             "| Dataset | Comparison | Kept | " + " | ".join(NAMES.values()) + " |", "|---|---|---|" + "---|" * len(NAMES)]
    for ds, title in TITLES.items():
        refs = load_reference(ds)
        parser = NarrativeParser(ds, features_for(ds), rules)
        rows = []
        for model, mname in MODELS.items():
            base, base_untidy = condition(ds, model, "FP16", parser, refs, cfg)
            for prec in ue["compared"]:
                comp, comp_untidy = condition(ds, model, prec, parser, refs, cfg)
                label = f"{mname} FP16 to {prec}"
                ids = sorted(base)
                all_b, all_c = point([base[i] for i in ids], t), point([comp[i] for i in ids], t)
                all_diff = {m: all_c[m] - all_b[m] for m in METRICS}
                pub = next(r for r in published[f"{ds}_core"]["rows"] if r["label"] == label)["metrics"]
                for m in METRICS:
                    if abs(all_diff[m] - pub[m]["difference"]) > 1e-9:
                        raise SystemExit(f"{ds} {label} {m}: {all_diff[m]} does not reproduce the published {pub[m]['difference']}")
                keep = [i for i in ids if i not in base_untidy and i not in comp_untidy]
                res = paired({i: base[i] for i in keep}, {i: comp[i] for i in keep}, t, int(pa["resamples"]), int(pa["permutations"]), int(pa["seed"]), *pa["interval"])
                rows.append({"label": label, "n_all": len(ids), "n_kept": len(keep), "untidy_base": len(base_untidy), "untidy_compared": len(comp_untidy),
                             "all_difference": all_diff, "metrics": res})
        holm(rows)
        report["datasets"][ds] = rows
        for r in rows:
            lines.append(f"| {title} | {r['label']} | {r['n_kept']} of {r['n_all']} | " + " | ".join(
                f"{r['all_difference'][m]:+.3f}; {r['metrics'][m]['difference']:+.3f} [{r['metrics'][m]['ci_low']:+.3f}, {r['metrics'][m]['ci_high']:+.3f}] (p {r['metrics'][m]['p_holm']:.3f})" for m in METRICS) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "untidy_exclusion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "untidy_exclusion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
