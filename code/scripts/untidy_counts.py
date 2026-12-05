"""Post-freeze count: how many study narratives are untidy, by condition and kind.

Added after the freeze (6 November 2026): no annotation of untidy narratives is reported, so this count states how many
narratives are left without validation by a person, and where they fall. The marks and the logs read
are those of scripts/build_untidy_validation.py and configs/post_freeze.yaml (untidy_validation). Nothing is re-scored.

Usage (from code/):  uv run python scripts/untidy_counts.py
Writes outputs/results/post_freeze/untidy_counts.json and .md.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_untidy_validation import marks  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402
from thesis.generation import features_for, read_log  # noqa: E402
from thesis.parser import NarrativeParser, load_rules  # noqa: E402

OUT = OUTPUTS_DIR / "results" / "post_freeze"
DATASETS = ("online_shoppers", "dry_bean")


def main() -> None:
    uv = yaml.safe_load(open(EXPERIMENTS_DIR / "configs" / "post_freeze.yaml", encoding="utf-8"))["untidy_validation"]
    rules = load_rules()
    parsers = {ds: NarrativeParser(ds, features_for(ds), rules) for ds in DATASETS}
    blind = {(i["dataset"], i["model"], i["precision"], i["row_id"]) for i in
             json.load(open(OUTPUTS_DIR / "validation" / "blind" / "blind_subset.json", encoding="utf-8"))["items"]}
    conditions = []
    blind_marked = []
    for inst in uv["logs"]:
        for path in sorted((OUTPUTS_DIR / "logs").glob(f"*__{inst}__explanation.jsonl")):
            ds, model, prec = path.name.split("__")[:3]
            kinds: collections.Counter = collections.Counter()
            n = untidy = 0
            for r in read_log(path)[1]:
                n += 1
                m = marks(r, parsers[ds].parse(r["final_text"]))
                if m:
                    untidy += 1
                    kinds.update(m)
                    if (ds, model, prec, r["row_id"]) in blind:
                        blind_marked.append({"dataset": ds, "model": model, "precision": prec, "row_id": r["row_id"], "marks": m})
            conditions.append({"instances": inst, "dataset": ds, "model": model, "precision": prec, "n": n, "untidy": untidy,
                               "untidy_share": untidy / n, "kinds": dict(kinds)})
    total = sum(c["n"] for c in conditions)
    untidy = sum(c["untidy"] for c in conditions)
    report = {"n": total, "untidy": untidy, "untidy_share": untidy / total, "in_blind_sample": blind_marked, "outside_blind_sample": untidy - len(blind_marked),
              "conditions": conditions}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "untidy_counts.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"Untidy narratives: {untidy} of {total} ({untidy / total:.1%}); {untidy - len(blind_marked)} outside the blind sample", "",
             "| Instances | Dataset | Model | Precision | N | Untidy | Share | Kinds |", "|---|---|---|---|---|---|---|---|"]
    for c in conditions:
        lines.append(f"| {c['instances']} | {c['dataset']} | {c['model']} | {c['precision']} | {c['n']} | {c['untidy']} | {c['untidy_share']:.1%} | {c['kinds']} |")
    (OUT / "untidy_counts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("in the blind sample:", blind_marked)


if __name__ == "__main__":
    main()
