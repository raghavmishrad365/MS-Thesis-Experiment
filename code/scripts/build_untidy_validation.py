"""Post-freeze validation: a blind sample of the untidy study narratives, for the author to annotate.

Added after the freeze (5 November 2026). marks() defines when a narrative is untidy; scripts/untidy_counts.py counts
those narratives and scripts/untidy_exclusion_check.py repeats the core comparisons without them. The script itself draws a
stratified sample of 40 untidy narratives for annotation (quotas in configs/post_freeze.yaml, untidy_validation); a second
sample from the narratives the first did not touch (block untidy_validation_fresh) was drawn on 6 November 2026. The earlier
blind sample held only clean five-driver lists. No agreement on the untidy samples is reported.

Usage (from code/):  uv run python scripts/build_untidy_validation.py --block untidy_validation_fresh

A narrative counts as untidy when it carries at least one of these marks, read from the logs with the frozen parser:
  unrecognised_name  a named driver the parser cannot resolve to a feature
  cut_off            generation stopped at the token limit
  missing_direction  a recognised driver without a stated direction
  stray_text         a non-empty line that is not a numbered or bulleted item
  not_five_named     the narrative does not name exactly five distinct drivers
Every condition's core and cross-check logs are read. Narratives already in the first blind sample are left out. Within each mark
the draw cycles through the conditions (dataset, model, precision), so no condition dominates; a narrative drawn for one mark counts
for all the marks it carries, and any shortfall against the total is filled from the remaining untidy narratives.
A block with exclude_subset also leaves out that subset's narratives and any narrative with the same text as one of them.
Writes the key and a blank sheet for the author, and a second blank sheet only if the block names second_sheet.
scripts/parser_agreement_untidy.py compares the filled sheet with the frozen parser.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_blind_validation import sheet_has_annotations, write_sheet  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR, project_path  # noqa: E402
from thesis.generation import features_for, read_log  # noqa: E402
from thesis.parser import NarrativeParser, load_rules  # noqa: E402

ITEM = re.compile(r"^\s*(\d+\s*[\.\):]|[-*•])\s*")
DATASETS = ("online_shoppers", "dry_bean")
NOTES = ("This sheet holds the untidy narratives: some list fewer than five drivers, leave out a direction, name something that is not a "
         "feature, carry stray text, or stop part way through a line.",
         "Annotate each one as it stands, following the same rules as before. Do not tidy it or guess what the model meant.")
FRESH_NOTES = ("These narratives are not the ones in the earlier sheets. Read each one and enter your own answers: do not copy from an earlier "
               "sheet, and do not use a script or an AI tool to fill or adjust any cell.",)


def marks(rec: dict, parsed) -> list[str]:
    lines = [ln for ln in rec["final_text"].splitlines() if ln.strip()]
    out = []
    if parsed.unrecognised:
        out.append("unrecognised_name")
    if rec["attempts"][-1].get("finish_reason") == "length":
        out.append("cut_off")
    if any(d not in parsed.directions for d in parsed.drivers):
        out.append("missing_direction")
    if any(not ITEM.match(ln) for ln in lines):
        out.append("stray_text")
    if parsed.n_named != 5:
        out.append("not_five_named")
    return out


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="untidy_validation")
    block = ap.parse_args().block
    uv = yaml.safe_load(open(EXPERIMENTS_DIR / "configs" / "post_freeze.yaml", encoding="utf-8"))[block]
    sheet = project_path(uv["sheet"])
    second = project_path(uv["second_sheet"]) if uv.get("second_sheet") else None
    for p in (sheet, second):
        if p and sheet_has_annotations(p):
            raise SystemExit(f"{p.name} already holds annotations; refusing to overwrite it")
    rules = load_rules()
    parsers = {ds: NarrativeParser(ds, features_for(ds), rules) for ds in DATASETS}
    done = {(i["dataset"], i["model"], i["precision"], i["row_id"]) for i in
            json.load(open(OUTPUTS_DIR / "validation" / "blind" / "blind_subset.json", encoding="utf-8"))["items"]}
    seen_texts = set()
    if uv.get("exclude_subset"):
        for i in json.load(open(project_path(uv["exclude_subset"]), encoding="utf-8"))["items"]:
            done.add((i["dataset"], i["model"], i["precision"], i["row_id"]))
            seen_texts.add(next(r["final_text"] for r in read_log(OUTPUTS_DIR / "logs" / i["log"])[1] if r["row_id"] == i["row_id"]))
    pool = []
    for inst in uv["logs"]:
        for path in sorted((OUTPUTS_DIR / "logs").glob(f"*__{inst}__explanation.jsonl")):
            ds, model, prec = path.name.split("__")[:3]
            for r in read_log(path)[1]:
                if (ds, model, prec, r["row_id"]) in done or r["final_text"] in seen_texts:
                    continue
                m = marks(r, parsers[ds].parse(r["final_text"]))
                if m:
                    pool.append({"dataset": ds, "model": model, "precision": prec, "row_id": r["row_id"], "log": path.name, "marks": m,
                                 "predicted_label_name": r["predicted_label_name"], "narrative": r["final_text"]})
    print(len(pool), "untidy narratives;", dict(collections.Counter(k for it in pool for k in it["marks"])))
    rng = random.Random(int(uv["seed"]))
    rng.shuffle(pool)
    chosen: list[dict] = []
    ident = lambda it: (it["dataset"], it["model"], it["precision"], it["row_id"])
    have = set()
    for mark, quota in uv["quotas"].items():
        groups = collections.defaultdict(list)
        for it in pool:
            if mark in it["marks"] and ident(it) not in have:
                groups[(it["dataset"], it["model"], it["precision"])].append(it)
        got = sum(1 for it in chosen if mark in it["marks"])
        order = sorted(groups)
        rng.shuffle(order)
        while got < quota and any(groups[g] for g in order):
            for g in order:
                if got >= quota or not groups[g]:
                    continue
                it = groups[g].pop()
                chosen.append(it)
                have.add(ident(it))
                got += 1
    rest = [it for it in pool if ident(it) not in have]
    while len(chosen) < int(uv["total"]) and rest:
        chosen.append(rest.pop())
    chosen = chosen[: int(uv["total"])]
    by_dataset = {ds: [it for it in chosen if it["dataset"] == ds] for ds in DATASETS}
    k = 0
    key_items = []
    for ds in DATASETS:
        rng.shuffle(by_dataset[ds])
        for it in by_dataset[ds]:
            k += 1
            it["item_id"] = f"{uv['item_prefix']}{k:02d}"
            key_items.append({a: b for a, b in it.items() if a != "narrative"})
    n_drivers = int(cfg["generation"]["n_drivers_requested"])
    heading = "Blind parser validation of untidy narratives, {role}. Post-freeze addition, " + str(uv.get("added", "5 November 2026")) + "."
    notes = NOTES + (FRESH_NOTES if uv.get("exclude_subset") else ())
    sheet.parent.mkdir(parents=True, exist_ok=True)
    write_sheet(sheet, by_dataset, n_drivers, "first annotator (the author)" if second else "the author", heading=heading, extra=notes)
    if second:
        write_sheet(second, by_dataset, n_drivers, "second annotator (optional)", heading=heading, extra=notes)
    meta = {"built_by": "scripts/build_untidy_validation.py", "config": f"configs/post_freeze.yaml {block}", "seed": uv["seed"], "prefilled": False,
            "pool_size": len(pool), "pool_marks": dict(collections.Counter(a for it in pool for a in it["marks"])), "n": len(key_items), "items": key_items}
    (project_path(uv["subset_file"])).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(len(key_items), "narratives;", dict(collections.Counter(a for it in key_items for a in it["marks"])))
    print(dict(collections.Counter((i["dataset"], i["model"], i["precision"]) for i in key_items)))


if __name__ == "__main__":
    main()
