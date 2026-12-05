"""Post-freeze validation: parser agreement against the author's blind annotation of study narratives.

Added after the freeze (30 October 2026). Sample built by
scripts/build_blind_validation.py from configs/post_freeze.yaml (blind_validation).

Usage (from code/):  uv run python scripts/parser_agreement_blind.py [--sheet PATH] [--second PATH] [--report PATH]

Re-parses every sampled narrative with the frozen parser rules and compares it with the annotation, using
the same statistics as scripts/parser_agreement.py (percentage agreement and Cohen's kappa for the format
decision, the driver at each rank slot and the directions; exact list; driver count). Reported on all
rows and broken down by dataset, precision and model. If the optional second sheet is filled, agreement
between the two annotators is reported with the same statistics (kappa between people).
Refuses to run until every row is filled and the annotator's declaration on the Instructions sheet is
completed with yes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from parser_agreement import statistics  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR, project_path  # noqa: E402
from thesis.generation import features_for, read_log  # noqa: E402
from thesis.parser import NarrativeParser, load_rules  # noqa: E402

POST_FREEZE = EXPERIMENTS_DIR / "configs" / "post_freeze.yaml"
DIR_NAME = {1: "increases", -1: "decreases", None: "none"}


def clean(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    return s or None


def declaration(path: Path) -> dict:
    ws = load_workbook(path, read_only=True)["Instructions"]
    out = {}
    for a, b, *_ in ws.iter_rows(values_only=True):
        if a == "Annotator name":
            out["annotator"] = clean(b)
        elif a == "Date completed":
            out["date_completed"] = str(b) if b is not None else None
        elif isinstance(a, str) and a.startswith("I annotated every row myself"):
            out["declaration"] = (clean(b) or "").lower()
    return out


def read_annotation(path: Path, datasets: list[str], n_drivers: int) -> dict[str, dict]:
    rows = {}
    for ds in datasets:
        sheet = pd.read_excel(path, sheet_name=f"Annotation_{ds}")
        for _, r in sheet.iterrows():
            fmt = clean(r["format_ok (yes/no)"])
            cnt = r["n_drivers_named"]
            rows[r["item_id"]] = {
                "dataset": ds,
                "filled": fmt is not None and not pd.isna(cnt),
                "fmt": (fmt or "").lower() == "yes",
                "count": int(cnt) if not pd.isna(cnt) else -1,
                "drivers": [clean(r.get(f"driver_{k}")) for k in range(1, n_drivers + 1)],
                "dirs": [(clean(r.get(f"direction_{k}")) or "").lower() or None for k in range(1, n_drivers + 1)],
            }
    return rows


def compare(a: dict, b: dict, n_drivers: int) -> dict:
    """One item in the shape parser_agreement.statistics expects; a is the reference side (human)."""
    dh, dp = [], []
    for k in range(n_drivers):
        if a["drivers"][k] and a["drivers"][k] == b["drivers"][k]:
            dh.append(a["dirs"][k] or "none")
            dp.append(b["dirs"][k] or "none")
    return {"fmt_h": a["fmt"], "fmt_p": b["fmt"],
            "slot_h": [d or "-" for d in a["drivers"]], "slot_p": [d or "-" for d in b["drivers"]],
            "dir_h": dh, "dir_p": dp, "cnt_h": a["count"], "cnt_p": b["count"],
            "exact": int([d for d in a["drivers"] if d] == [d for d in b["drivers"] if d])}


def parsed_side(parser: NarrativeParser, text: str, n_drivers: int) -> dict:
    p = parser.parse(text)
    named = list(p.named)[:n_drivers] + [None] * (n_drivers - min(len(p.named), n_drivers))
    drivers = [d if d in parser.features else None for d in named]
    return {"fmt": bool(p.format_ok), "count": int(p.n_named), "drivers": drivers,
            "dirs": [DIR_NAME[p.directions.get(d)] if d else None for d in drivers]}


def breakdown(items: list[dict], meta: dict[str, dict], field: str) -> dict:
    groups: dict[str, list] = {}
    for it in items:
        groups.setdefault(meta[it["item_id"]][field], []).append(it)
    return {k: statistics(v) for k, v in sorted(groups.items())}


def main() -> None:
    cfg = load_config()
    bv = yaml.safe_load(open(POST_FREEZE, encoding="utf-8"))["blind_validation"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(project_path(bv["sheet"])))
    ap.add_argument("--second", default=str(project_path(bv["second_sheet"])))
    ap.add_argument("--report", default=str(project_path(bv["report_file"])))
    args = ap.parse_args()
    n_drivers = int(cfg["generation"]["n_drivers_requested"])
    subset = json.load(open(project_path(bv["subset_file"]), encoding="utf-8"))
    meta = {it["item_id"]: it for it in subset["items"]}
    datasets = list(dict.fromkeys(it["dataset"] for it in subset["items"]))

    first = read_annotation(Path(args.sheet), datasets, n_drivers)
    missing = [i for i, r in first.items() if not r["filled"]]
    if missing:
        raise SystemExit(f"{len(missing)} rows are not annotated yet (format_ok and n_drivers_named): {missing[:10]}")
    decl = declaration(Path(args.sheet))
    if decl.get("declaration") != "yes" or not decl.get("annotator"):
        raise SystemExit("the annotator name and the declaration on the Instructions sheet must be filled in (declaration = yes)")

    rules = load_rules()
    parsers = {ds: NarrativeParser(ds, features_for(ds), rules) for ds in datasets}
    texts = {}
    for it in subset["items"]:
        _, recs, _ = read_log(OUTPUTS_DIR / "logs" / it["log"])
        texts[it["item_id"]] = next(r["final_text"] for r in recs if r["row_id"] == it["row_id"])

    items, rows = [], []
    for item_id, human in first.items():
        parsed = parsed_side(parsers[human["dataset"]], texts[item_id], n_drivers)
        it = dict(compare(human, parsed, n_drivers), item_id=item_id)
        items.append(it)
        m = meta[item_id]
        rows.append({"item_id": item_id, "dataset": m["dataset"], "model": m["model"], "precision": m["precision"], "row_id": m["row_id"],
                     "human_format_ok": human["fmt"], "parser_format_ok": parsed["fmt"],
                     "human_drivers": " > ".join(d for d in human["drivers"] if d), "parser_drivers": " > ".join(d for d in parsed["drivers"] if d),
                     "human_count": human["count"], "parser_count": parsed["count"],
                     "direction_disagreements": sum(a != b for a, b in zip(it["dir_h"], it["dir_p"]))})

    report = {
        "annotation_procedure": ("blind annotation by the author of a fresh sample of study narratives (core instances, FP16 and INT4, "
                                 "both models, both datasets); the sheet was blank, nothing was pre-filled, and model, precision and parser "
                                 "output were hidden"),
        "annotator": decl,
        "parser_version": rules["version"],
        "sample": {"n": len(items), "seed": subset["seed"], "per_cell": subset["per_cell"], "precisions": subset["precisions"]},
        "all": statistics(items),
        "by_dataset": breakdown(items, meta, "dataset"),
        "by_precision": breakdown(items, meta, "precision"),
        "by_model": breakdown(items, meta, "model"),
        "disagreements": [r for r in rows if r["human_drivers"] != r["parser_drivers"] or r["human_format_ok"] != r["parser_format_ok"]
                          or r["human_count"] != r["parser_count"] or r["direction_disagreements"]],
        "between_annotators": None,
    }
    second_path = Path(args.second)
    if second_path.exists():
        second = read_annotation(second_path, datasets, n_drivers)
        if all(r["filled"] for r in second.values()):
            decl2 = declaration(second_path)
            pairs = [dict(compare(first[i], second[i], n_drivers), item_id=i) for i in first]
            prov_path = second_path.with_name("second_annotator_provenance.json")
            prov = json.load(open(prov_path, encoding="utf-8")) if prov_path.exists() else None
            report["between_annotators"] = {"second_annotator": decl2, "provenance": prov, "all": statistics(pairs)}
        elif any(r["filled"] for r in second.values()):
            raise SystemExit("the second annotator's sheet is partly filled; finish it or remove the entries")
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    pd.DataFrame(rows).to_csv(out.with_name(out.stem + "_items.csv"), index=False)
    print(json.dumps({k: report[k] for k in ("all", "by_precision", "by_dataset")}, indent=2))
    print(f"{len(report['disagreements'])} items with any disagreement; report {out}")


if __name__ == "__main__":
    main()
