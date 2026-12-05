"""The 50-narrative validation subset and its blind annotation sheet (first parser validation, before the freeze).

Usage (from code/):  uv run python scripts/build_validation_subset.py [--instances pilot]

Samples FP16 narratives across both models from the explanation logs of the given instance set
(configs/experiment.yaml parser.validation_split, default 25 Phi-3-Mini and 25 Llama-3-8B,
stratified by predicted label, seed 42) and writes:
- outputs/validation/validation_subset.json   (which narratives, in sheet order)
- outputs/validation/annotation_sheet.xlsx    (one row per narrative; the author fills the driver
  and direction columns by hand WITHOUT seeing the parser output; a Features sheet lists the
  canonical names and the direction words for drop-down validation)
The parser output is deliberately absent from the sheet. scripts/parser_agreement.py compares
the filled sheet with the parser and reports agreement before any scoring.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import features_for, log_path_for, read_log  # noqa: E402

OUT_DIR = OUTPUTS_DIR / "validation"


def sample(records: list[dict], n: int, seed: int) -> list[dict]:
    df = pd.DataFrame({"i": range(len(records)), "label": [r["predicted_label_name"] for r in records]})
    if n >= len(df):
        return records
    rng = np.random.RandomState(seed)
    picked = []
    for label, grp in df.groupby("label"):
        k = int(round(n * len(grp) / len(df)))
        picked.extend(rng.choice(grp["i"].values, size=min(k, len(grp)), replace=False).tolist())
    while len(picked) < n:
        rest = [i for i in df["i"] if i not in picked]
        picked.append(int(rng.choice(rest)))
    return [records[i] for i in sorted(picked[:n])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="pilot")
    ap.add_argument("--dataset", default="online_shoppers")
    args = ap.parse_args()
    cfg = load_config()
    pcfg = cfg["parser"]
    precision = pcfg["validation_precision"]
    items = []
    for model, n in pcfg["validation_split"].items():
        path = log_path_for(args.dataset, model, precision, args.instances, "explanation")
        if not path.exists():
            print(f"missing log for {model} {precision} {args.instances}: {path.name}; skipped")
            continue
        _, recs, _ = read_log(path)
        for r in sample(recs, int(n), cfg["seed"]):
            items.append({"model": model, "precision": precision, "row_id": r["row_id"], "predicted_label_name": r["predicted_label_name"],
                          "log": path.name, "narrative": r["final_text"], "n_attempts": r["n_attempts"]})
    if not items:
        raise SystemExit("no narratives available")
    rng = np.random.RandomState(cfg["seed"])
    order = rng.permutation(len(items))
    items = [dict(items[i], item_id=f"V{k+1:02d}") for k, i in enumerate(order)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "validation_subset.json", "w", encoding="utf-8") as fh:
        json.dump({"dataset": args.dataset, "instances": args.instances, "precision": precision, "seed": cfg["seed"],
                   "n": len(items), "items": [{k: v for k, v in it.items() if k != "narrative"} for it in items]}, fh, indent=2)

    features = features_for(args.dataset)
    n_drivers = int(cfg["generation"]["n_drivers_requested"])
    wb = Workbook()
    ws = wb.active
    ws.title = "Annotation"
    head = ["item_id", "narrative", "format_ok (yes/no)", "n_drivers_named"]
    for k in range(1, n_drivers + 1):
        head += [f"driver_{k}", f"direction_{k}"]
    head += ["notes"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
    for it in items:
        ws.append([it["item_id"], it["narrative"], None, None] + [None] * (2 * n_drivers) + [None])
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 90
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    feat = wb.create_sheet("Features")
    feat.append(["feature"])
    for f in features:
        feat.append([f])
    feat.append([])
    feat.append(["direction"])
    feat.append(["increases"])
    feat.append(["decreases"])
    feat.append(["none"])
    n_rows = len(items) + 1
    dv_feat = DataValidation(type="list", formula1=f"=Features!$A$2:$A${len(features)+1}", allow_blank=True)
    dv_dir = DataValidation(type="list", formula1=f"=Features!$A${len(features)+4}:$A${len(features)+6}", allow_blank=True)
    dv_yes = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv_feat)
    ws.add_data_validation(dv_dir)
    ws.add_data_validation(dv_yes)
    dv_yes.add(f"C2:C{n_rows}")
    for k in range(n_drivers):
        col_f = 5 + 2 * k
        col_d = col_f + 1
        dv_feat.add(f"{ws.cell(row=2, column=col_f).column_letter}2:{ws.cell(row=2, column=col_f).column_letter}{n_rows}")
        dv_dir.add(f"{ws.cell(row=2, column=col_d).column_letter}2:{ws.cell(row=2, column=col_d).column_letter}{n_rows}")
    guide = wb.create_sheet("Instructions")
    for line in [
        "Blind annotation of the parser validation subset (proposal 7.5).",
        "For each narrative: mark format_ok yes if it is a numbered list of drivers each with a stated direction, otherwise no.",
        "Enter the drivers in the order the narrative gives them, choosing the canonical feature name from the drop-down; leave a slot empty when the name matches no feature (an invented feature) and note it in notes.",
        "Enter the stated direction for each driver (increases, decreases, or none when no direction is stated).",
        "n_drivers_named is the number of distinct drivers the narrative names, including invented ones.",
        "Do not consult the parser output. Save the file in place; scripts/parser_agreement.py reads it.",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 120
    wb.save(OUT_DIR / "annotation_sheet.xlsx")
    counts = pd.Series([it["model"] for it in items]).value_counts().to_dict()
    print(f"{len(items)} narratives ({counts}); written {OUT_DIR / 'annotation_sheet.xlsx'}")


if __name__ == "__main__":
    main()
