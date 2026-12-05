"""Post-freeze validation: a fresh blind sample of study narratives for the author to annotate.

Added after the freeze (30 October 2026): the author annotates a
fresh sample himself, blind to the parser output and to the condition, and the sample includes INT4
narratives. Design parameters in configs/post_freeze.yaml (blind_validation); the frozen
experiment.yaml is only read.

Usage (from code/):  uv run python scripts/build_blind_validation.py

Samples explanation narratives from the core logs of each dataset, model and precision listed in the
config, stratified by predicted label, with no instance repeated within a dataset. Writes:
- blind_subset.json            which narratives, in sheet order, with model and precision (the key)
- annotation_sheet_blind.xlsx  one sheet per dataset; no model, precision or parser output shown;
                               cells are blank (nothing is pre-filled by anyone)
- annotation_sheet_blind_second.xlsx  the same sheet for an optional second annotator
The script refuses to overwrite a sheet that already has annotations in it.
scripts/parser_agreement_blind.py compares the filled sheet with the frozen parser.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, project_path  # noqa: E402
from thesis.generation import features_for, log_path_for, read_log  # noqa: E402

POST_FREEZE = EXPERIMENTS_DIR / "configs" / "post_freeze.yaml"
DATASET_TITLES = {"online_shoppers": "Online Shoppers", "dry_bean": "Dry Bean"}


def stratified(records: list[dict], n: int, key: str, rng: np.random.RandomState, exclude: set) -> list[dict]:
    pool = [r for r in records if r["row_id"] not in exclude and not r.get("format_failed")]
    df = pd.DataFrame({"i": range(len(pool)), "label": [r[key] for r in pool]})
    picked: list[int] = []
    for _, grp in df.groupby("label", sort=True):
        k = int(round(n * len(grp) / len(df)))
        picked += rng.choice(grp["i"].values, size=min(k, len(grp)), replace=False).tolist()
    picked = picked[:n]
    while len(picked) < n:
        rest = [i for i in df["i"] if i not in picked]
        picked.append(int(rng.choice(rest)))
    return [pool[i] for i in sorted(picked)]


def sheet_has_annotations(path: Path) -> bool:
    if not path.exists():
        return False
    wb = load_workbook(path, read_only=True)
    for ws in wb.worksheets:
        if not ws.title.startswith("Annotation"):
            continue
        for row in ws.iter_rows(min_row=2, min_col=3, values_only=True):
            if any(v not in (None, "") for v in row):
                return True
    return False


def write_sheet(path: Path, by_dataset: dict[str, list[dict]], n_drivers: int, annotator_role: str,
                heading: str = "Blind parser validation, {role}. Post-freeze addition, 30 October 2026.", extra: tuple[str, ...] = ()) -> None:
    wb = Workbook()
    wb.remove(wb.active)
    guide = wb.create_sheet("Instructions")
    lines = [
        heading.format(role=annotator_role),
        *extra,
        "",
        "Fill in every row of each Annotation sheet from the narrative text alone. Do not look at the parser output, the score files,",
        "blind_subset.json or any other file that says which model or precision wrote a narrative.",
        "",
        "format_ok: yes if the narrative gives at least one numbered or bulleted driver line that names a feature and states a direction",
        "  (the frozen format rule); otherwise no.",
        "n_drivers_named: the number of distinct drivers the narrative names in its list, including names that match no feature.",
        "driver_k: the k-th driver in the narrative's order, chosen from the drop-down of canonical feature names. If the name matches",
        "  no feature (an invented or unclear feature), leave the slot empty and write the name in notes. If a feature is named twice,",
        "  count only its first position.",
        "direction_k: increases, decreases, or none when the line states no direction. Read the direction toward a purchase",
        "  (Online Shoppers) or toward the predicted variety (Dry Bean), as the prompt asked.",
        "Text after the list that is not a driver line (for example unrelated text) is ignored; mention it in notes.",
        "",
        "When every row is done, fill the three cells below and save the file in place.",
    ]
    for line in lines:
        guide.append([line])
    guide.append([])
    guide.append(["Annotator name", None])
    guide.append(["Date completed", None])
    guide.append(["I annotated every row myself, without AI assistance and without seeing the parser output (yes/no)", None])
    for r in range(len(lines) + 2, len(lines) + 5):
        guide.cell(row=r, column=1).font = Font(bold=True)
        guide.cell(row=r, column=2).fill = PatternFill("solid", fgColor="FFF2CC")
    guide.column_dimensions["A"].width = 130
    guide.column_dimensions["B"].width = 30
    dv_decl = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    guide.add_data_validation(dv_decl)
    dv_decl.add(f"B{len(lines) + 4}")

    for ds, items in by_dataset.items():
        features = features_for(ds)
        lists = wb.create_sheet(f"Features_{ds}")
        lists.append(["feature"])
        for f in features:
            lists.append([f])
        lists.append([])
        lists.append(["direction"])
        for d in ("increases", "decreases", "none"):
            lists.append([d])
        ws = wb.create_sheet(f"Annotation_{ds}")
        head = ["item_id", "narrative", "format_ok (yes/no)", "n_drivers_named"]
        for k in range(1, n_drivers + 1):
            head += [f"driver_{k}", f"direction_{k}"]
        head += ["notes"]
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
        for it in items:
            ws.append([it["item_id"], it["narrative"]] + [None] * (2 + 2 * n_drivers + 1))
        ws.column_dimensions["A"].width = 8
        ws.column_dimensions["B"].width = 90
        for row in ws.iter_rows(min_row=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "C2"
        n_rows = len(items) + 1
        nf = len(features)
        dv_feat = DataValidation(type="list", formula1=f"=Features_{ds}!$A$2:$A${nf + 1}", allow_blank=True)
        dv_dir = DataValidation(type="list", formula1=f"=Features_{ds}!$A${nf + 4}:$A${nf + 6}", allow_blank=True)
        dv_yes = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
        for dv in (dv_feat, dv_dir, dv_yes):
            ws.add_data_validation(dv)
        dv_yes.add(f"C2:C{n_rows}")
        for k in range(n_drivers):
            cf = ws.cell(row=1, column=5 + 2 * k).column_letter
            cd = ws.cell(row=1, column=6 + 2 * k).column_letter
            dv_feat.add(f"{cf}2:{cf}{n_rows}")
            dv_dir.add(f"{cd}2:{cd}{n_rows}")
    order = [f"Annotation_{ds}" for ds in by_dataset] + ["Instructions"] + [f"Features_{ds}" for ds in by_dataset]
    wb._sheets = [wb[name] for name in order]
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def main() -> None:
    cfg = load_config()
    bv = yaml.safe_load(open(POST_FREEZE, encoding="utf-8"))["blind_validation"]
    sheet_path = project_path(bv["sheet"])
    second_path = project_path(bv["second_sheet"])
    for p in (sheet_path, second_path):
        if sheet_has_annotations(p):
            raise SystemExit(f"{p.name} already holds annotations; refusing to overwrite it")
    rng = np.random.RandomState(int(bv["seed"]))
    n_drivers = int(cfg["generation"]["n_drivers_requested"])
    models = list(cfg["models"].keys())
    by_dataset: dict[str, list[dict]] = {}
    key_items = []
    for ds, n in bv["per_cell"].items():
        used: set = set()
        items = []
        for model in models:
            for precision in bv["precisions"]:
                path = log_path_for(ds, model, precision, bv["instances"], "explanation")
                _, recs, _ = read_log(path)
                picked = stratified(recs, int(n), bv["stratify_on"], rng, used if bv["distinct_rows_within_dataset"] else set())
                used |= {r["row_id"] for r in picked}
                items += [{"dataset": ds, "model": model, "precision": precision, "row_id": r["row_id"],
                           "predicted_label_name": r["predicted_label_name"], "log": path.name,
                           "n_attempts": r["n_attempts"], "narrative": r["final_text"]} for r in picked]
        order = rng.permutation(len(items))
        by_dataset[ds] = [items[i] for i in order]
    k = 0
    for ds in by_dataset:
        for it in by_dataset[ds]:
            k += 1
            it["item_id"] = f"{bv['item_prefix']}{k:02d}"
            key_items.append({kk: vv for kk, vv in it.items() if kk != "narrative"})

    write_sheet(sheet_path, by_dataset, n_drivers, "first annotator (the author)")
    write_sheet(second_path, by_dataset, n_drivers, "second annotator (optional)")
    meta = {"built_by": "scripts/build_blind_validation.py", "config": "configs/post_freeze.yaml blind_validation",
            "seed": bv["seed"], "instances": bv["instances"], "precisions": bv["precisions"], "per_cell": bv["per_cell"],
            "prefilled": False, "n": len(key_items), "items": key_items}
    with open(project_path(bv["subset_file"]), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    counts = pd.DataFrame(key_items).groupby(["dataset", "model", "precision"]).size()
    print(counts.to_string())
    print(f"{len(key_items)} narratives; sheets written to {sheet_path.parent}")


if __name__ == "__main__":
    main()
