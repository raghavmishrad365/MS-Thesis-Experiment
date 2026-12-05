"""Write the pre-annotation (prefill_*.json) into the validation sheet for the author to check.

Usage (from code/):  uv run python scripts/apply_annotation_prefill.py

Procedure of the first parser validation (1 October 2026): Author pre-fills the sheet from the
narrative text alone, without running the parser; the author then checks and corrects every row and writes
"yes" in checked_by_author. scripts/parser_agreement.py refuses to run until every row is checked and
reports how many cells changed. Revised on 14 October 2026: the author checks a random spot check of the
rows instead of every row
(scripts/mark_spot_check.py marks them; parser_agreement.py then requires only those rows).

Reads outputs/validation/prefill_*.json and writes into outputs/validation/annotation_sheet.xlsx
(columns format_ok, n_drivers_named, driver_k, direction_k, notes, plus a new checked_by_author column with a
yes/no drop-down), adds the procedure to the Instructions sheet, and saves annotation_prefill_snapshot.json
(the pre-filled values) so the agreement report can count the author's changes. Refuses to overwrite a sheet
that already has any checked_by_author entry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

VAL = OUTPUTS_DIR / "validation"
DIRS = {"I": "increases", "D": "decreases", "N": "none"}


def main() -> None:
    prefill: dict[str, dict] = {}
    for f in sorted(VAL.glob("prefill_*.json")):
        prefill.update(json.loads(f.read_text(encoding="utf-8"))["items"])
    wb = load_workbook(VAL / "annotation_sheet.xlsx")
    ws = wb["Annotation"]
    head = [c.value for c in ws[1]]
    if "checked_by_author" in head:
        col = head.index("checked_by_author") + 1
        if any(ws.cell(row=r, column=col).value for r in range(2, ws.max_row + 1)):
            raise SystemExit("the sheet already has checked_by_author entries; refusing to overwrite the author's work")
    else:
        col = len(head) + 1
        ws.cell(row=1, column=col, value="checked_by_author").font = Font(bold=True)
        head.append("checked_by_author")
    idx = {h: i + 1 for i, h in enumerate(head)}
    snapshot = {}
    missing = []
    for r in range(2, ws.max_row + 1):
        item = ws.cell(row=r, column=idx["item_id"]).value
        if not item:
            continue
        p = prefill.get(item)
        if p is None:
            missing.append(item)
            continue
        vals = {"format_ok (yes/no)": p["format_ok"], "n_drivers_named": str(p.get("n_named", len(p["drivers"])))}
        for k, (feat, d) in enumerate(p["drivers"][:5], start=1):
            vals[f"driver_{k}"] = feat or None
            vals[f"direction_{k}"] = DIRS[d]
        vals["notes"] = "pre-filled" + (f"; {p['note']}" if p.get("note") else "")
        for h, v in vals.items():
            ws.cell(row=r, column=idx[h], value=(int(v) if h == "n_drivers_named" else v))
        snapshot[item] = {h: v for h, v in vals.items() if h != "notes"}
    if missing:
        raise SystemExit(f"no pre-fill for {missing}")
    dv = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv)
    letter = ws.cell(row=1, column=col).column_letter
    dv.add(f"{letter}2:{letter}{ws.max_row}")
    guide = wb["Instructions"]
    for line in [
        "",
        "PROCEDURE CHANGE (1 October 2026, decided by Raghav): every row has been PRE-FILLED by author from the narrative text alone, without running the parser.",
        "Your task: read each narrative, check every pre-filled cell against it, correct anything you disagree with, then write yes in checked_by_author for that row.",
        "Directions record the word the narrative states (increases or decreases), even where the reason that follows contradicts it.",
        "scripts/parser_agreement.py will not run until every row says yes; it reports how many cells you changed.",
    ]:
        guide.append([line])
    wb.save(VAL / "annotation_sheet.xlsx")
    (VAL / "annotation_prefill_snapshot.json").write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"pre-filled {len(snapshot)} rows; checked_by_author column at {letter}")


if __name__ == "__main__":
    main()
