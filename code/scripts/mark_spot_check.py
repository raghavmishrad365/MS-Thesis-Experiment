"""Mark the author's random spot check of the pre-filled parser validation sheet.

Usage (from code/):  uv run python scripts/mark_spot_check.py

Procedure revised on 14 October 2026. The sheet stays pre-filled by Author from the narrative text alone;
instead of checking every row, the author checks and corrects a random spot check of
parser.annotation_spot_check.n_per_model rows per model (seed parser.annotation_spot_check.seed, configs/experiment.yaml).
scripts/parser_agreement.py then requires those rows to be checked, computes agreement on all 50 rows and
reports how often the author changed the pre-fill on the spot-check rows.

Writes a spot_check column (yes on the selected rows) into outputs/validation/annotation_sheet.xlsx, highlights
the selected rows, adds the revised procedure to the Instructions sheet and saves the selection to
outputs/validation/spot_check_items.json. Refuses to run if the selection file exists or any row is already
marked checked_by_author, so the selection cannot change after the author has started.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402

VAL = OUTPUTS_DIR / "validation"
FILL = PatternFill(start_color="FFFF99", end_color="FFFF99", fill_type="solid")


def select(items: list[dict], n_per_model: int, seed: int) -> list[str]:
    """n_per_model item ids per model, sampled with a fixed seed from the ids sorted per model."""
    rng = random.Random(seed)
    chosen = []
    for model in sorted({it["model"] for it in items}):
        ids = sorted(it["item_id"] for it in items if it["model"] == model)
        chosen += rng.sample(ids, n_per_model)
    return sorted(chosen)


def main() -> None:
    cfg = load_config()["parser"]["annotation_spot_check"]
    out = VAL / "spot_check_items.json"
    if out.exists():
        raise SystemExit(f"{out.name} already exists; the spot-check selection is fixed")
    meta = json.loads((VAL / "validation_subset.json").read_text(encoding="utf-8"))
    chosen = select(meta["items"], int(cfg["n_per_model"]), int(cfg["seed"]))

    wb = load_workbook(VAL / "annotation_sheet.xlsx")
    ws = wb["Annotation"]
    head = [c.value for c in ws[1]]
    checked_col = head.index("checked_by_author") + 1
    if any(ws.cell(row=r, column=checked_col).value for r in range(2, ws.max_row + 1)):
        raise SystemExit("rows are already marked checked_by_author; refusing to change the sheet")
    if "spot_check" in head:
        raise SystemExit("the sheet already has a spot_check column")
    col = len(head) + 1
    ws.cell(row=1, column=col, value="spot_check").font = Font(bold=True)
    id_col = head.index("item_id") + 1
    marked = []
    for r in range(2, ws.max_row + 1):
        item = ws.cell(row=r, column=id_col).value
        if item in chosen:
            ws.cell(row=r, column=col, value="yes")
            for c in range(1, col + 1):
                ws.cell(row=r, column=c).fill = FILL
            marked.append(item)
    if sorted(marked) != chosen:
        raise SystemExit(f"selected ids not all found in the sheet: {sorted(set(chosen) - set(marked))}")

    guide = wb["Instructions"]
    for line in [
        "",
        f"PROCEDURE REVISED (14 October 2026, decided by Raghav): instead of checking every row, check the {len(chosen)} rows highlighted in yellow (spot_check = yes), "
        f"chosen at random, {cfg['n_per_model']} per model, seed {cfg['seed']}.",
        "For each highlighted row: read the narrative, check every pre-filled cell, correct anything you disagree with, then write yes in checked_by_author.",
        "The other rows stay as pre-filled. scripts/parser_agreement.py runs once the highlighted rows say yes; it reports how many cells you changed on them.",
    ]:
        guide.append([line])
    wb.save(VAL / "annotation_sheet.xlsx")
    out.write_text(json.dumps({"decision": "17 revised, 14 October 2026", "n_per_model": cfg["n_per_model"],
                               "seed": cfg["seed"], "item_ids": chosen}, indent=1), encoding="utf-8")
    print(f"spot check marked on {len(chosen)} rows: {', '.join(chosen)}")


if __name__ == "__main__":
    main()
