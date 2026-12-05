"""Parser agreement against the annotated validation subset (first validation, before the freeze).

Usage (from code/):  uv run python scripts/parser_agreement.py

Reads outputs/validation/annotation_sheet.xlsx and validation_subset.json,
re-parses each narrative with the current parser rules and reports, per configs/experiment.yaml
parser.agreement_statistic (both percentage agreement and Cohen's kappa):
- format: agreement on format_ok (percentage, kappa);
- drivers: exact agreement on the ordered driver list; per-slot agreement over the first five
  slots (percentage, kappa over feature names);
- directions: agreement on the direction of drivers both sides recognised (percentage, kappa);
- counts: agreement on the number of named drivers.
Every statistic is reported on all rows and, separately, on the rows the author checked.
Writes outputs/validation/parser_agreement.json. This report must exist before any scoring.

Annotation procedure: the sheet is pre-filled by Author from the narrative text alone (the parser
is not run on it). The procedure of 1 October 2026 had the author check and correct every row; it was
revised on 14 October 2026 to a random spot check (parser.annotation_spot_check in configs/experiment.yaml,
rows chosen by scripts/mark_spot_check.py and listed in outputs/validation/spot_check_items.json). The
author writes "yes" in checked_by_author on each checked row. The script refuses to run while any
spot-check row (or, without a spot-check file, any row) is unchecked, and reports how many pre-filled
cells the author changed on the checked rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import features_for, read_log  # noqa: E402
from thesis.parser import NarrativeParser, load_rules  # noqa: E402

VAL_DIR = OUTPUTS_DIR / "validation"


def kappa(a: list, b: list) -> float | None:
    if len(a) < 2 or len(set(a) | set(b)) < 2:
        return None
    return float(cohen_kappa_score(a, b))


def norm(v) -> str | None:
    """A sheet or snapshot cell as a comparable string; blanks and NaN become None."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    return s or None


def statistics(items: list[dict]) -> dict:
    """Agreement statistics over the per-item comparisons built in main()."""
    n = len(items)
    fmt_h = [it["fmt_h"] for it in items]
    fmt_p = [it["fmt_p"] for it in items]
    slot_h = [s for it in items for s in it["slot_h"]]
    slot_p = [s for it in items for s in it["slot_p"]]
    dir_h = [d for it in items for d in it["dir_h"]]
    dir_p = [d for it in items for d in it["dir_p"]]
    cnt_h = [it["cnt_h"] for it in items]
    cnt_p = [it["cnt_p"] for it in items]
    exact = sum(it["exact"] for it in items)
    return {
        "n_narratives": n,
        "format": {"percent_agreement": 100 * sum(a == b for a, b in zip(fmt_h, fmt_p)) / n, "kappa": kappa(fmt_h, fmt_p)},
        "drivers": {"exact_list_percent": 100 * exact / n,
                    "per_slot_percent": 100 * sum(a == b for a, b in zip(slot_h, slot_p)) / len(slot_h), "per_slot_kappa": kappa(slot_h, slot_p)},
        "directions": {"n_compared": len(dir_h),
                       "percent_agreement": (100 * sum(a == b for a, b in zip(dir_h, dir_p)) / len(dir_h)) if dir_h else None,
                       "kappa": kappa(dir_h, dir_p)},
        "counts": {"percent_agreement": 100 * sum(a == b for a, b in zip(cnt_h, cnt_p)) / n},
    }


def main() -> None:
    cfg = load_config()
    meta = json.load(open(VAL_DIR / "validation_subset.json", encoding="utf-8"))
    sheet = pd.read_excel(VAL_DIR / "annotation_sheet.xlsx", sheet_name="Annotation")
    if sheet["format_ok (yes/no)"].isna().all():
        raise SystemExit("the annotation sheet is not filled in yet")
    n_drivers = int(cfg["generation"]["n_drivers_requested"])
    procedure = "manual annotation by the author"
    checked_ids = list(sheet["item_id"])
    spot_ids = None
    author_check = None
    n_changed = None
    if "checked_by_author" in sheet.columns:
        is_checked = sheet["checked_by_author"].astype(str).str.strip().str.lower() == "yes"
        checked_ids = sheet.loc[is_checked, "item_id"].tolist()
        spot_path = VAL_DIR / "spot_check_items.json"
        if spot_path.exists():
            spot = json.load(open(spot_path, encoding="utf-8"))
            spot_ids, review_note = spot["item_ids"], spot.get("author_review")
            required = spot_ids
        else:
            required = list(sheet["item_id"])
        unchecked = [i for i in required if i not in checked_ids]
        if unchecked:
            raise SystemExit(f"{len(unchecked)} required rows are not yet checked by the author (column checked_by_author): {unchecked[:10]}")
        if spot_ids is None:
            procedure = "pre-filled by Author from the narrative text without running the parser; every row checked and corrected by the author"
        else:
            sc = cfg["parser"]["annotation_spot_check"]
            procedure = (f"pre-filled by Author from the narrative text without running the parser; the author checked and "
                         f"corrected {len(checked_ids)} of {len(sheet)} rows, including a random spot check of {len(spot_ids)} rows "
                         f"({sc['n_per_model']} per model, seed {sc['seed']}); the other rows are the unchecked pre-fill"
                         + (f". {review_note}" if review_note else ""))
        prefill_path = VAL_DIR / "annotation_prefill_snapshot.json"
        if prefill_path.exists():
            snap = json.load(open(prefill_path, encoding="utf-8"))
            cols = ["format_ok (yes/no)", "n_drivers_named"] + [f"{c}_{k}" for k in range(1, n_drivers + 1) for c in ("driver", "direction")]
            n_changed, rows_changed, changes = 0, [], []
            for _, r in sheet[sheet["item_id"].isin(checked_ids)].iterrows():
                before = snap.get(r["item_id"], {})
                diff = [{"item_id": r["item_id"], "column": c, "prefill": norm(before.get(c)), "author": norm(r.get(c))}
                        for c in cols if norm(before.get(c)) != norm(r.get(c))]
                n_changed += len(diff)
                changes += diff
                if diff:
                    rows_changed.append(r["item_id"])
            author_check = {"rows_checked": len(checked_ids), "checked_item_ids": checked_ids, "spot_check_item_ids": spot_ids,
                            "cells_compared": len(checked_ids) * len(cols), "cells_changed": n_changed,
                            "rows_with_any_change": len(rows_changed), "changes": changes}
    rules = load_rules()
    parser = NarrativeParser(meta["dataset"], features_for(meta["dataset"]), rules)

    narratives = {}
    for it in meta["items"]:
        _, recs, _ = read_log(OUTPUTS_DIR / "logs" / it["log"])
        narratives[it["item_id"]] = next(r["final_text"] for r in recs if r["row_id"] == it["row_id"])

    items, rows = [], []
    for _, row in sheet.iterrows():
        item = row["item_id"]
        parsed = parser.parse(narratives[item])
        h_ok = str(row["format_ok (yes/no)"]).strip().lower() == "yes"
        h_drivers = [row.get(f"driver_{k}") for k in range(1, n_drivers + 1)]
        h_drivers = [None if (isinstance(d, float) and pd.isna(d)) or d is None else str(d).strip() for d in h_drivers]
        h_dirs = [row.get(f"direction_{k}") for k in range(1, n_drivers + 1)]
        h_dirs = [None if (isinstance(d, float) and pd.isna(d)) or d is None else str(d).strip().lower() for d in h_dirs]
        p_named = list(parsed.named)[:n_drivers] + [None] * (n_drivers - min(len(parsed.named), n_drivers))
        p_named = [d if d in parser.features else (None if d is None else "?") for d in p_named]
        h_named = [d if d else None for d in h_drivers]
        dh, dp = [], []
        for k in range(n_drivers):
            if h_named[k] and p_named[k] == h_named[k]:
                dh.append(h_dirs[k] or "none")
                dp.append({1: "increases", -1: "decreases", None: "none"}[parsed.directions.get(h_named[k])])
        h_count = row.get("n_drivers_named")
        it = {"item_id": item, "fmt_h": h_ok, "fmt_p": bool(parsed.format_ok),
              "slot_h": [d or "-" for d in h_named], "slot_p": [d or "-" for d in p_named], "dir_h": dh, "dir_p": dp,
              "cnt_h": int(h_count) if not pd.isna(h_count) else -1, "cnt_p": int(parsed.n_named),
              "exact": int([d for d in h_named if d] == [d for d in p_named if d and d != "?"])}
        items.append(it)
        rows.append({"item_id": item, "checked_by_author": item in checked_ids,
                     "human_format_ok": h_ok, "parser_format_ok": parsed.format_ok,
                     "human_drivers": " > ".join(d for d in h_named if d), "parser_drivers": " > ".join(d for d in p_named if d),
                     "human_count": it["cnt_h"], "parser_count": it["cnt_p"]})

    report = {
        **statistics(items),
        "annotation_procedure": procedure,
        "cells_changed_by_author_after_prefill": n_changed,
        "author_check": author_check,
        "checked_rows_only": statistics([it for it in items if it["item_id"] in checked_ids]) if checked_ids else None,
        "parser_version": rules["version"],
        "disagreements": [r for r in rows if r["human_drivers"] != r["parser_drivers"] or r["human_format_ok"] != r["parser_format_ok"]],
    }
    with open(VAL_DIR / "parser_agreement.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    pd.DataFrame(rows).to_csv(VAL_DIR / "parser_agreement_items.csv", index=False)
    print(json.dumps({k: v for k, v in report.items() if k not in ("disagreements", "author_check")}, indent=2))
    if author_check:
        print(f"author check: {author_check['rows_checked']} rows, {author_check['cells_changed']} of {author_check['cells_compared']} "
              f"pre-filled cells changed, {author_check['rows_with_any_change']} rows with any change")
    print(f"{len(report['disagreements'])} disagreements listed in parser_agreement.json")


if __name__ == "__main__":
    main()
