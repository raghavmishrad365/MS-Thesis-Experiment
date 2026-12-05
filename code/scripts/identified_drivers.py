"""Post-freeze analysis: the count behind the two membership rates, and why their relative drops coincide.

Added after the freeze (5 November 2026): a check against the output file of the identical relative drops of the
hallucinated-driver and omitted-driver rates. They are correct, and this script shows why. With I correctly
identified drivers, N named drivers and G genuine drivers, the hallucinated-driver rate is 1 - I/N and the omitted-driver rate is
1 - I/G. On the higher-is-better scale the relative drop from FP16 to a level is therefore 1 - (I'/N')/(I/N) and 1 - (I'/G')/(I/G).
G is the same at every precision, because the instances are the same, so when N' = N both equal 1 - I'/I, in every bootstrap
resample too. The two rates are then one measurement in relative terms, and when N' differs only slightly they nearly coincide.

Usage (from code/):  uv run python scripts/identified_drivers.py
Reads the per-instance score files only. Writes outputs/results/post_freeze/identified_drivers.json and .md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

SCORES = OUTPUTS_DIR / "results" / "scores"
OUT = OUTPUTS_DIR / "results" / "post_freeze"
MODELS = {"phi3_mini": "Phi-3-Mini", "llama3_8b": "Llama-3-8B"}
DATASETS = {"online_shoppers": "Online Shoppers", "dry_bean": "Dry Bean"}


def main() -> None:
    rows = []
    for ds, dn in DATASETS.items():
        for m, mn in MODELS.items():
            base = None
            for p in ("FP16", "INT8", "INT4"):
                d = pd.read_csv(SCORES / f"{ds}__{m}__{p}__core_instances.csv")
                e = d[d["kind"] == "explanation"]
                named, halluc, genuine, omitted = e["n_named"].sum(), e["hallucinated"].sum(), e["n_genuine"].sum(), e["omitted"].sum()
                ident_n, ident_g = named - halluc, genuine - omitted
                row = {"dataset": dn, "model": mn, "precision": p, "named": int(named), "genuine": int(genuine),
                       "identified": int(ident_n), "identified_check": int(ident_g), "hallucinated_rate": float(halluc / named), "omitted_rate": float(omitted / genuine)}
                if base is None:
                    base = row
                else:
                    fh = lambda r: 1 - r["hallucinated_rate"]
                    fo = lambda r: 1 - r["omitted_rate"]
                    row["relative_drop_hallucinated"] = (fh(base) - fh(row)) / fh(base)
                    row["relative_drop_omitted"] = (fo(base) - fo(row)) / fo(base)
                    row["relative_change_identified"] = (base["identified"] - row["identified"]) / base["identified"]
                rows.append(row)
    assert all(r["identified"] == r["identified_check"] for r in rows), "named minus hallucinated must equal genuine minus omitted"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "identified_drivers.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["Correctly identified drivers per condition, 5 percent threshold", "", "| Dataset | Model | Precision | Named | Genuine | Identified | Relative drop, 1 minus hallucinated rate | Relative drop, 1 minus omitted rate |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a, b = r.get("relative_drop_hallucinated"), r.get("relative_drop_omitted")
        lines.append(f"| {r['dataset']} | {r['model']} | {r['precision']} | {r['named']} | {r['genuine']} | {r['identified']} | {'' if a is None else f'{a:+.3f}'} | {'' if b is None else f'{b:+.3f}'} |")
    (OUT / "identified_drivers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
