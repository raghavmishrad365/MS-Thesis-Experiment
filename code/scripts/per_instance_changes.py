"""Per-instance view of the precision effect: is a change in a mean spread over many instances or concentrated on a few?

Usage (from code/):  uv run python scripts/per_instance_changes.py

Motivation: compression damage can concentrate on a subset of inputs (Hooker et al., 2019), and the per-instance
scores allow the distribution to be compared, not just the mean; the FP16 pilot also showed that both models
open with the same feature almost regardless of the instance. Reads only the
per-instance score files written by scripts/score_condition.py and, for each dataset, model and quantized level,
compares every instance with the same instance at FP16:
  identical list     the ordered driver list is unchanged
  same set           the same drivers in any order
  worse / better     the number of hallucinated drivers rose / fell
and reports the most frequent first-named driver of each condition with its share.
Writes outputs/results/tables/<dataset>_core_per_instance_changes.csv and .md. Nothing is typed by hand.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

SCORES = OUTPUTS_DIR / "results" / "scores"
TABLES = OUTPUTS_DIR / "results" / "tables"
MODELS = {"phi3_mini": "Phi-3-Mini", "llama3_8b": "Llama-3-8B"}


def explanations(dataset: str, model: str, precision: str) -> pd.DataFrame:
    df = pd.read_csv(SCORES / f"{dataset}__{model}__{precision}__core_instances.csv")
    df = df[(df["kind"] == "explanation") & (~df["format_failed"].astype(bool))].copy()
    df["drivers"] = df["drivers"].fillna("")
    return df.set_index("row_id")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for dataset in ("online_shoppers", "dry_bean"):
        rows = []
        for model, name in MODELS.items():
            base = explanations(dataset, model, "FP16")
            for prec in ("FP16", "INT8", "INT4"):
                cur = explanations(dataset, model, prec)
                first = cur["drivers"].str.split(" > ").str[0]
                top = first.value_counts()
                row = {"Model": name, "Precision": prec, "n": len(cur),
                       "Most frequent first driver": f"{top.index[0]} ({top.iloc[0] / len(cur):.2f})"}
                if prec != "FP16":
                    ids = base.index.intersection(cur.index)
                    b, c = base.loc[ids], cur.loc[ids]
                    same_list = (b["drivers"] == c["drivers"]).mean()
                    same_set = pd.Series([set(x.split(" > ")) == set(y.split(" > ")) for x, y in zip(b["drivers"], c["drivers"])]).mean()
                    d = c["hallucinated"] - b["hallucinated"]
                    row.update({"Paired n": str(len(ids)), "Identical list": f"{same_list:.2f}", "Same set": f"{same_set:.2f}",
                                "Hallucinated: worse": f"{(d > 0).mean():.2f}", "Hallucinated: better": f"{(d < 0).mean():.2f}",
                                "Hallucinated: unchanged": f"{(d == 0).mean():.2f}", "Mean change in hallucinated drivers": f"{d.mean():+.3f}"})
                rows.append(row)
        df = pd.DataFrame(rows)
        stem = f"{dataset}_core_per_instance_changes"
        df.to_csv(TABLES / f"{stem}.csv", index=False)
        cols = list(df.columns)
        lines = [f"Per-instance changes from FP16 and the most frequent first-named driver ({dataset}, core); shares of instances", "",
                 "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
        (TABLES / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
