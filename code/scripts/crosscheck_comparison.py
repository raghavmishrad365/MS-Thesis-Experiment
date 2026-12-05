"""Toolchain cross-check: Phi-3-Mini under llama.cpp GGUF and bitsandbytes on the same 200 instances.

Usage (from code/):  uv run python scripts/crosscheck_comparison.py

One model (Phi-3-Mini) is also loaded with bitsandbytes 8-bit and 4-bit and compared with its GGUF arm to rule out
toolchain artefacts. The 200 cross-check instances are a stratified subset of the core 300, so both toolchains are
scored on identical instances. Table layout: rows 8-bit and 4-bit, GGUF against bitsandbytes; the four faithfulness
metrics with 95 percent bootstrap intervals; the reading rule is whether the two toolchains agree within their intervals. The GGUF rows are
re-scored from the core logs restricted to the cross-check ids, the bitsandbytes rows from the cross-check logs, both
with the frozen parser and the same scoring and bootstrap functions as scripts/score_condition.py. An FP16 GGUF row on
the same ids is added for reference. Label-matching accuracy is reported alongside.

Writes outputs/results/scores/online_shoppers__phi3_mini__crosscheck_toolchain.json and
outputs/results/tables/online_shoppers_crosscheck_toolchain.csv and .md. Nothing is typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.analysis import aggregate_explanations, aggregate_labels  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import features_for, log_path_for, read_log  # noqa: E402
from thesis.instances import load_instances  # noqa: E402
from thesis.metrics import score_explanation, score_label, thresholds_of  # noqa: E402
from thesis.parser import LabelParser, NarrativeParser, load_rules  # noqa: E402
from thesis.prompts import load_descriptions  # noqa: E402
from thesis.reference import load_reference  # noqa: E402

DATASET = "online_shoppers"
ARMS = [("16-bit", "GGUF FP16", "FP16", "core"), ("16-bit", "transformers FP16", "HF16", "crosscheck"),
        ("8-bit", "GGUF Q8_0", "INT8", "core"), ("8-bit", "bitsandbytes", "BNB8", "crosscheck"),
        ("4-bit", "GGUF Q4_K_M", "INT4", "core"), ("4-bit", "bitsandbytes", "BNB4", "crosscheck")]
# HF16 was added on 15 October 2026, after the freeze: it separates the toolchain
# (transformers against llama.cpp at 16-bit) from bitsandbytes quantization (HF16 against BNB8 and BNB4).
PAIRS = [("Toolchain at 16-bit", "FP16", "HF16"), ("Toolchain at 8-bit", "INT8", "BNB8"), ("Toolchain at 4-bit", "INT4", "BNB4"),
         ("Quantization within llama.cpp, 8-bit", "FP16", "INT8"), ("Quantization within llama.cpp, 4-bit", "FP16", "INT4"),
         ("Quantization within transformers, 8-bit", "HF16", "BNB8"), ("Quantization within transformers, 4-bit", "HF16", "BNB4")]
METRICS = [("rank_agreement", "Rank agreement"), ("sign_agreement", "Sign agreement"),
           ("hallucinated_rate", "Hallucinated-driver rate"), ("omitted_rate", "Omitted-driver rate")]
TABLES = OUTPUTS_DIR / "results" / "tables"
SCORES = OUTPUTS_DIR / "results" / "scores"


def score_arm(model: str, precision: str, instances: str, ids: set, cfg: dict) -> dict:
    refs = load_reference(DATASET)
    rules = load_rules()
    parser = NarrativeParser(DATASET, features_for(DATASET), rules)
    label_parser = LabelParser(load_descriptions(cfg)[DATASET]["label_options"], rules)
    exp = [r for r in read_log(log_path_for(DATASET, model, precision, instances, "explanation"))[1] if r["row_id"] in ids]
    lab = [r for r in read_log(log_path_for(DATASET, model, precision, instances, "label"))[1] if r["row_id"] in ids]
    if {r["row_id"] for r in exp} != ids or {r["row_id"] for r in lab} != ids:
        raise SystemExit(f"{precision}: the logs do not cover exactly the {len(ids)} cross-check ids")
    scored, n_failed = [], 0
    for r in exp:
        parsed = parser.parse(r["final_text"])
        if not parsed.format_ok:
            n_failed += 1
            continue
        scored.append(score_explanation(parsed.as_dict(), refs[r["row_id"]], cfg))
    labels = [score_label(label_parser.parse(r["final_text"]), refs[r["row_id"]]) for r in lab]
    return {"by_threshold": {t: aggregate_explanations(scored, len(exp), n_failed, cfg, t) for t in thresholds_of(cfg)},
            "label": aggregate_labels(labels, len(lab), cfg)}


def fmt(m: dict) -> str:
    return "n/a" if m["value"] is None else f"{m['value']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def overlap(a: dict, b: dict) -> bool | None:
    if a["value"] is None or b["value"] is None:
        return None
    return a["ci_low"] <= b["ci_high"] and b["ci_low"] <= a["ci_high"]


def main() -> None:
    cfg = load_config()
    model = cfg["cross_check"]["model"]
    ids = {int(x) for x in load_instances(DATASET, "crosscheck")["row_ids"]}
    t = thresholds_of(cfg)[0]
    results = {}
    for bits, toolchain, precision, instances in ARMS:
        results[precision] = {"bits": bits, "toolchain": toolchain, "instances": instances, **score_arm(model, precision, instances, ids, cfg)}
    rows, csv_rows = [], []
    for precision, r in results.items():
        a = r["by_threshold"][t]
        m = a["metrics"]
        row = {"Precision": r["bits"], "Toolchain": r["toolchain"], "n": a["n_total"], "Format failed": a["n_format_failed"]}
        for key, name in METRICS:
            row[name] = fmt(m[key])
        row["Label accuracy"] = fmt(r["label"]["accuracy"])
        rows.append(row)
        c = {"precision_key": precision, **row}
        for key, name in METRICS:
            c[f"{name} value"], c[f"{name} ci_low"], c[f"{name} ci_high"] = m[key]["value"], m[key]["ci_low"], m[key]["ci_high"]
        csv_rows.append(c)
    pair_rows = []
    for label, x, y in PAIRS:
        mx, my = results[x]["by_threshold"][t]["metrics"], results[y]["by_threshold"][t]["metrics"]
        pair_rows.append({"Comparison": label, **{name: ("overlap" if overlap(mx[key], my[key]) else "separate") for key, name in METRICS},
                          "Label accuracy": "overlap" if overlap(results[x]["label"]["accuracy"], results[y]["label"]["accuracy"]) else "separate"})
    refs = load_reference(DATASET)
    preds = [refs[i]["predicted_label_name"] for i in ids]
    top = max(set(preds), key=preds.count)
    majority = {"label": top, "rate": preds.count(top) / len(preds)}
    SCORES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    out = {"dataset": DATASET, "model": model, "n_instances": len(ids), "threshold": t, "majority_prediction": majority,
           "arms": results, "pairs": pair_rows}
    (SCORES / f"{DATASET}__{model}__crosscheck_toolchain.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(TABLES / f"{DATASET}_crosscheck_toolchain.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(TABLES / f"{DATASET}_crosscheck_pairs.csv", index=False)

    def md_table(df: pd.DataFrame) -> list[str]:
        head = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
        return head + ["| " + " | ".join(str(v) for v in rec) + " |" for rec in df.itertuples(index=False)]

    md = [f"Phi-3-Mini on the {len(ids)} cross-check instances: llama.cpp GGUF against transformers (unquantized and bitsandbytes), "
          f"threshold {t}, 95 percent bootstrap intervals", ""] + md_table(pd.DataFrame(rows))
    md += ["", f"Always answering the majority prediction ({top}) gives label accuracy {majority['rate']:.3f} on these instances.", "",
           "Whether the 95 percent intervals of each pair overlap", ""] + md_table(pd.DataFrame(pair_rows))
    text = "\n".join(md) + "\n"
    (TABLES / f"{DATASET}_crosscheck_toolchain.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
