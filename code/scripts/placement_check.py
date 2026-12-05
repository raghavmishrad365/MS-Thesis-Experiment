"""Post-freeze analysis: does the GPU and CPU placement of Llama-3-8B change its narratives?

Added after the freeze (5 November 2026). Llama-3-8B FP16 ran with 32 GPU layers and the rest on the CPU, every other build fully on the GPU, so its FP16 to INT8 and
INT4 comparisons also change where part of the computation runs. A precision effect and a placement effect cannot be told apart at
FP16, but at INT8 both placements fit: scripts/colab_run.py placement repeats Llama-3-8B INT8 with the FP16 layer count.

Usage (from code/, after scripts/import_colab_outputs.py):  uv run python scripts/placement_check.py

Three comparisons per dataset, all on the explanation prompt:
  study:    INT8 study log (full GPU) against the placement arm (FP16 layer count), every core instance
  control:  INT8 study log (full GPU) against the control arm (full GPU, a later session), a sample: variation between sessions
Reports the share of narratives with identical text, and the paired change in the four frozen metrics with the settings of
configs/post_freeze.yaml (paired). Writes outputs/results/post_freeze/placement_check.json and .md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from drybean_merged_rescore import METRICS, NAMES, holm, paired  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.generation import features_for, log_path_for, read_log  # noqa: E402
from thesis.metrics import score_explanation  # noqa: E402
from thesis.parser import NarrativeParser, load_rules  # noqa: E402
from thesis.reference import load_reference  # noqa: E402

OUT = OUTPUTS_DIR / "results" / "post_freeze"
DATASETS = {"online_shoppers": "Online Shoppers", "dry_bean": "Dry Bean"}


def load(ds: str, model: str, prec: str, inst: str) -> tuple[dict, dict]:
    head, recs, _ = read_log(log_path_for(ds, model, prec, inst, "explanation"))
    return head, {r["row_id"]: r["final_text"] for r in recs}


def score(texts: dict, parser, refs: dict, cfg: dict) -> dict:
    return {rid: score_explanation(parser.parse(t).as_dict(), refs[rid], cfg) for rid, t in texts.items()}


def main() -> None:
    cfg = load_config()
    pf = yaml.safe_load(open(EXPERIMENTS_DIR / "configs" / "post_freeze.yaml", encoding="utf-8"))
    pc, pa = pf["placement_check"], pf["paired"]
    m, p = pc["model"], pc["precision"]
    t = f"{cfg['reference_attribution']['driver_threshold']:g}"
    rules = load_rules()
    report = {"model": m, "precision": p, "datasets": {}}
    lines = ["Llama-3-8B INT8: study log (full GPU) against repeat runs (explanation prompt)", "",
             "| Dataset | Repeat | Narratives | Identical text | GPU layers, study | GPU layers, repeat | " + " | ".join(NAMES.values()) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(NAMES)]
    rows = []
    for ds, title in DATASETS.items():
        refs = load_reference(ds)
        parser = NarrativeParser(ds, features_for(ds), rules)
        hs, study = load(ds, m, p, "core")
        report["datasets"][ds] = {}
        for arm, inst in (("placement", f"outputs/validation/instances_placement_{ds}.json"), ("control", f"outputs/validation/instances_placement_control_{ds}.json")):
            hr, rep = load(ds, m, p, inst)
            if hr.get("config_sha256") != hs.get("config_sha256"):
                raise SystemExit(f"{ds} {arm}: the frozen configuration differs from the study log")
            ids = sorted(rep)
            same = sum(study[i] == rep[i] for i in ids)
            res = paired(score({i: study[i] for i in ids}, parser, refs, cfg), score(rep, parser, refs, cfg), t, int(pa["resamples"]), int(pa["permutations"]), int(pa["seed"]), *pa["interval"])
            row = {"label": f"{title}, {arm}", "metrics": res}
            rows.append(row)
            report["datasets"][ds][arm] = {"n": len(ids), "identical": same, "identical_share": same / len(ids), "gpu_layers_study": hs["runtime"]["n_gpu_layers"],
                                           "gpu_layers_repeat": hr["runtime"]["n_gpu_layers"], "run": row}
    holm(rows)
    for ds, title in DATASETS.items():
        for arm, d in report["datasets"][ds].items():
            res = d["run"]["metrics"]
            lines.append(f"| {title} | {arm} | {d['n']} | {d['identical']} ({d['identical_share']:.1%}) | {d['gpu_layers_study']} | {d['gpu_layers_repeat']} | " +
                         " | ".join(f"{res[k]['difference']:+.3f} [{res[k]['ci_low']:+.3f}, {res[k]['ci_high']:+.3f}] (p {res[k]['p_holm']:.3f})" for k in METRICS) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "placement_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "placement_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    _ = np


if __name__ == "__main__":
    main()
