"""Instance files for the placement check of Llama-3-8B INT8 (post-freeze, see scripts/placement_check.py).

Added after the freeze (5 November 2026). Settings in
configs/post_freeze.yaml (placement_check). The placement arm uses every core instance of each dataset; the control arm uses a
random sample of them. The ids are the frozen core ids, so no instance selection changes; only new file names, because a log's
name comes from its instance file and the study logs must stay as they are.

Usage (from code/):  uv run python scripts/select_placement_instances.py
Writes outputs/validation/instances_placement_<dataset>.json and instances_placement_control_<dataset>.json.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402
from thesis.instances import load_instances  # noqa: E402

OUT = OUTPUTS_DIR / "validation"


def main() -> None:
    pc = yaml.safe_load(open(EXPERIMENTS_DIR / "configs" / "post_freeze.yaml", encoding="utf-8"))["placement_check"]
    rng = random.Random(int(pc["seed"]))
    for ds in pc["datasets"]:
        ids = list(load_instances(ds, "core")["row_ids"])
        control = sorted(rng.sample(ids, int(pc["control_instances_per_dataset"])))
        for name, rows, purpose in ((f"placement_{ds}", ids, "all core ids, Llama-3-8B INT8 with the GPU layer count of its FP16 build"),
                                    (f"placement_control_{ds}", control, "random sample of core ids, Llama-3-8B INT8 at its study placement, to measure variation between Colab sessions")):
            doc = {"name": name, "dataset": ds, "n": len(rows), "rule": {"source": "core instance set", "seed": pc["seed"], "purpose": purpose}, "row_ids": rows}
            (OUT / f"instances_{name}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
            print(name, len(rows))


if __name__ == "__main__":
    main()
