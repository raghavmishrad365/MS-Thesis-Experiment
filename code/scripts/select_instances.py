"""Select and commit the instance ids for every condition.

Usage (from code/):  uv run python scripts/select_instances.py

Writes data/processed/online_shoppers/instances_{core,pilot,crosscheck}.json and
data/processed/dry_bean/instances_core.json. Requires the reference sets
(scripts/build_reference.py) because the predicted label of each instance is recorded.
The ids are part of the Phase 2 freeze and do not change afterwards.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import load_config  # noqa: E402
from thesis.instances import select_instances  # noqa: E402


def main() -> None:
    cfg = load_config()
    for dataset in ("online_shoppers", "dry_bean"):
        out = select_instances(dataset, cfg)
        for name, rec in out.items():
            print(f"{dataset} {name:10s} n={rec['n']:3d} true {rec['true_label_counts']} predicted {rec['predicted_label_counts']} ({rec['rule']['allocation']}, {rec['rule']['source']})")


if __name__ == "__main__":
    main()
