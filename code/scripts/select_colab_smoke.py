"""Write outputs/validation/instances_colab_smoke.json: the Colab T4 smoke set.

Usage (from code/):  uv run python scripts/select_colab_smoke.py

All study runs are on a Colab T4 (since 14 October 2026). Five instances drawn with a fixed seed from the Online Shoppers pilot pool, which lies outside the core
set (configs/experiment.yaml generation.runtime.colab.smoke_instances), so smoke logs never mix with study logs.
Used by both Colab notebooks before the freeze. Refuses to overwrite a different existing selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.colab import SMOKE_FILE, select_smoke_instances  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, load_config, project_path  # noqa: E402


def main() -> None:
    sel = select_smoke_instances(load_config())
    out = project_path(SMOKE_FILE)
    if out.exists() and json.loads(out.read_text(encoding="utf-8"))["row_ids"] != sel["row_ids"]:
        raise SystemExit(f"{out.name} exists with a different selection; refusing to overwrite")
    out.write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print(f"written {out.name}: rows {sel['row_ids']}, predicted {sel['predicted_label_counts']}")


if __name__ == "__main__":
    main()
