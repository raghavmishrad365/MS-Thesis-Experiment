"""The author's spot check of the parser validation sheet (revised on 14 October 2026)."""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR

VAL = OUTPUTS_DIR / "validation"


def _select():
    path = Path(EXPERIMENTS_DIR) / "scripts" / "mark_spot_check.py"
    spec = importlib.util.spec_from_file_location("mark_spot_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.select


def test_spot_check_is_reproducible_and_balanced():
    cfg = load_config()["parser"]["annotation_spot_check"]
    items = json.loads((VAL / "validation_subset.json").read_text(encoding="utf-8"))["items"]
    select = _select()
    chosen = select(items, int(cfg["n_per_model"]), int(cfg["seed"]))
    assert chosen == select(items, int(cfg["n_per_model"]), int(cfg["seed"]))
    model = {it["item_id"]: it["model"] for it in items}
    for m in {it["model"] for it in items}:
        assert sum(model[i] == m for i in chosen) == cfg["n_per_model"]
    saved = VAL / "spot_check_items.json"
    if saved.exists():
        assert json.loads(saved.read_text(encoding="utf-8"))["item_ids"] == chosen
