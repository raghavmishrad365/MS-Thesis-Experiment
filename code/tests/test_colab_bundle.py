"""Colab runs from VS Code without GitHub (14 October 2026): bundle contents and the import rules."""
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, project_rel


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS_DIR / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundle_holds_what_a_colab_run_needs():
    rels = {project_rel(p) for p in _script("make_colab_bundle").bundle_files()}
    for needed in ("configs/experiment.yaml", "configs/parser_rules.yaml", "src/thesis/colab.py", "src/thesis/generation.py",
                   "scripts/colab_run.py", "scripts/run_generation.py", "scripts/run_anchor.py",
                   "data/processed/online_shoppers/instances_core.json", "data/processed/dry_bean/instances_core.json",
                   "data/processed/online_shoppers/instances_crosscheck.json", "outputs/reference/online_shoppers_reference.jsonl",
                   "outputs/validation/instances_colab_smoke.json", "outputs/results/model_builds.json",
                   "data/processed/online_shoppers/test.parquet", "data/processed/dry_bean/test.parquet",
                   "data/raw/wikitext-2-raw-v1_test.parquet"):
        assert needed in rels, needed
    assert not any(r.endswith((".pyc", ".zip", ".xlsx", ".csv", "train.parquet", "validation.parquet"))
                   or r.startswith(("outputs/logs", "models/")) for r in rels)


def test_import_accepts_only_colab_logs(tmp_path):
    imp = _script("import_colab_outputs")
    header = {"type": "header", "site": "colab"}
    colab_log = (json.dumps(header) + "\n" + json.dumps({"type": "instance", "row_id": 1}) + "\n").encode()
    local_log = (json.dumps(dict(header, site="local")) + "\n").encode()
    resumed_locally = colab_log + (json.dumps({"type": "resume", "environment": {"site": "local"}}) + "\n").encode()
    assert imp.log_sites(colab_log) == {"colab"}
    assert imp.log_sites(local_log) == {"local"}
    assert imp.log_sites(resumed_locally) == {"colab", "local"}
    z = tmp_path / "ExperimentRuns-download.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("ExperimentRuns/outputs/logs/a.jsonl", colab_log)
        zf.writestr("ExperimentRuns/outputs/results/model_builds.json", b"{}")
    items = imp.collect(z)
    assert set(items) == {"logs/a.jsonl", "results/model_builds.json"}
