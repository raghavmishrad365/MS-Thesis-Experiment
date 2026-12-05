"""Colab T4 study runs (since 14 October 2026): queue, smoke set and GPU layer settings."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.colab import SMOKE_FILE, n_gpu_layers_for, select_smoke_instances, smoke_conditions, study_queue
from thesis.data import EXPERIMENTS_DIR, load_config, project_path
from thesis.instances import load_instances


def test_study_queue_holds_the_twelve_conditions_once():
    cfg = load_config()
    q = study_queue(cfg)
    keys = {(c["dataset"], c["model"], c["precision"]) for c in q}
    assert len(q) == len(keys) == 12
    assert {c["instances"] for c in q} == {"core"}
    assert {c["precision"] for c in q} == {"FP16", "INT8", "INT4"}
    assert {c["dataset"] for c in q} == set(cfg["datasets"])


def test_smoke_set_is_reproducible_and_outside_the_core_set():
    cfg = load_config()
    saved = json.loads((project_path(SMOKE_FILE)).read_text(encoding="utf-8"))
    assert select_smoke_instances(cfg)["row_ids"] == saved["row_ids"]
    core = {int(x) for x in load_instances("online_shoppers", "core")["row_ids"]}
    assert not core & set(saved["row_ids"])
    conds = smoke_conditions(cfg)
    assert len(conds) == 6 and {c["instances"] for c in conds} == {SMOKE_FILE.as_posix()}


def test_gpu_layers():
    cfg = load_config()
    for m in cfg["models"]:
        for p in ("FP16", "INT8", "INT4"):
            v = n_gpu_layers_for(cfg, m, p)
            override = cfg["generation"]["runtime"]["colab"]["n_gpu_layers_override"].get(m, {})
            if p in override:
                assert v == override[p]          # None until the Colab smoke test sets it
            else:
                assert v == -1


def test_ensure_model_uses_only_recorded_builds(tmp_path, monkeypatch):
    import hashlib

    import pytest

    import thesis.colab as tc
    import thesis.quantize as tq

    cfg = load_config()
    good = b"quantized"
    fp16 = tmp_path / "fp16.gguf"
    fp16.write_bytes(b"fp16")
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"phi3_mini": {"Q4_K_M": {"output_sha256": hashlib.sha256(good).hexdigest()}}}))
    monkeypatch.setattr(tc, "ensure_fp16", lambda c, m, d: fp16)
    monkeypatch.setattr(tc, "LOCAL_BUILDS", local)
    calls = []

    def quantize(src, dst, build, nthread=None, content=good):
        calls.append(build)
        dst.write_bytes(content)
        return {"build": build, "output_file": dst.name, "output_sha256": hashlib.sha256(content).hexdigest()}

    monkeypatch.setattr(tq, "quantize", quantize)
    models, rec = tmp_path / "models", tmp_path / "colab.json"
    dst = models / cfg["models"]["phi3_mini"]["dir"] / cfg["models"]["phi3_mini"]["builds"]["INT4"]
    dst.parent.mkdir(parents=True)
    dst.write_bytes(good)                        # left on the server, identical to the local build, no Colab record
    _, info = tc.ensure_model(cfg, "phi3_mini", "INT4", models, rec)
    assert calls == [] and info["identical_to_local_build"] and "Q4_K_M" in json.loads(rec.read_text())["phi3_mini"]
    dst.write_bytes(b"partial")                  # unknown content: deleted and rebuilt
    tc.ensure_model(cfg, "phi3_mini", "INT4", models, rec)
    assert calls == ["Q4_K_M"] and dst.read_bytes() == good
    dst.unlink()                                 # a rebuild that differs from the recorded build is refused
    monkeypatch.setattr(tq, "quantize", lambda s, d, b, nthread=None: quantize(s, d, b, content=b"other"))
    with pytest.raises(RuntimeError):
        tc.ensure_model(cfg, "phi3_mini", "INT4", models, rec)
