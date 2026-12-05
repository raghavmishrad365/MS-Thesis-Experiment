"""Colab T4 helpers for the study runs.

Since 14 October 2026 every study condition (core and Dry Bean) and the capability anchor run on a Colab T4 through the llama.cpp CUDA
build of the same llama-cpp-python version, so all precisions share one GPU type. Parameters live in
configs/experiment.yaml generation.runtime.colab. Used by scripts/colab_run.py, which notebooks/colab_vscode.ipynb calls.

Model files on Colab: the FP16 GGUF is downloaded and checked against its Hugging Face sha256; the INT8 and INT4
builds are quantized on Colab with thesis.quantize.quantize, the same function and parameters as the local builds.
The first Colab build of each file is recorded in outputs/results/model_builds_colab.json (shipped in the bundle and
kept on Drive) and every later build must reproduce the same sha256, so all chunks of a condition use identical
weights. A file already on the server is used only if it is identical to the recorded Colab build or to the local
build (outputs/results/model_builds.json); anything else is deleted and rebuilt. Whether a Colab build is also
byte-identical to the local build is recorded (the smoke test of 14 October 2026 found all four identical).
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from thesis.data import EXPERIMENTS_DIR, sha256_file, OUTPUTS_DIR, project_path

RESULTS = OUTPUTS_DIR / "results"
COLAB_BUILDS = RESULTS / "model_builds_colab.json"
LOCAL_BUILDS = RESULTS / "model_builds.json"
SMOKE_FILE = Path("outputs") / "validation" / "instances_colab_smoke.json"   # relative to the code folder; see thesis.data.project_path


def colab_cfg(cfg: dict) -> dict:
    return cfg["generation"]["runtime"]["colab"]


def study_queue(cfg: dict) -> list[dict]:
    """The study conditions in run order: per model, per precision (fastest first), both datasets on each build."""
    c = colab_cfg(cfg)
    return [{"dataset": ds, "model": m, "precision": p, "instances": "core"}
            for m in cfg["models"] for p in c["precision_order"] for ds in cfg["datasets"]]


def smoke_conditions(cfg: dict) -> list[dict]:
    """Every GGUF build of both models on the Colab smoke set (Online Shoppers pilot pool, outside the core set)."""
    return [{"dataset": "online_shoppers", "model": m, "precision": p, "instances": SMOKE_FILE.as_posix()}
            for m in cfg["models"] for p in colab_cfg(cfg)["precision_order"]]


def crosscheck_conditions(cfg: dict, instances: str) -> list[dict]:
    """The transformers arms of the cross-check model on an instance set: bitsandbytes 8-bit and 4-bit
    (cross_check.precisions, as BNB8 and BNB4), then HF16, the unquantized transformers reference added on 15 October 2026."""
    cc = cfg["cross_check"]
    arms = ["BNB" + p.replace("bit", "") for p in cc["precisions"]] + ["HF16"]
    return [{"dataset": "online_shoppers", "model": cc["model"], "precision": p, "instances": instances} for p in arms]

def n_gpu_layers_for(cfg: dict, model: str, precision: str) -> int | None:
    """GPU layers for a build on the T4; None means the override is still open (set from the smoke test)."""
    c = colab_cfg(cfg)
    override = (c.get("n_gpu_layers_override") or {}).get(model, {})
    if precision in override:
        return None if override[precision] is None else int(override[precision])
    return int(c["n_gpu_layers"])


def select_smoke_instances(cfg: dict) -> dict:
    """n instances drawn with a fixed seed from the pilot pool; returns the instance-file content."""
    from thesis.instances import load_instances
    from thesis.reference import load_reference

    s = colab_cfg(cfg)["smoke_instances"]
    pool = sorted(int(x) for x in load_instances("online_shoppers", s["source"])["row_ids"])
    ids = sorted(random.Random(int(s["seed"])).sample(pool, int(s["n"])))
    ref = load_reference("online_shoppers")

    def counts(key: str) -> dict:
        out: dict[str, int] = {}
        for i in ids:
            out[ref[i][key]] = out.get(ref[i][key], 0) + 1
        return dict(sorted(out.items()))

    return {"name": "colab_smoke", "dataset": "online_shoppers", "n": len(ids),
            "rule": {"source": f"Online Shoppers {s['source']} pool (outside the core set); random.Random({s['seed']}).sample of {s['n']}",
                     "purpose": "Colab T4 smoke test of the llama.cpp CUDA build and of the bitsandbytes path before the freeze; never scored in the study"},
            "true_label_counts": counts("true_label_name"), "predicted_label_counts": counts("predicted_label_name"),
            "row_ids": ids}


def ensure_fp16(cfg: dict, model: str, models_dir: Path) -> Path:
    m = cfg["models"][model]
    src = m["fp16_source"]
    dest = models_dir / m["dir"] / m["builds"]["FP16"]
    if not dest.exists():
        from huggingface_hub import hf_hub_download

        dest.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(hf_hub_download(repo_id=src["hf_repo"], filename=src["file"]), dest)
    digest = sha256_file(dest)
    if digest != src["hf_lfs_sha256"]:
        raise RuntimeError(f"{dest.name}: sha256 {digest} does not match the Hugging Face record {src['hf_lfs_sha256']}")
    return dest


def ensure_model(cfg: dict, model: str, precision: str, models_dir: Path, record_path: Path = COLAB_BUILDS) -> tuple[Path, dict]:
    """The model file for a build on Colab, verified as described in the module docstring."""
    fp16 = ensure_fp16(cfg, model, models_dir)
    if precision == "FP16":
        return fp16, {"status": "FP16 matches the Hugging Face sha256"}
    from thesis.quantize import append_record, quantize

    build = cfg["precision_map"][precision]
    dst = models_dir / cfg["models"][model]["dir"] / cfg["models"][model]["builds"][precision]
    known = (json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}).get(model, {}).get(build)
    local = json.loads(LOCAL_BUILDS.read_text(encoding="utf-8")).get(model, {}).get(build, {}).get("output_sha256")
    reference = {s for s in ((known or {}).get("output_sha256"), local) if s}
    rec, status = None, None
    if dst.exists():
        sha = sha256_file(dst)
        if sha in reference:   # a file left on this server by an earlier session, identical to a recorded build
            status = "existing file on this server, identical to a recorded build"
        else:                  # partial or unknown file: rebuild it
            dst.unlink()
    if not dst.exists():
        part = dst.with_name(dst.name + ".part")
        rec = quantize(fp16, part, build)
        part.rename(dst)
        rec["output_file"] = dst.name
        sha = rec["output_sha256"]
        if known and sha != known["output_sha256"]:
            raise RuntimeError(f"{dst.name}: sha256 {sha} differs from the first Colab build {known['output_sha256']}")
        status = "rebuilt, matches the first Colab build" if known else "first Colab build, recorded"
    if known is None:
        if rec is None:   # accepted existing file: record it without a quantization run
            rec = {"build": build, "output_file": dst.name, "output_sha256": sha, "output_bytes": dst.stat().st_size,
                   "note": "file already on the Colab server, identical to the local build; not re-quantized"}
        rec["identical_to_local_build"] = sha == local
        append_record(record_path, model, rec)
    return dst, {"status": status, "sha256": sha, "identical_to_local_build": sha == local}
