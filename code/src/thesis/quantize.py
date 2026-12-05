"""Local post-training quantization of FP16 GGUF files.

Set on 27 August 2026: the INT8
(Q8_0) and INT4 (Q4_K_M) builds are produced locally from each model's FP16 GGUF with
llama_model_quantize from the llama.cpp build vendored in llama-cpp-python 0.3.19
(commit c0159f9c1f874da15e94f371d136f5920b4b5335), default quantization parameters and
no importance matrix. One source file and one tool for all three precisions of a model,
and the same library that runs inference. Community prebuilt quantizations were rejected:
bartowski's use imatrix calibration (not plain post-training quantization), QuantFactory's
derive from a different FP16 conversion than any available FP16 file.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import time
from pathlib import Path

import llama_cpp
import llama_cpp.llama_cpp as C

from thesis.data import sha256_file

VENDORED_LLAMA_CPP_COMMIT = "c0159f9c1f874da15e94f371d136f5920b4b5335"

FTYPES = {
    "Q8_0": int(C.LLAMA_FTYPE_MOSTLY_Q8_0),
    "Q4_K_M": int(C.LLAMA_FTYPE_MOSTLY_Q4_K_M),
}

_backend_ready = False


def _ensure_backend() -> None:
    global _backend_ready
    if not _backend_ready:
        C.llama_backend_init()
        _backend_ready = True


def build_environment() -> dict:
    return {
        "llama_cpp_python": llama_cpp.__version__,
        "vendored_llama_cpp_commit": VENDORED_LLAMA_CPP_COMMIT,
        "llama_cpp_system_info": C.llama_print_system_info().decode(errors="replace").strip(),
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }


def quantize(src: Path, dst: Path, build: str, nthread: int | None = None) -> dict:
    """Quantize src (FP16 GGUF) to dst with the named build. Returns a provenance record."""
    if build not in FTYPES:
        raise ValueError(f"unknown build {build}; known: {sorted(FTYPES)}")
    if not src.exists():
        raise FileNotFoundError(src)
    _ensure_backend()
    params = C.llama_model_quantize_default_params()
    params.ftype = FTYPES[build]
    params.nthread = int(nthread or os.cpu_count() or 1)
    # All other fields keep their defaults: no imatrix, quantize_output_tensor True,
    # allow_requantize False, pure False, dry_run False.
    started = time.time()
    rc = C.llama_model_quantize(str(src).encode("utf-8"), str(dst).encode("utf-8"), ctypes.byref(params))
    elapsed = time.time() - started
    if rc != 0:
        raise RuntimeError(f"llama_model_quantize returned {rc} for {src} -> {dst}")
    return {
        "build": build,
        "ftype": FTYPES[build],
        "source_file": src.name,
        "source_sha256": sha256_file(src),
        "source_bytes": src.stat().st_size,
        "output_file": dst.name,
        "output_sha256": sha256_file(dst),
        "output_bytes": dst.stat().st_size,
        "nthread": params.nthread,
        "imatrix": None,
        "quantize_output_tensor": bool(params.quantize_output_tensor),
        "allow_requantize": bool(params.allow_requantize),
        "pure": bool(params.pure),
        "elapsed_seconds": round(elapsed, 1),
        "environment": build_environment(),
    }


def append_record(record_path: Path, model_key: str, record: dict) -> None:
    data = {}
    if record_path.exists():
        with open(record_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    data.setdefault(model_key, {})[record["build"]] = record
    record_path.parent.mkdir(parents=True, exist_ok=True)
    with open(record_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
