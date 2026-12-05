"""Load-and-generate smoke test for GGUF builds on the local CPU.

Purpose: confirm each build loads through
llama-cpp-python, produces text through the model's own chat template, and measure load time
and generation speed so the Phase 3 compute estimates can be replaced with measured numbers.
Nothing here is a study result; the fixed smoke prompt is unrelated to the experiment prompt.
"""
from __future__ import annotations

import gc
import os
import platform
import time
from pathlib import Path

import llama_cpp

from thesis.data import sha256_file

SMOKE_PROMPT = (
    "In one short paragraph, explain why a bank might prefer to run a language model "
    "on its own hardware rather than through a hosted service."
)


def smoke_test(model_path: Path, n_threads: int, n_ctx: int = 4096, max_tokens: int = 64, seed: int = 42) -> dict:
    t0 = time.time()
    llm = llama_cpp.Llama(
        model_path=str(model_path),
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_gpu_layers=0,
        seed=seed,
        verbose=False,
    )
    load_seconds = time.time() - t0
    meta = dict(llm.metadata) if hasattr(llm, "metadata") else {}
    t1 = time.time()
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": SMOKE_PROMPT}],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    gen_seconds = time.time() - t1
    usage = out.get("usage", {})
    completion_tokens = int(usage.get("completion_tokens", 0))
    text = out["choices"][0]["message"]["content"]
    record = {
        "file": model_path.name,
        "bytes": model_path.stat().st_size,
        "sha256": sha256_file(model_path),
        "general.file_type": meta.get("general.file_type"),
        "general.architecture": meta.get("general.architecture"),
        "n_threads": n_threads,
        "n_ctx": n_ctx,
        "load_seconds": round(load_seconds, 1),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": completion_tokens,
        "generation_seconds": round(gen_seconds, 1),
        "tokens_per_second": round(completion_tokens / gen_seconds, 2) if gen_seconds > 0 else None,
        "finish_reason": out["choices"][0].get("finish_reason"),
        "output_text": text,
        "llama_cpp_python": llama_cpp.__version__,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "logical_cpus": os.cpu_count(),
    }
    del llm
    gc.collect()
    return record
