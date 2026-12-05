"""Capability anchor: WikiText-2 perplexity at each precision level through the same llama.cpp build.

WikiText-2 test-set perplexity (chosen on 19 September 2026) is the anchor reported by GPTQ, AWQ
and SLMQuant, so the precision effect on the two models can be placed next to published numbers:
a small standard capability benchmark executed at each precision level as an external reference.
Parameters in configs/experiment.yaml (capability_anchor): window length, number of windows and
stride, identical text at every precision.

Method: the test split is concatenated with blank lines, tokenised once per model, and the first
n_windows non-overlapping windows of window_tokens tokens are scored. For each window the model
evaluates [BOS] + window and the negative log-likelihood of every window token given its prefix
is read from the logits. Perplexity is exp(mean NLL) over all scored tokens. Because the two
models use different tokenisers, perplexities are comparable across precisions of one model,
not across models.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from thesis.data import EXPERIMENTS_DIR, sha256_file, OUTPUTS_DIR
from thesis.environment import environment_record

ANCHOR_DIR = OUTPUTS_DIR / "results" / "anchor"


def ensure_dataset(cfg: dict) -> Path:
    acfg = cfg["capability_anchor"]
    path = EXPERIMENTS_DIR / acfg["dataset_file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(acfg["dataset_url"]) as resp, open(path, "wb") as out:
            out.write(resp.read())
    return path


def load_text(path: Path) -> str:
    df = pd.read_parquet(path)
    return "\n\n".join(df["text"].astype(str).tolist())


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def perplexity(model_path: Path, cfg: dict, n_threads: int, n_gpu_layers: int, site: str = "local",
               n_windows: int | None = None, kv_overrides: dict | None = None) -> dict:
    import llama_cpp

    acfg = cfg["capability_anchor"]
    window = int(acfg["window_tokens"])
    stride = int(acfg["stride"])
    n_windows = int(n_windows or acfg["n_windows"])
    data_path = ensure_dataset(cfg)
    text = load_text(data_path)
    t0 = time.time()
    llm = llama_cpp.Llama(model_path=str(model_path), n_ctx=window + 1, n_threads=n_threads, n_threads_batch=n_threads,
                          n_gpu_layers=n_gpu_layers, n_batch=int(cfg["generation"]["runtime"].get("n_batch", 512)),
                          logits_all=True, seed=int(cfg["generation"]["decoding"]["seed"]), verbose=False,
                          kv_overrides=kv_overrides)
    load_seconds = time.time() - t0
    tokens = llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
    bos = llm.token_bos()
    nll_sum = 0.0
    n_scored = 0
    per_window = []
    t1 = time.time()
    for w in range(n_windows):
        chunk = tokens[w * stride: w * stride + window]
        if len(chunk) < window:
            break
        llm.reset()
        llm.eval([bos] + chunk)
        logits = np.asarray(llm.scores[: len(chunk) + 1], dtype=np.float32)
        lp = log_softmax(logits[:-1])                         # position i predicts chunk[i]
        nll = -lp[np.arange(len(chunk)), np.asarray(chunk)]
        nll_sum += float(nll.sum())
        n_scored += len(chunk)
        per_window.append(float(math.exp(nll.mean())))
    seconds = time.time() - t1
    rec = {
        "benchmark": acfg["benchmark"],
        "dataset_file": data_path.name, "dataset_sha256": sha256_file(data_path),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "n_tokens_available": len(tokens), "window_tokens": window, "stride": stride, "n_windows": len(per_window),
        "n_tokens_scored": n_scored, "mean_nll": nll_sum / n_scored if n_scored else None,
        "perplexity": math.exp(nll_sum / n_scored) if n_scored else None,
        "per_window_perplexity": per_window,
        "model_file": model_path.name, "model_sha256": sha256_file(model_path),
        "load_seconds": round(load_seconds, 1), "scoring_seconds": round(seconds, 1),
        "tokens_per_second": round(n_scored / seconds, 1) if seconds else None,
        "n_threads": n_threads, "n_gpu_layers": n_gpu_layers, "kv_overrides": kv_overrides,
        "run_at": time.strftime("%Y-%m-%d %H:%M"), "environment": environment_record(site),
    }
    del llm
    return rec


def append_record(model_key: str, precision: str, rec: dict, out_dir: Path = ANCHOR_DIR, site: str = "local") -> Path:
    """Local runs go to capability_anchor.json, Colab runs to capability_anchor_colab.json (since 14 Oct 2026)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("capability_anchor.json" if site == "local" else f"capability_anchor_{site}.json")
    data = {}
    if path.exists():
        data = json.load(open(path, encoding="utf-8"))
    data.setdefault(model_key, {})[precision] = rec
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return path
