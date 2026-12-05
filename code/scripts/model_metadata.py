"""Description of the two explainer models, read from the model files and the build records.

Added on 30 October 2026. Reads the GGUF metadata of each FP16
file (vocabulary only, no weights loaded) and the build records in outputs/results/model_builds.json, and writes
outputs/results/model_metadata.json. Licences are those recorded in configs/post_freeze.yaml (models_licences), checked on
the Hugging Face API on 31 October 2026.

Usage (from code/):  uv run python scripts/model_metadata.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "configs" / "experiment.yaml", encoding="utf-8"))
    pf = yaml.safe_load(open(ROOT / "configs" / "post_freeze.yaml", encoding="utf-8"))
    builds = json.load(open(ROOT / "outputs" / "results" / "model_builds.json", encoding="utf-8"))
    out = {}
    for key, m in cfg["models"].items():
        fname = m["builds"]["FP16"]
        path = ROOT / "models" / m["dir"] / fname
        llm = Llama(model_path=str(path), vocab_only=True, verbose=False)
        md = llm.metadata
        arch = md["general.architecture"]
        g = lambda k: md.get(f"{arch}.{k}")
        out[key] = {
            "file_fp16": fname, "architecture": arch, "name": md.get("general.name"),
            "layers": int(g("block_count")), "hidden_size": int(g("embedding_length")),
            "attention_heads": int(g("attention.head_count")), "kv_heads": int(g("attention.head_count_kv") or g("attention.head_count")),
            "feed_forward_size": int(g("feed_forward_length")), "training_context": int(g("context_length")),
            "vocabulary": int(llm.n_vocab()), "tokenizer_model": md.get("tokenizer.ggml.model"),
            "parameters_b": m["parameters_b"], "bytes": {"FP16": builds[key]["Q8_0"]["source_bytes"], "INT8": builds[key]["Q8_0"]["output_bytes"], "INT4": builds[key]["Q4_K_M"]["output_bytes"]},
            "licence": pf["models_licences"][key],
        }
        del llm
        print(key, {k: v for k, v in out[key].items() if k != "bytes"})
    (ROOT / "outputs" / "results" / "model_metadata.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
