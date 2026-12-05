"""Transformers plus bitsandbytes engine for the toolchain cross-check (Phase 4, runs on Colab).

One model is additionally loaded with bitsandbytes 8-bit and 4-bit and compared with its GGUF arm to rule
out toolchain artefacts; configs/experiment.yaml cross_check (Phi-3-Mini, 200-instance stratified subset of
the core set). The engine has the same interface as
thesis.generation.Engine, so ConditionRun drives it with the identical prompts, parser, decoding, retry rule
and log layout; only the toolchain changes. Decoding is greedy (do_sample=False), the transformers equivalent
of temperature 0 in llama.cpp; the repetition penalty comes from the shared decoding block. The weights are
loaded from the pinned Hugging Face revision (cross_check.hf_revision), and the chat template is the one
shipped with the tokenizer.

HF16 (added on 15 October 2026, after the freeze): the same weights,
revision, tokenizer and float16 dtype without any quantization, so the cross-check can separate the toolchain
(transformers against llama.cpp) from bitsandbytes quantization. No configuration value changes: it reuses
cross_check.hf_repo, hf_revision and bnb_compute_dtype.

torch, transformers and bitsandbytes are imported lazily: they are installed on Colab only
(requirements-colab.in), never in the local CPU environment.
"""
from __future__ import annotations

import gc
import time


class HFEngine:
    PRECISIONS = {"BNB8": 8, "BNB4": 4, "HF16": 16}

    def __init__(self, cfg: dict, model_key: str, precision: str):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        cc = cfg["cross_check"]
        if model_key != cc["model"]:
            raise ValueError(f"the bitsandbytes cross-check is configured for {cc['model']}, not {model_key}")
        if precision not in self.PRECISIONS:
            raise ValueError(precision)
        dtype_name = cc.get("bnb_compute_dtype", "float16")
        dtype = getattr(torch, dtype_name)
        if precision == "HF16":
            qcfg = None
            qdesc = {"none": f"{dtype_name} weights, no quantization"}
        elif precision == "BNB8":
            qcfg = BitsAndBytesConfig(load_in_8bit=True)
            qdesc = {"load_in_8bit": True}
        else:
            quant_type = cc.get("bnb_4bit_quant_type", "nf4")
            double_quant = bool(cc.get("bnb_double_quant", False))
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=quant_type,
                                      bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=double_quant)
            qdesc = {"load_in_4bit": True, "bnb_4bit_quant_type": quant_type, "bnb_4bit_compute_dtype": dtype_name,
                     "bnb_4bit_use_double_quant": double_quant}
        revision = cc.get("hf_revision") or None
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(cc["hf_repo"], revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(cc["hf_repo"], revision=revision, quantization_config=qcfg,
                                                          device_map="auto", torch_dtype=dtype)
        self.model.eval()
        self.load_seconds = round(time.time() - t0, 1)
        self.torch = torch
        self.decoding = dict(cfg["generation"]["decoding"])
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.kv_overrides = None
        self.chat_format = "hf_tokenizer_chat_template"
        self.chat_template_in_gguf = False
        try:
            import bitsandbytes
            bnb_version = bitsandbytes.__version__
        except Exception:  # pragma: no cover - recorded as unknown
            bnb_version = None
        self.model_meta = {
            "toolchain": "transformers" if precision == "HF16" else "transformers+bitsandbytes", "hf_repo": cc["hf_repo"], "hf_revision": self.revision,
            "quantization": qdesc, "torch": torch.__version__, "transformers": transformers.__version__,
            "bitsandbytes": bnb_version, "device": str(self.model.device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "memory_footprint_gb": round(self.model.get_memory_footprint() / 1e9, 2),
        }

    def generate(self, messages: list[dict], seed: int | None = None, max_tokens: int | None = None) -> dict:
        torch = self.torch
        d = self.decoding
        torch.manual_seed(int(seed if seed is not None else d["seed"]))
        enc = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                                 return_dict=True).to(self.model.device)
        n_in = int(enc["input_ids"].shape[1])
        limit = int(max_tokens if max_tokens is not None else d["max_tokens"])
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=limit, do_sample=False,
                                      repetition_penalty=float(d["repeat_penalty"]),
                                      pad_token_id=self.tokenizer.eos_token_id)
        new = out[0, n_in:]
        n_new = int(new.shape[0])
        return {
            "raw_text": self.tokenizer.decode(new, skip_special_tokens=True),
            "finish_reason": "length" if n_new >= limit else "stop",
            "prompt_tokens": n_in,
            "completion_tokens": n_new,
            "seconds": round(time.time() - t0, 2),
        }

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
