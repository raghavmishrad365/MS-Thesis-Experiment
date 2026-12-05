"""Post-freeze analysis: compare the token sequences the two toolchains feed Phi-3-Mini for the same prompt.

Added after the freeze (30 October 2026): the gap between transformers and GGUF could come from the chat template,
the inference code or the weights, so the tokenized prompts of the two toolchains are compared. No model is run.

Usage (from code/), in three steps because the two tokenizers live in different environments:
  uv run python scripts/prompt_token_diff.py --side gguf
      llama.cpp side, the project environment: loads the FP16 GGUF vocabulary only (vocab_only), renders the
      chat template stored in the GGUF exactly as llama-cpp-python 0.3.19 does for chat_format
      chat_template.default (Jinja2ChatFormatter, generation prompt on, BOS and EOS from the vocabulary,
      tokenised with add_bos False and special tokens parsed)
  uv run --no-project --python 3.11 --with transformers==5.19.0 --with jinja2 python scripts/prompt_token_diff.py --side hf
      transformers side, a throwaway environment with the version the Colab run logged: the tokenizer of
      configs/experiment.yaml cross_check.hf_repo at the pinned hf_revision, apply_chat_template with
      add_generation_prompt True, as src/thesis/hf_engine.py does
  uv run python scripts/prompt_token_diff.py --side compare
Prompts: the explanation and label prompts of the 200 cross-check instances, taken from the HF16 logs (the
user message text is identical in both toolchains). Writes outputs/results/post_freeze/prompt_token_diff.json
and .md; the per-side token files are kept beside them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "results" / "post_freeze"
LOGS = ROOT / "outputs" / "logs"
KINDS = ("explanation", "label")


def prompts() -> dict[str, dict[int, str]]:
    out = {}
    for kind in KINDS:
        recs = {}
        for line in open(LOGS / f"online_shoppers__phi3_mini__HF16__crosscheck__{kind}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r.get("type") == "instance":
                recs[int(r["row_id"])] = {"prompt": r["prompt"], "prompt_tokens_logged": r["attempts"][0]["prompt_tokens"]}
        out[kind] = recs
    return out


def gguf_side(cfg: dict) -> None:
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter

    m = cfg["models"]["phi3_mini"]
    path = ROOT / m["local_dir"] / m["files"]["FP16"] if "files" in m else None
    if path is None or not path.exists():
        path = next((ROOT / "models" / "phi3-mini").glob("*fp16.gguf"))
    llm = Llama(model_path=str(path), vocab_only=True, verbose=False)
    template = llm.metadata["tokenizer.chat_template"]
    eos = llm._model.token_get_text(llm.token_eos())
    bos = llm._model.token_get_text(llm.token_bos())
    fmt = Jinja2ChatFormatter(template=template, eos_token=eos, bos_token=bos, stop_token_ids=[llm.token_eos()])
    res = {"model_file": path.name, "chat_template": template, "bos": bos, "eos": eos, "kinds": {}}
    for kind, recs in prompts().items():
        res["kinds"][kind] = {}
        for rid, r in recs.items():
            text = fmt(messages=[{"role": "user", "content": r["prompt"]}]).prompt
            ids = llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
            res["kinds"][kind][str(rid)] = {"text": text, "ids": ids}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompt_tokens_gguf.json").write_text(json.dumps(res), encoding="utf-8")
    print("gguf side written")


def hf_side(cfg: dict) -> None:
    from transformers import AutoTokenizer

    cc = cfg["cross_check"]
    tok = AutoTokenizer.from_pretrained(cc["hf_repo"], revision=cc["hf_revision"])
    res = {"repo": cc["hf_repo"], "revision": cc["hf_revision"], "chat_template": tok.chat_template, "kinds": {}}
    for kind, recs in prompts().items():
        res["kinds"][kind] = {}
        for rid, r in recs.items():
            msgs = [{"role": "user", "content": r["prompt"]}]
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
            if isinstance(ids, dict) or hasattr(ids, "keys"):
                ids = ids["input_ids"]
            res["kinds"][kind][str(rid)] = {"text": text, "ids": list(map(int, ids)), "logged": r["prompt_tokens_logged"]}
    import transformers
    res["transformers"] = transformers.__version__
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompt_tokens_hf.json").write_text(json.dumps(res), encoding="utf-8")
    print("hf side written")


def compare() -> None:
    g = json.loads((OUT / "prompt_tokens_gguf.json").read_text(encoding="utf-8"))
    h = json.loads((OUT / "prompt_tokens_hf.json").read_text(encoding="utf-8"))
    report = {"gguf_model_file": g["model_file"], "hf_repo": h["repo"], "hf_revision": h["revision"], "transformers": h.get("transformers"),
              "same_chat_template_text": g["chat_template"] == h["chat_template"], "kinds": {}}
    lines = ["Prompt tokens fed to Phi-3-Mini by llama.cpp (GGUF FP16) and by transformers for the same 200 cross-check prompts", "",
             "| Prompt | Prompts | Identical token sequences | Identical rendered text | Mean tokens (GGUF) | Mean tokens (transformers) | Typical difference |",
             "|---|---|---|---|---|---|---|"]
    for kind in KINDS:
        gk, hk = g["kinds"][kind], h["kinds"][kind]
        same_ids = same_text = 0
        diffs: dict[str, int] = {}
        examples = []
        lg, lh = [], []
        for rid in gk:
            a, b = gk[rid]["ids"], hk[rid]["ids"]
            lg.append(len(a)); lh.append(len(b))
            same_ids += a == b
            same_text += gk[rid]["text"] == hk[rid]["text"]
            if a != b:
                i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
                j = 0
                while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
                    j += 1
                key = f"GGUF {a[i:len(a) - j]} against transformers {b[i:len(b) - j]} at position {i}"
                diffs[key] = diffs.get(key, 0) + 1
                if len(examples) < 3:
                    examples.append({"row_id": rid, "gguf_tail": gk[rid]["text"][-80:], "hf_tail": hk[rid]["text"][-80:],
                                     "gguf_head": gk[rid]["text"][:40], "hf_head": hk[rid]["text"][:40]})
        top = sorted(diffs.items(), key=lambda kv: -kv[1])
        report["kinds"][kind] = {"n": len(gk), "identical_ids": same_ids, "identical_text": same_text,
                                 "mean_tokens_gguf": sum(lg) / len(lg), "mean_tokens_hf": sum(lh) / len(lh),
                                 "difference_patterns": [{"pattern": k, "count": v} for k, v in top], "examples": examples}
        typ = f"{top[0][0]} ({top[0][1]} prompts)" if top else "none"
        lines.append(f"| {kind} | {len(gk)} | {same_ids} | {same_text} | {sum(lg) / len(lg):.1f} | {sum(lh) / len(lh):.1f} | {typ} |")
    lines += ["", f"Chat template text identical in the GGUF metadata and the transformers tokenizer: {report['same_chat_template_text']}."]
    (OUT / "prompt_token_diff.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "prompt_token_diff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["gguf", "hf", "compare"])
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(ROOT / "configs" / "experiment.yaml", encoding="utf-8"))
    {"gguf": gguf_side, "hf": hf_side, "compare": lambda c: compare()}[args.side](cfg)


if __name__ == "__main__":
    sys.exit(main())
