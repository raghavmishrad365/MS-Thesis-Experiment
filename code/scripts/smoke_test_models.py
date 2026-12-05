"""Smoke-test every available GGUF build on the local CPU.

Usage (from code/):
  uv run python scripts/smoke_test_models.py                 # all builds present on disk
  uv run python scripts/smoke_test_models.py phi3_mini       # one model
  uv run python scripts/smoke_test_models.py --threads 12

Appends to outputs/results/smoke_tests.json and rewrites outputs/results/smoke_tests.md.
Run it with nothing else heavy running, or the tokens-per-second figures are meaningless.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.smoke import smoke_test  # noqa: E402

RESULTS = OUTPUTS_DIR / "results"
JSON_PATH = RESULTS / "smoke_tests.json"
MD_PATH = RESULTS / "smoke_tests.md"


def write_markdown(records: list[dict]) -> None:
    lines = [
        "# Local CPU smoke tests",
        "",
        "Load-and-generate check for each GGUF build through llama-cpp-python on the local machine "
        "(Intel i5-1240P, 12 cores, 32 GB RAM, CPU only). Fixed 64-token greedy generation on an "
        "unrelated prompt; figures are for compute planning, not study results.",
        "",
        "| Run at | Model | Precision | File | GB | Threads | Load s | Prompt tok | Gen tok | Gen s | Tok/s | Finish |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['run_at']} | {r['model']} | {r['precision']} | {r['file']} | {r['bytes']/1e9:.2f} | {r['n_threads']} | "
            f"{r['load_seconds']} | {r['prompt_tokens']} | {r['completion_tokens']} | {r['generation_seconds']} | "
            f"{r['tokens_per_second']} | {r['finish_reason']} |"
        )
    lines += ["", "## Sample outputs", ""]
    for r in records:
        lines += [f"### {r['model']} {r['precision']} ({r['run_at']})", "", r["output_text"].strip(), ""]
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key", nargs="?", choices=["phi3_mini", "llama3_8b"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    cfg = load_config()
    keys = [args.model_key] if args.model_key else ["phi3_mini", "llama3_8b"]
    records = json.loads(JSON_PATH.read_text(encoding="utf-8")) if JSON_PATH.exists() else []

    for key in keys:
        mcfg = cfg["models"][key]
        for precision in ("FP16", "INT8", "INT4"):
            path = EXPERIMENTS_DIR / "models" / mcfg["dir"] / mcfg["builds"][precision]
            if not path.exists():
                print(f"[{key} {precision}] missing: {path.name}, skipped", flush=True)
                continue
            print(f"[{key} {precision}] loading {path.name} ...", flush=True)
            rec = smoke_test(path, n_threads=args.threads, max_tokens=args.max_tokens)
            rec.update({"model": key, "precision": precision, "run_at": datetime.now().strftime("%Y-%m-%d %H:%M")})
            records.append(rec)
            print(f"   load {rec['load_seconds']} s, {rec['completion_tokens']} tok in {rec['generation_seconds']} s "
                  f"= {rec['tokens_per_second']} tok/s", flush=True)
            JSON_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
            write_markdown(records)


if __name__ == "__main__":
    main()
