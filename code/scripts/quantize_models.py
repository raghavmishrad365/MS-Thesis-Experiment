"""Produce the Q8_0 and Q4_K_M builds locally from each FP16 GGUF.

Usage (from code/):
  uv run python scripts/quantize_models.py phi3_mini
  uv run python scripts/quantize_models.py llama3_8b
  uv run python scripts/quantize_models.py phi3_mini --builds Q8_0

Reads the FP16 filename from configs/experiment.yaml (models.<key>.builds.FP16), writes the
quantized files next to it and appends provenance to outputs/results/model_builds.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import EXPERIMENTS_DIR, load_config, OUTPUTS_DIR  # noqa: E402
from thesis.quantize import append_record, quantize  # noqa: E402

RECORD = OUTPUTS_DIR / "results" / "model_builds.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key", choices=["phi3_mini", "llama3_8b"])
    ap.add_argument("--builds", nargs="+", default=["Q8_0", "Q4_K_M"])
    ap.add_argument("--nthread", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    mcfg = cfg["models"][args.model_key]
    model_dir = EXPERIMENTS_DIR / "models" / mcfg["dir"]
    src = model_dir / mcfg["builds"]["FP16"]
    stem = mcfg["file_stem"]
    for build in args.builds:
        dst = model_dir / f"{stem}-{build}.gguf"
        print(f"[{args.model_key}] {src.name} -> {dst.name} ({build}) ...", flush=True)
        t0 = time.time()
        rec = quantize(src, dst, build, args.nthread)
        append_record(RECORD, args.model_key, rec)
        print(f"   done in {rec['elapsed_seconds']} s, {rec['output_bytes']/1e9:.2f} GB, sha256={rec['output_sha256']}", flush=True)
        print(f"   wall {time.time()-t0:.1f} s including hashing", flush=True)


if __name__ == "__main__":
    main()
