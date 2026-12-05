"""Import Colab outputs (downloaded folder or zip) into outputs, for runs made without GitHub.

Usage (from code/):
  uv run python scripts/import_colab_outputs.py "C:/Downloads/ExperimentRuns-20261015T101500Z-001.zip"
  uv run python scripts/import_colab_outputs.py "C:/Downloads/outputs"
  ... --dry-run          # report only

The Colab runs driven from VS Code save their outputs to Google Drive (scripts/colab_run.py
--sync drive; since 14 October 2026, no GitHub on Colab). This script is the only way those files enter the
repository. It accepts only Colab files: generation logs whose header and resume records all say site colab,
_run_summaries_colab.jsonl, results/colab_smoke.json, results/model_builds_colab.json and
results/anchor/capability_anchor_colab.json. A log that already exists in the repository must be a prefix of the
incoming one (runs only append), otherwise that file is refused and reported. The run summary file is a convenience
index, not a study log: it is merged (repository lines first, then incoming lines not yet present), because a Drive
folder that was cleared starts it afresh. Everything else is ignored.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

OUTPUTS = OUTPUTS_DIR
RESULT_FILES = {"results/colab_smoke.json", "results/model_builds_colab.json", "results/anchor/capability_anchor_colab.json"}


def collect(src: Path) -> dict[str, bytes]:
    """Relative path under 'outputs/' -> content, from a folder or a zip (any prefix before the last 'outputs/')."""
    items: dict[str, bytes] = {}

    def rel(name: str) -> str | None:
        parts = name.replace("\\", "/").split("/")
        if "outputs" in parts:
            i = len(parts) - 1 - parts[::-1].index("outputs")
            return "/".join(parts[i + 1:]) or None
        return None

    if src.is_file() and src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                r = rel(n)
                if r and not n.endswith("/"):
                    items[r] = z.read(n)
    else:
        base = src if src.name == "outputs" else src / "outputs" if (src / "outputs").is_dir() else src
        for p in base.rglob("*"):
            if p.is_file():
                items[p.relative_to(base).as_posix()] = p.read_bytes()
    return items


def log_sites(data: bytes) -> set:
    sites = set()
    for line in io.StringIO(data.decode("utf-8")):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "header":
            sites.add(rec.get("site"))
        elif rec.get("type") == "resume":
            sites.add((rec.get("environment") or {}).get("site"))
    return sites


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    items = collect(Path(args.source))
    if not items:
        raise SystemExit("no files under an 'outputs' folder found in the source")
    imported, refused, ignored = [], [], []
    for r, data in sorted(items.items()):
        is_log = r.startswith("logs/") and r.endswith(".jsonl") and r.count("/") == 1
        if r == "logs/_run_summaries_colab.jsonl" or r in RESULT_FILES:
            pass
        elif is_log and not r.startswith("logs/_"):
            sites = log_sites(data)
            if sites != {"colab"}:
                refused.append((r, f"sites in the log: {sorted(map(str, sites))}"))
                continue
        else:
            ignored.append(r)
            continue
        dst = OUTPUTS / r
        if r == "logs/_run_summaries_colab.jsonl" and dst.exists():
            old_lines = [ln.rstrip(b"\r\n") for ln in dst.read_bytes().splitlines() if ln.strip()]
            new_lines = [ln.rstrip(b"\r\n") for ln in data.splitlines() if ln.strip()]
            merged = old_lines + [ln for ln in new_lines if ln not in set(old_lines)]
            data = b"".join(ln + b"\n" for ln in merged)
        if dst.exists():
            old = dst.read_bytes()
            if old == data:
                continue
            if r.endswith(".jsonl") and not data.startswith(old):
                refused.append((r, "the repository copy is not a prefix of the incoming file"))
                continue
        imported.append((r, (dst.read_bytes().count(b"\n") if dst.exists() else 0), data.count(b"\n")))
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
    for r, before, after in imported:
        print(f"{'would import' if args.dry_run else 'imported'} {r} ({before} -> {after} lines)")
    for r, why in refused:
        print(f"REFUSED {r}: {why}")
    print(f"{len(imported)} imported, {len(refused)} refused, {len(ignored)} ignored (not Colab outputs)")
    if refused:
        sys.exit(1)


if __name__ == "__main__":
    main()
