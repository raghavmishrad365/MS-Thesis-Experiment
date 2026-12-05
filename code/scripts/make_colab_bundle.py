"""Build colab_bundle.zip: everything a Colab runtime needs, for the VS Code Colab extension (no GitHub).

Usage (from code/):  uv run python scripts/make_colab_bundle.py
                            uv run python scripts/make_colab_bundle.py --allow-dirty     # testing only

Since 14 October 2026 all study runs are on a Colab T4, driven from VS Code through the Google Colab extension
instead of a GitHub clone. The bundle holds src/, scripts/, configs/, data/processed/, outputs/reference/,
the Colab smoke instance file and the local model build record. Only what a Colab run reads is included: of
data/processed the instance files, manifests and test splits, of data/raw only the WikiText-2 file of the anchor
(capability_anchor.dataset_file). BUNDLE.json inside it records the git commit, every
file's sha256 and whether the bundle is frozen: the tag freeze-phase2 exists and configs/ and
data/processed/ at HEAD equal the tag with no uncommitted change. scripts/colab_run.py reads BUNDLE.json when there is
no git repository, so the study queue, the anchor and the cross-check refuse to run from an unfrozen bundle.
Refuses to build while any bundled path has uncommitted changes, so every bundle matches a commit.

colab_requirements.txt in the bundle pins, to the local versions in requirements.txt, the packages a Colab run
imports (COLAB_PACKAGES); the notebook installs them into a Python 3.11 environment made with uv, because the Colab
image now runs Python 3.13 and the prebuilt llama-cpp-python 0.3.19 CUDA wheels stop at Python 3.12.

It also writes notebooks/colab_study_run.ipynb (frozen bundle) or colab_smoke_run.ipynb (gitignored): the VS Code notebook with this bundle embedded in
base64 cells of about 1 MB, so a session needs no upload at all (select the Colab T4 server, Run All).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, load_config, sha256_file, project_path, project_rel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_colab_vscode_notebook import write_selfcontained  # noqa: E402

OUT = EXPERIMENTS_DIR / "colab_bundle.zip"
DIRS = ["src", "scripts", "configs", "data/processed", "outputs/reference"]
FILES = ["outputs/validation/instances_colab_smoke.json", "outputs/results/model_builds.json",
         "outputs/results/model_builds_colab.json",   # the Colab builds recorded by the smoke test, so a lost Drive copy cannot lose them
         "outputs/validation/instances_placement_online_shoppers.json", "outputs/validation/instances_placement_dry_bean.json",   # post-freeze placement check
         "outputs/validation/instances_placement_control_online_shoppers.json", "outputs/validation/instances_placement_control_dry_bean.json"]
SKIP_SUFFIXES = {".pyc", ".zip"}
SKIP_NAMES = {"train.parquet", "validation.parquet"}   # generation reads only the test split
COLAB_PACKAGES = ["numpy", "pandas", "pyarrow", "pyyaml", "scipy", "scikit-learn", "lightgbm", "xgboost", "shap",
                  "numba", "cloudpickle", "slicer", "tqdm", "packaging", "requests",
                  "typing-extensions", "diskcache", "jinja2", "markupsafe"]   # llama-cpp-python comes from the CUDA index


def colab_requirements() -> str:
    pins = {}
    for line in (EXPERIMENTS_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith((" ", "#", "-")):
            name, ver = line.split("==", 1)
            pins[name.strip().lower()] = ver.strip()
    missing = [p for p in COLAB_PACKAGES if p not in pins]
    if missing:
        raise SystemExit(f"not pinned in requirements.txt: {missing}")
    lines = [f"{p}=={pins[p]}" for p in COLAB_PACKAGES] + ["huggingface-hub"]   # the downloader is unpinned
    return "\n".join(lines) + "\n"


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=EXPERIMENTS_DIR.parent, capture_output=True, text=True)


def bundle_files() -> list[Path]:
    files = [project_path(f) for f in FILES + [load_config()["capability_anchor"]["dataset_file"]]]
    for d in DIRS:
        files += [p for p in sorted(project_path(d).rglob("*"))
                  if p.is_file() and p.suffix not in SKIP_SUFFIXES and p.name not in SKIP_NAMES
                  and "__pycache__" not in p.parts and p.name != ".gitkeep"]
    return files


def freeze_state() -> dict:
    tag = "freeze-phase2" in git("tag", "--list").stdout.split()
    same = tag and git("diff", "--quiet", "freeze-phase2", "HEAD", "--", "Experiments/configs", "Experiments/data/processed").returncode == 0
    clean = not git("status", "--porcelain", "--", "Experiments/configs", "Experiments/data/processed").stdout.strip()
    return {"freeze_tag": tag, "frozen": bool(tag and same and clean),
            "freeze_commit": git("rev-parse", "--short", "freeze-phase2^{commit}").stdout.strip() if tag else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true", help="testing only: build despite uncommitted changes")
    ap.add_argument("--notebook", default=None, help="file name of the embedded notebook (default by freeze state)")
    ap.add_argument("--mode", default=None, help="MODE preset in the embedded notebook (default all or smoke)")
    args = ap.parse_args()
    files = bundle_files()
    rels = [project_rel(p) for p in files]
    paths = DIRS + FILES + [load_config()["capability_anchor"]["dataset_file"]]
    dirty = [ln for ln in git("status", "--porcelain", "--", *[f"Experiments/{r}" for r in paths]).stdout.splitlines() if ln.strip()]
    if dirty and not args.allow_dirty:
        raise SystemExit("uncommitted changes in bundled paths; commit first:\n" + "\n".join(dirty[:10]))
    manifest = {"built_at": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git("rev-parse", "--short", "HEAD").stdout.strip(),
                "uncommitted_changes": dirty, **freeze_state(),
                "files": {r: sha256_file(p) for r, p in zip(rels, files)}}
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for r, p in zip(rels, files):
            z.write(p, r)
        z.writestr("colab_requirements.txt", colab_requirements())
        z.writestr("BUNDLE.json", json.dumps(manifest, indent=1))
    print(f"written {OUT.name}: {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB, commit {manifest['git_commit']}, "
          f"frozen {manifest['frozen']}{' (DIRTY, testing only)' if dirty else ''}")
    nb = write_selfcontained(OUT.read_bytes(), frozen=manifest["frozen"], name=args.notebook, mode=args.mode)
    print(f"written {nb.name}: {nb.stat().st_size / 1e6:.1f} MB, bundle embedded (no upload needed)")


if __name__ == "__main__":
    main()
