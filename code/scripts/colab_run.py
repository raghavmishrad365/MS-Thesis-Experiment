"""Run the study on a Colab T4: smoke test, study queue, capability anchor or bitsandbytes cross-check.

Usage (on Colab, from code/):
  python scripts/colab_run.py smoke       # before the freeze: the six GGUF builds and the two bitsandbytes arms on the
                                          # 5-instance Colab smoke set; finds the GPU layer count of any build whose override is null
  python scripts/colab_run.py queue       # after the freeze: the 12 study conditions in order, resumable
  python scripts/colab_run.py anchor      # after the freeze: WikiText-2 perplexity of the six builds on the T4
  python scripts/colab_run.py crosscheck  # after the freeze: Phi-3-Mini BNB8, BNB4 and HF16 on the 200 cross-check instances
  python scripts/colab_run.py all         # after the freeze: queue, then anchor, then crosscheck, in one session
  python scripts/colab_run.py placement   # post-freeze addition (5 November 2026): Llama-3-8B INT8 with the FP16 GPU layer count, and a control
  python scripts/colab_run.py queue --only online_shoppers:llama3_8b:FP16
  ... --sync drive --drive-dir /content/drive/MyDrive/ExperimentRuns    # VS Code Colab extension, no GitHub

Saving progress: --sync github (notebooks/colab_runner.ipynb, a clone of the repository) commits and pushes
outputs after every chunk; --sync drive (notebooks/colab_vscode.ipynb, run from VS Code with the Google
Colab extension and the bundle from scripts/make_colab_bundle.py) restores <drive-dir>/outputs at the start and copies
outputs/logs and outputs/results there after every chunk; scripts/import_colab_outputs.py brings them into the repository.

Since 14 October 2026 every study condition and the anchor run on a Colab T4 through the llama.cpp CUDA build, all parameters from
configs/experiment.yaml generation.runtime.colab. Guard: queue, anchor and crosscheck refuse to run
unless the run is frozen: in a git clone, the tag freeze-phase2 exists and configs/ and data/processed/ at
HEAD equal the tag; in a bundle, BUNDLE.json says frozen and every configs/ and data/processed/ file still has its
recorded sha256. Every generation call is scripts/run_generation.py with --site colab, so prompts, parser, decoding,
retry rule and log layout are the ones used everywhere else; chunks only bound how much a Colab disconnect can lose.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.colab import (SMOKE_FILE, colab_cfg, crosscheck_conditions, ensure_model, n_gpu_layers_for,  # noqa: E402
                          smoke_conditions, study_queue)
from thesis.data import EXPERIMENTS_DIR, load_config, sha256_file, OUTPUTS_DIR  # noqa: E402
from thesis.environment import environment_record  # noqa: E402
from thesis.generation import log_path_for, read_log  # noqa: E402
from thesis.instances import load_instances  # noqa: E402

MODELS_DIR = Path(os.environ.get("COLAB_MODELS_DIR", "/content/models"))   # override for local tests only
REPO = EXPERIMENTS_DIR.parent
OUTPUTS = OUTPUTS_DIR
SMOKE_RESULT = OUTPUTS / "results" / "colab_smoke.json"
ANCHOR_COLAB = OUTPUTS / "results" / "anchor" / "capability_anchor_colab.json"
KINDS = ("explanation", "label")
SYNC = {"mode": "github", "drive": None}


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def push_github(msg: str) -> None:
    """Commit and push everything under outputs; a failed push is reported and retried at the next chunk."""
    if not git("config", "user.name").stdout.strip():
        git("config", "user.name", "Raghav Mishra")
        git("config", "user.email", "powerailabs@outlook.com")
    git("add", "-A", "outputs")
    if git("diff", "--cached", "--quiet").returncode == 0:
        return
    git("commit", "-q", "-m", msg)
    r = git("pull", "-q", "--rebase", "--autostash", "origin", "main")
    r2 = git("push", "-q", "origin", "HEAD:main")
    ok = r.returncode == 0 and r2.returncode == 0
    print(f"  push: {'ok' if ok else 'FAILED, will retry after the next chunk'} ({msg})", flush=True)
    if not ok:
        print((r.stderr + r2.stderr)[-400:], flush=True)


def save_drive(msg: str) -> None:
    """Copy outputs/logs and outputs/results to the Drive folder (small files; overwritten in place)."""
    for sub in ("logs", "results"):
        if (OUTPUTS / sub).exists():
            shutil.copytree(OUTPUTS / sub, SYNC["drive"] / "outputs" / sub, dirs_exist_ok=True)
    print(f"  saved to Drive: {msg}", flush=True)


def restore_drive() -> None:
    src = SYNC["drive"] / "outputs"
    if src.exists():
        shutil.copytree(src, OUTPUTS, dirs_exist_ok=True)
        n = sum(1 for p in src.rglob("*") if p.is_file())
        print(f"restored {n} files from {src}", flush=True)
    else:
        print(f"nothing to restore yet in {src}", flush=True)


def save(msg: str) -> None:
    save_drive(msg) if SYNC["mode"] == "drive" else push_github(msg)


def frozen() -> tuple[bool, str]:
    if (REPO / ".git").exists():
        if "freeze-phase2" not in git("tag", "--list").stdout.split():
            return False, "git tag freeze-phase2 does not exist"
        if git("diff", "--quiet", "freeze-phase2", "HEAD", "--", "Experiments/configs", "Experiments/data/processed").returncode != 0:
            return False, "Experiments/configs or data/processed differ from the freeze-phase2 tag"
        return True, git("rev-parse", "--short", "freeze-phase2^{commit}").stdout.strip()
    man_path = EXPERIMENTS_DIR / "BUNDLE.json"
    if not man_path.exists():
        return False, "no git repository and no BUNDLE.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if not man.get("frozen"):
        return False, f"the bundle was built from commit {man.get('git_commit')} without the freeze-phase2 tag"
    for rel, sha in man["files"].items():
        if rel.startswith(("configs/", "data/processed/")) and sha256_file(EXPERIMENTS_DIR / rel) != sha:
            return False, f"{rel} changed since the bundle was built"
    return True, f"{man['freeze_commit']} (bundle of {man['git_commit']}, built {man['built_at']})"


def require_frozen(what: str) -> None:
    ok, info = frozen()
    if not ok:
        raise SystemExit(f"refusing to run {what}: {info}. Only the smoke test runs before the freeze.")
    print(f"freeze check: ok at {info}", flush=True)


def progress(c: dict) -> tuple[int, int]:
    """(instances done, instances needed) over both prompt kinds of a condition."""
    total = len(load_instances(c["dataset"], c["instances"])["row_ids"])
    done = 0
    for kind in KINDS:
        p = log_path_for(c["dataset"], c["model"], c["precision"], c["instances"], kind)
        if p.exists():
            done += len({r["row_id"] for r in read_log(p)[1]})
    return done, 2 * total


def run_generation(c: dict, n_gpu_layers: int, kind: str = "both", max_new: int | None = None) -> int:
    cmd = [sys.executable, "scripts/run_generation.py", "--dataset", c["dataset"], "--model", c["model"],
           "--precision", c["precision"], "--instances", c["instances"], "--kind", kind, "--site", "colab",
           "--n-gpu-layers", str(n_gpu_layers), "--n-threads", str(os.cpu_count() or 2), "--models-dir", str(MODELS_DIR)]
    if max_new:
        cmd += ["--max-new", str(max_new)]
    proc = subprocess.Popen(cmd, cwd=EXPERIMENTS_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in proc.stdout:
        tail = (tail + [line])[-15:]
        if not line.startswith(("llama_", "print_info", "load", "ggml", "...", "init_", "graph_", "sched_")):
            print(line, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        print("".join(tail), flush=True)
    return proc.returncode


def probe_layers(cfg: dict, c: dict) -> int:
    """Largest GPU layer count from the probe list that loads and generates one explanation."""
    for k in colab_cfg(cfg)["n_gpu_layers_probe"]:
        print(f"  probing n_gpu_layers = {k}", flush=True)
        log = log_path_for(c["dataset"], c["model"], c["precision"], c["instances"], "explanation")
        before = len(read_log(log)[1]) if log.exists() else 0
        rc = run_generation(c, int(k), kind="explanation", max_new=1)
        after = len(read_log(log)[1]) if log.exists() else 0
        if rc == 0 and after > before:
            return int(k)
        if log.exists() and after == 0:
            log.unlink()   # header written by a failed attempt; the next attempt starts a clean smoke log
    raise SystemExit("no GPU layer count in the probe list worked; extend generation.runtime.colab.n_gpu_layers_probe")


def condition_stats(c: dict) -> dict:
    out = {}
    for kind in KINDS:
        p = log_path_for(c["dataset"], c["model"], c["precision"], c["instances"], kind)
        if not p.exists():
            continue
        recs = read_log(p)[1]
        att = [r["attempts"][-1] for r in recs]
        secs = sum(a["seconds"] for a in att)
        toks = sum(a["completion_tokens"] for a in att)
        out[kind] = {"n": len(recs), "format_failed": sum(int(r["format_failed"]) for r in recs),
                     "retries": sum(int(r["n_attempts"] > 1) for r in recs),
                     "mean_seconds": round(secs / len(recs), 1) if recs else None,
                     "tokens_per_second": round(toks / secs, 1) if secs else None}
    return out


def run_chunked(c: dict, ngl: int, chunk: int, key: str) -> None:
    done, need = progress(c)
    while done < need:
        rc = run_generation(c, ngl, max_new=chunk)
        done, need = progress(c)
        save(f"Colab study logs: {key} {done}/{need}")
        if rc != 0:
            raise SystemExit(f"{key}: run_generation exited with {rc}; rerun the notebook to resume")


def smoke(cfg: dict, only: set | None) -> None:
    report = json.loads(SMOKE_RESULT.read_text(encoding="utf-8")) if SMOKE_RESULT.exists() else {"conditions": {}}
    report["environment"] = environment_record("colab")
    has_bnb = importlib.util.find_spec("bitsandbytes") is not None
    for c in smoke_conditions(cfg) + crosscheck_conditions(cfg, SMOKE_FILE.as_posix()):
        key = f"{c['model']}:{c['precision']}"
        bnb = c["precision"].startswith(("BNB", "HF"))   # transformers arms: weights from Hugging Face, no GGUF build
        if only and f"{c['dataset']}:{key}" not in only:
            continue
        if bnb and not has_bnb:
            print(f"=== smoke {key}: skipped, bitsandbytes is not installed", flush=True)
            continue
        prev = report["conditions"].get(key)
        n_smoke = len(load_instances(c["dataset"], c["instances"])["row_ids"])
        if prev and prev["exit_code"] == 0 and all(prev["stats"].get(k, {}).get("n") == n_smoke for k in KINDS):
            print(f"=== smoke {key}: already complete", flush=True)
            continue
        print(f"\n=== smoke {key} (disk free {shutil.disk_usage(EXPERIMENTS_DIR).free / 1e9:.0f} GB)", flush=True)
        t0 = time.time()
        if bnb:
            info, ngl, probed = {"status": "Hugging Face weights at the pinned revision (loaded by the runner)"}, 0, False
        else:
            _, info = ensure_model(cfg, c["model"], c["precision"], MODELS_DIR)
            ngl = n_gpu_layers_for(cfg, c["model"], c["precision"])
            probed = ngl is None
            if probed:
                ngl = prev["n_gpu_layers"] if prev and prev.get("n_gpu_layers_probed") else probe_layers(cfg, c)
        print(f"  model ready in {time.time() - t0:.0f} s: {info['status']}", flush=True)
        rc = run_generation(c, ngl)
        report["conditions"][key] = {"n_gpu_layers": None if bnb else ngl, "n_gpu_layers_probed": probed, "exit_code": rc,
                                     "model": info, "stats": condition_stats(c), "at": time.strftime("%Y-%m-%d %H:%M")}
        SMOKE_RESULT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        save(f"Colab smoke: {key}")


def queue(cfg: dict, only: set | None) -> None:
    require_frozen("the study queue")
    chunk = int(colab_cfg(cfg)["chunk_instances"])
    for c in study_queue(cfg):
        key = f"{c['dataset']}:{c['model']}:{c['precision']}"
        if only and key not in only:
            continue
        done, need = progress(c)
        if done >= need:
            print(f"=== {key}: complete ({done}/{need})", flush=True)
            continue
        ngl = n_gpu_layers_for(cfg, c["model"], c["precision"])
        if ngl is None:
            raise SystemExit(f"{key}: GPU layer count not set in the config (from the smoke test)")
        print(f"\n=== {key}: {done}/{need} done", flush=True)
        _, minfo = ensure_model(cfg, c["model"], c["precision"], MODELS_DIR)
        print(f"  model: {minfo['status']}", flush=True)
        run_chunked(c, ngl, chunk, key)


def crosscheck(cfg: dict, only: set | None) -> None:
    require_frozen("the bitsandbytes cross-check")
    if importlib.util.find_spec("bitsandbytes") is None:
        raise SystemExit("bitsandbytes is not installed")
    chunk = int(colab_cfg(cfg)["chunk_instances"])
    for c in crosscheck_conditions(cfg, "crosscheck"):
        key = f"{c['dataset']}:{c['model']}:{c['precision']}"
        if only and key not in only:
            continue
        done, need = progress(c)
        print(f"\n=== {key}: {done}/{need} done", flush=True)
        if done == 0 and c["precision"] == "HF16":   # arm added after the freeze: 5-instance smoke on the smoke set first
            if run_generation(dict(c, instances=SMOKE_FILE.as_posix()), 0) != 0:
                raise SystemExit("HF16 smoke on the Colab smoke set failed; check the output above")
            save(f"Colab smoke: {c['model']}:HF16")
        run_chunked(c, 0, chunk, key)


def placement(cfg: dict, only: set | None) -> None:
    """Post-freeze addition (5 November 2026; configs/post_freeze.yaml placement_check; analysed by scripts/placement_check.py).

    Guard: the frozen experiment.yaml must still have its recorded sha256. The repository's configs folder now also holds
    post_freeze.yaml, so the study queue's frozen check no longer applies; the study conditions are not run by this mode."""
    import yaml
    pc = yaml.safe_load((EXPERIMENTS_DIR / "configs" / "post_freeze.yaml").read_text(encoding="utf-8"))["placement_check"]
    sha = hashlib.sha256((EXPERIMENTS_DIR / "configs" / "experiment.yaml").read_bytes()).hexdigest()
    if sha != pc["frozen_config_sha256"]:
        raise SystemExit("refusing to run the placement check: configs/experiment.yaml differs from the frozen configuration")
    print("frozen configuration check: ok", flush=True)
    m, p = pc["model"], pc["precision"]
    _, minfo = ensure_model(cfg, m, p, MODELS_DIR)
    print(f"  model: {minfo['status']}", flush=True)
    placement_layers = n_gpu_layers_for(cfg, m, "FP16")
    study_layers = n_gpu_layers_for(cfg, m, p)
    if placement_layers == study_layers:
        raise SystemExit(f"nothing to compare: {m} FP16 and {p} use the same GPU layer count ({study_layers})")
    chunk = int(colab_cfg(cfg)["chunk_instances"])
    for ds in pc["datasets"]:
        for arm, ngl in (("placement_control", study_layers), ("placement", placement_layers)):
            inst = (OUTPUTS_DIR / "validation" / f"instances_{arm}_{ds}.json").as_posix()
            c = {"dataset": ds, "model": m, "precision": p, "instances": inst}
            key = f"{arm}:{ds}"
            if only and key not in only:
                continue
            total = len(load_instances(ds, inst)["row_ids"])
            log = log_path_for(ds, m, p, inst, "explanation")
            done = len({r["row_id"] for r in read_log(log)[1]}) if log.exists() else 0
            print(f"\n=== {key}: n_gpu_layers {ngl}, {done}/{total} done", flush=True)
            while done < total:
                rc = run_generation(c, ngl, kind="explanation", max_new=chunk)
                done = len({r["row_id"] for r in read_log(log)[1]}) if log.exists() else 0
                save(f"Colab placement check: {key} {done}/{total}")
                if rc != 0:
                    raise SystemExit(f"{key}: run_generation exited with {rc}; rerun the notebook to resume")


def anchor(cfg: dict, only: set | None) -> None:
    require_frozen("the anchor")
    have = json.loads(ANCHOR_COLAB.read_text(encoding="utf-8")) if ANCHOR_COLAB.exists() else {}
    for m in cfg["models"]:
        for p in colab_cfg(cfg)["precision_order"]:
            if only and f"anchor:{m}:{p}" not in only:
                continue
            r = have.get(m, {}).get(p)
            if r and not r.get("partial"):
                print(f"=== anchor {m} {p}: done ({r['perplexity']:.3f})", flush=True)
                continue
            ngl = n_gpu_layers_for(cfg, m, p)
            if ngl is None:
                raise SystemExit(f"{m} {p}: GPU layer count not set in the config")
            ensure_model(cfg, m, p, MODELS_DIR)
            rc = subprocess.run([sys.executable, "scripts/run_anchor.py", "--model", m, "--precision", p, "--site", "colab",
                                 "--n-gpu-layers", str(ngl), "--n-threads", str(os.cpu_count() or 2),
                                 "--models-dir", str(MODELS_DIR)], cwd=EXPERIMENTS_DIR).returncode
            save(f"Colab anchor: {m} {p}")
            if rc != 0:
                raise SystemExit(f"anchor {m} {p} exited with {rc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "queue", "anchor", "crosscheck", "all", "placement"])
    ap.add_argument("--only", nargs="*", default=None,
                    help="dataset:model:precision for smoke, queue and crosscheck; anchor:model:precision for anchor")
    ap.add_argument("--sync", choices=["github", "drive"], default="github")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/ExperimentRuns")
    args = ap.parse_args()
    SYNC["mode"] = args.sync
    if args.sync == "drive":
        SYNC["drive"] = Path(args.drive_dir)
        SYNC["drive"].mkdir(parents=True, exist_ok=True)
        restore_drive()
    cfg = load_config()
    only = set(args.only) if args.only else None
    if args.mode == "all":
        for step in (queue, anchor, crosscheck):
            step(cfg, only)
    else:
        {"smoke": smoke, "queue": queue, "anchor": anchor, "crosscheck": crosscheck, "placement": placement}[args.mode](cfg, only)
    print("\nfinished", args.mode, flush=True)


if __name__ == "__main__":
    main()
