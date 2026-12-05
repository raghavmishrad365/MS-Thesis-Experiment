"""Generate notebooks/colab_runner.ipynb: every GGUF study run on a Colab T4.

Since 14 October 2026 all
study conditions (core and Dry Bean) and the capability anchor run on a Colab T4 through the llama.cpp CUDA build of
the pinned llama-cpp-python version; parameters in configs/experiment.yaml generation.runtime.colab. Replaces the
FP16-only runner of 19 September. Regenerate with:
  uv run python scripts/make_colab_runner_notebook.py

The notebook clones the private repository with a GitHub token stored in Colab secrets (key GITHUB_TOKEN), installs
the prebuilt llama-cpp-python CUDA wheel, checks that it can offload to the GPU, and calls scripts/colab_run.py in
one of three modes (smoke, queue, anchor). The script fetches and verifies the model files, runs
scripts/run_generation.py with --site colab and pushes the logs after every chunk, so rerunning the notebook after a
disconnect continues where it stopped.
"""
from __future__ import annotations

import json
from pathlib import Path

LLAMA_CPP_PYTHON_VERSION = "0.3.19"   # must match requirements.txt
REPO = "<github-user>/<repository>"   # the private repository the early runs cloned


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


INTRO = """# Colab T4 runner: all GGUF study runs

Runs the study conditions on a Colab T4 with the same package, configs, prompts, parser rules and runner script as every other run. Only the hardware differs from the laptop pilots, and it is the same T4 for every precision.

**Setup once:** add a fine-grained GitHub token with read and write access to the private repository as a Colab secret named `GITHUB_TOKEN` (left sidebar, key icon, Notebook access on). Runtime, Change runtime type, Hardware accelerator = **T4 GPU**.

**Modes** (set `MODE` below, then Runtime, Run all):
1. `smoke`: allowed before the freeze. All six GGUF builds (two models at FP16, INT8, INT4) on 5 pilot instances outside the core set. Finds how many Llama-3-8B FP16 layers fit on the T4. About 1 to 2 hours, mostly downloads and quantization.
2. `queue`: after the freeze tag only. The 12 study conditions (6 Online Shoppers, 6 Dry Bean) in order; logs are pushed every 50 instances.
3. `anchor`: after the freeze tag only. WikiText-2 perplexity of the six builds on the T4.

Keep this tab open while it runs. If the session disconnects, run all cells again: every mode continues from what was pushed.
"""

PARAMS = """MODE = "smoke"      # smoke | queue | anchor
ONLY = []           # optional, e.g. ["online_shoppers:llama3_8b:FP16"]; empty = everything for the mode
BRANCH = "main"
"""

CLONE = f"""import os, subprocess
from google.colab import userdata
token = userdata.get("GITHUB_TOKEN")
if not os.path.isdir("/content/experiment"):
    r = subprocess.run(["git", "clone", "--branch", BRANCH, f"https://{{token}}@github.com/{REPO}.git", "/content/experiment"],
                       capture_output=True, text=True)
    print((r.stdout[-500:] + r.stderr[-500:]).replace(token, "***"))   # never print the token
os.chdir("/content/experiment")
print(subprocess.run(["git", "pull", "--ff-only", "--tags"], capture_output=True, text=True).stdout)
print(subprocess.run(["git", "log", "--oneline", "-3"], capture_output=True, text=True).stdout)
print("tags:", subprocess.run(["git", "tag", "--list"], capture_output=True, text=True).stdout.split())
os.chdir("/content/experiment/code")
"""

INSTALL = f"""import os, subprocess, sys, platform, yaml
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout)
import torch
cuda = torch.version.cuda or "12.4"
cfg = yaml.safe_load(open("configs/experiment.yaml"))
VERSION = "{LLAMA_CPP_PYTHON_VERSION}"
major, minor = (int(x) for x in cuda.split(".")[:2])
tag = f"cu12{{minor}}" if major == 12 and 1 <= minor <= 3 else cfg["generation"]["runtime"]["colab"]["llama_cpp_cuda_index"]
CHECK = f"import llama_cpp as l; assert l.__version__ == '{{VERSION}}', l.__version__; assert l.llama_supports_gpu_offload(); print('llama_cpp', l.__version__, 'GPU offload ok')"
def works():
    r = subprocess.run([sys.executable, "-c", CHECK], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip()[-300:])
    return r.returncode == 0
pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run(pip + ["pyyaml", "pyarrow", "scipy", "lightgbm", "shap"], capture_output=True, text=True)
if not works():
    r = subprocess.run(pip + [f"llama-cpp-python=={{VERSION}}", "--only-binary", "llama-cpp-python",
                              "--extra-index-url", f"https://abetlen.github.io/llama-cpp-python/whl/{{tag}}"], capture_output=True, text=True)
    print(r.stderr[-600:])
if not works():
    print("prebuilt CUDA wheel unusable here; building from source with CUDA (about 20 to 40 minutes)")
    env = dict(os.environ, CMAKE_ARGS="-DGGML_CUDA=on", FORCE_CMAKE="1")
    r = subprocess.run(pip + ["--no-cache-dir", "--force-reinstall", "--no-deps", "--no-binary", "llama-cpp-python",
                              f"llama-cpp-python=={{VERSION}}"], capture_output=True, text=True, env=env)
    print(r.stderr[-800:])
assert works(), "llama-cpp-python with CUDA could not be installed; check the output above"
print("wheel index", tag, "| torch", torch.__version__, "cuda", cuda, "| python", platform.python_version())
"""

RUN = """import subprocess, sys
cmd = [sys.executable, "scripts/colab_run.py", MODE] + (["--only", *ONLY] if ONLY else [])
print(" ".join(cmd))
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="")
proc.wait()
print("exit code", proc.returncode)
"""


def main() -> None:
    cells = [
        md(INTRO),
        code(PARAMS),
        md("## 1. Clone or update the repository"),
        code(CLONE),
        md("## 2. Install the pinned llama-cpp-python CUDA wheel and check GPU offload"),
        code(INSTALL),
        md("## 3. Run the mode (fetches and verifies the models, runs, pushes the logs after every chunk)"),
        code(RUN),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_runner.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
