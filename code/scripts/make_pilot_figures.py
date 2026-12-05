"""Charts of the Phase 1 classifier pilot, generated from outputs/results/pilot_online_shoppers.json.

Usage (from code/):  uv run python scripts/make_pilot_figures.py

pilot_validation_auc.png  Validation AUC of the 20 sampled configurations per candidate, best marked.
pilot_mean_abs_shap.png   Mean absolute TreeSHAP value per feature on the test split (winner).

Design: one neutral ink for the distribution, one accent for the selected configuration, single hue for
magnitude bars, recessive grid, labels only where they carry information, Times New Roman. No caption
inside the image.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR, project_rel  # noqa: E402

RESULTS = OUTPUTS_DIR / "results" / "pilot_online_shoppers.json"
FIG_DIR = EXPERIMENTS_DIR / "charts"

INK = "#222222"
MUTED = "#8A8A8A"
GRID = "#DDDDDD"
ACCENT = "#1F4E79"
BAR = "#2E5C8A"
LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "random_forest": "Random Forest"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig_validation_auc(d: dict, path: Path) -> None:
    cands = list(d["candidates"].keys())
    fig, ax = plt.subplots(figsize=(15.5 / 2.54, 8.0 / 2.54), dpi=300)
    rng = np.random.default_rng(0)
    for i, name in enumerate(cands):
        aucs = np.array([t["validation"]["auc"] for t in d["candidates"][name]["trials"]])
        best = d["candidates"][name]["best_validation"]["auc"]
        x = i + rng.uniform(-0.12, 0.12, size=len(aucs))
        ax.scatter(x, aucs, s=18, color=MUTED, alpha=0.85, linewidths=0, zorder=2)
        ax.scatter([i], [best], s=46, color=ACCENT, zorder=3, linewidths=1.2, edgecolors="white")
        ax.annotate(f"{best:.4f}", (i, best), xytext=(9, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9, color=INK)
    ax.set_xticks(range(len(cands)))
    ax.set_xticklabels([LABELS[c] for c in cands])
    ax.set_xlim(-0.5, len(cands) - 0.5 + 0.3)
    ax.set_ylabel("Validation AUC")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.6)
    ax.text(0.0, 1.02, "Grey: 20 sampled configurations per candidate. Blue: best configuration (selected by validation AUC).",
            transform=ax.transAxes, fontsize=8.5, color=INK, va="bottom")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_mean_abs_shap(d: dict, path: Path) -> None:
    imp = d["treeshap_additivity_test"]["mean_abs_shap_per_feature"]
    items = sorted(imp.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = np.array([v for _, v in items])
    fig, ax = plt.subplots(figsize=(15.5 / 2.54, 10.0 / 2.54), dpi=300)
    y = np.arange(len(names))
    ax.barh(y, vals, height=0.62, color=BAR, linewidth=0, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Mean absolute SHAP value (log-odds), test split, n = 1,850")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    top = vals.argsort()[-3:]
    for i in top:
        ax.annotate(f"{vals[i]:.3f}", (vals[i], y[i]), xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_xlim(0, vals.max() * 1.12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = FIG_DIR / "pilot_validation_auc.png"
    p2 = FIG_DIR / "pilot_mean_abs_shap.png"
    fig_validation_auc(d, p1)
    fig_mean_abs_shap(d, p2)
    for p in (p1, p2):
        print("written", project_rel(p), f"{p.stat().st_size/1e3:.0f} kB")


if __name__ == "__main__":
    main()
