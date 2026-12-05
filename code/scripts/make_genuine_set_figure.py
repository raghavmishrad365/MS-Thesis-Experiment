"""Chart of the genuine-driver set sizes, from the reference attribution records (no language-model output).

Usage (from code/):  uv run python scripts/make_genuine_set_figure.py

Thresholds: the 5 percent genuine-driver threshold with 2.5 and 10 percent sensitivity thresholds
(configs/experiment.yaml reference_attribution). The chart only describes the reference attribution
records; it carries no language-model output.

charts/genuine_set_sizes.png: genuine-driver set size per test instance at the 2.5, 5 and 10 percent
thresholds, Online Shoppers (n = 1,850) and Dry Bean (n = 2,042), from outputs/reference/*_reference_summary.json.

Design follows make_pilot_figures.py: Times New Roman, recessive grid, single hue ramp for the
three thresholds, no caption inside the image.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

REF_DIR = OUTPUTS_DIR / "reference"
FIG_DIR = EXPERIMENTS_DIR / "charts"

INK = "#222222"
MUTED = "#8A8A8A"
GRID = "#DDDDDD"
RAMP = {"0.025": "#9DB9D5", "0.05": "#2E5C8A", "0.1": "#12314F"}
LABEL = {"0.025": "2.5 percent", "0.05": "5 percent", "0.1": "10 percent"}
TITLES = {"online_shoppers": "Online Shoppers (17 features)", "dry_bean": "Dry Bean (16 features)"}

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


def fig_genuine_set_sizes(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5 / 2.54, 7.0 / 2.54), dpi=300, sharey=False)
    for ax, ds in zip(axes, ("online_shoppers", "dry_bean")):
        s = json.loads((REF_DIR / f"{ds}_reference_summary.json").read_text(encoding="utf-8"))
        dist = s["genuine_set_size_distribution"]
        n = s["n_instances"]
        sizes = sorted({int(k) for t in dist.values() for k in t["counts"]})
        width = 0.27
        for j, thr in enumerate(("0.025", "0.05", "0.1")):
            counts = dist[thr]["counts"]
            xs = [x + (j - 1) * width for x in sizes]
            ys = [100.0 * counts.get(str(x), 0) / n for x in sizes]
            ax.bar(xs, ys, width=width, color=RAMP[thr], label=f"{LABEL[thr]} (median {dist[thr]['median']:.0f})",
                   zorder=2)
        ax.set_xticks(sizes)
        ax.set_xlabel("Genuine drivers per instance")
        ax.set_title(TITLES[ds], fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel("Share of test instances (percent)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "genuine_set_sizes.png"
    fig_genuine_set_sizes(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
