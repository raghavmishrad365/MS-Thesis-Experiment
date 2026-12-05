"""Degradation relative to FP16 (Online Shoppers core set), drawn without rank agreement and with a legible legend.

Added on 5 November 2026: the earlier chart (build_results_tables.py, *_fig_degradation.png, kept unchanged) plots rank
agreement normalised to FP16, although rank agreement is left out of relative measures because its FP16 values are close
to zero. Reads the score files only. Colours are the first three slots of a validated categorical palette, with neutral
grey for the accuracy comparator.

Usage (from code/):  uv run python scripts/make_degradation_figure.py
Writes charts/online_shoppers_core_fig_degradation_v2.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.analysis import faithfulness_scale  # noqa: E402
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

SCORES = OUTPUTS_DIR / "results" / "scores"
FIGS = EXPERIMENTS_DIR / "charts"
PRECS = ["FP16", "INT8", "INT4"]
MODELS = {"phi3_mini": "Phi-3-Mini", "llama3_8b": "Llama-3-8B"}
SERIES = [("sign_agreement", "Sign agreement", "#2a78d6", "o", "-"),
          ("hallucinated_rate", "1 minus hallucinated-driver rate", "#eb6834", "s", "-"),
          ("omitted_rate", "1 minus omitted-driver rate", "#1baf7a", "^", "-")]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 8.4 / 2.54), sharey=True)
    handles = {}
    for ax, (m, name) in zip(axes, MODELS.items()):
        data = {p: json.loads((SCORES / f"online_shoppers__{m}__{p}__core.json").read_text(encoding="utf-8")) for p in PRECS}
        acc = [data[p]["label"]["accuracy"]["value"] for p in PRECS]
        h, = ax.plot(PRECS, [a / acc[0] for a in acc], color=MUTED, linestyle=(0, (4, 2)), marker="D", markersize=6, linewidth=1.6)
        handles["Label-matching accuracy"] = h
        for k, label, colour, marker, style in SERIES:
            vals = [faithfulness_scale(k, data[p]["explanation"]["by_threshold"]["0.05"]["metrics"][k]["value"]) for p in PRECS]
            h, = ax.plot(PRECS, [v / vals[0] for v in vals], color=colour, marker=marker, markersize=7, linewidth=1.8, linestyle=style)
            handles[label] = h
        ax.axhline(1.0, color=GRID, linewidth=0.8, zorder=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(name, fontsize=12, color=INK, loc="left")
        ax.tick_params(labelsize=11)
    axes[0].set_ylabel("Value relative to FP16 (FP16 = 1)", fontsize=11)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    out = FIGS / "online_shoppers_core_fig_degradation_v2.png"
    fig.savefig(out, facecolor="white")
    print("written", out)


if __name__ == "__main__":
    main()
