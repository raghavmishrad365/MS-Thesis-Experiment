"""Exploratory data analysis of both datasets (tables and charts, from the raw files only).

Added on 30 October 2026. Feature types follow the encoding decision of 27 August 2026 (src/thesis/classifier.py);
the charts use a validated palette (blue #2a78d6 and orange #eb6834 for the two classes; diverging blue to red with a
grey midpoint for correlations).

Usage (from code/):  uv run python scripts/eda.py

Reads the raw data files as published (all rows, before splitting) and writes:
  outputs/results/eda/eda.json                       every number below
  outputs/results/eda/online_shoppers_numeric.csv    summary statistics of the numerical features
  outputs/results/eda/dry_bean_numeric.csv
  outputs/results/eda/online_shoppers_categorical.csv levels, counts and purchase rate of the categorical features
  charts/eda_class_balance.png              class counts of both datasets
  charts/eda_online_shoppers_by_class.png   four views of the strongest relationships with a purchase
  charts/eda_correlation.png                Spearman correlation of the numerical features, both datasets
Nothing is typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis.data import EXPERIMENTS_DIR, OUTPUTS_DIR  # noqa: E402

OUT = OUTPUTS_DIR / "results" / "eda"
FIGS = EXPERIMENTS_DIR / "charts"
RAW = {"online_shoppers": lambda: pd.read_csv(EXPERIMENTS_DIR / "data" / "raw" / "online_shoppers_intention.csv"),
       "dry_bean": lambda: pd.read_excel(EXPERIMENTS_DIR / "data" / "raw" / "Dry_Bean_Dataset.xlsx")}
TARGET = {"online_shoppers": "Revenue", "dry_bean": "Class"}
CATEGORICAL = {"online_shoppers": ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"],
               "dry_bean": []}
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a9a", "#c62828"])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].astype(float)
        rows.append({"feature": c, "mean": s.mean(), "sd": s.std(), "min": s.min(), "median": s.median(), "max": s.max(),
                     "skewness": s.skew(), "share_zero": float((s == 0).mean())})
    return pd.DataFrame(rows)


def label_purchase(v) -> str:
    return "Purchase" if bool(v) else "No purchase"


def fig_class_balance(os_df: pd.DataFrame, db_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 6.2 / 2.54), gridspec_kw={"width_ratios": [1, 1.6]})
    for ax, (title, counts) in zip(axes, [("Online Shoppers", os_df["Revenue"].map(label_purchase).value_counts()),
                                          ("Dry Bean", db_df["Class"].value_counts())]):
        counts = counts.sort_values()
        total = counts.sum()
        ax.barh(counts.index, counts.values, color=BLUE, height=0.6)
        for y, v in enumerate(counts.values):
            ax.text(v + total * 0.01, y, f"{v:,} ({v / total:.1%})", va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, counts.max() * 1.45)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Rows", fontsize=9)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "eda_class_balance.png")
    plt.close(fig)


def fig_by_class(df: pd.DataFrame) -> dict:
    lab = df["Revenue"].map(label_purchase)
    fig, axes = plt.subplots(2, 2, figsize=(16 / 2.54, 11.5 / 2.54))
    facts = {}
    for ax, col, xlabel in [(axes[0, 0], "PageValues", "PageValues (log scale, value + 1)"), (axes[0, 1], "ExitRates", "ExitRates")]:
        data = [df.loc[lab == k, col].astype(float) for k in ("No purchase", "Purchase")]
        vals = [np.log10(d + 1) if col == "PageValues" else d for d in data]
        bp = ax.boxplot(vals, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "linewidth": 1.2}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        for patch, colr in zip(bp["boxes"], (BLUE, ORANGE)):
            patch.set_facecolor(colr)
            patch.set_edgecolor(colr)
            patch.set_alpha(0.85)
        ax.set_yticks([1, 2], ["No purchase", "Purchase"], fontsize=8)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        facts[col] = {k: {"median": float(d.median()), "mean": float(d.mean())} for k, d in zip(("No purchase", "Purchase"), data)}
    if True:
        ax = axes[0, 0]
        ticks = [0, 1, 2]
        ax.set_xticks(ticks, [f"{10 ** t - 1:g}" if t else "0" for t in ticks])
    overall = float(df["Revenue"].mean())
    for ax, col, order in [(axes[1, 0], "Month", MONTHS), (axes[1, 1], "VisitorType", None)]:
        g = df.groupby(col)["Revenue"].agg(["mean", "size"])
        g = g.reindex(order) if order else g.sort_values("mean")
        ax.bar(range(len(g)), g["mean"].values, color=BLUE, width=0.6)
        ax.axhline(overall, color=MUTED, linewidth=1, linestyle=(0, (3, 2)))
        ax.set_xticks(range(len(g)), [str(i).replace("_", " ") for i in g.index], fontsize=7.5, rotation=45 if order else 0,
                      ha="right" if order else "center", rotation_mode="anchor")
        ax.set_ylabel("Purchase rate", fontsize=9)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.set_xlabel(col, fontsize=9)
        facts[col] = {str(k): {"purchase_rate": float(r["mean"]), "sessions": int(r["size"])} for k, r in g.iterrows()}
    titles = ["(a) PageValues by outcome", "(b) ExitRates by outcome", "(c) Purchase rate by month", "(d) Purchase rate by visitor type"]
    for ax, t in zip(axes.flat, titles):
        ax.set_title(t, fontsize=8.5, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIGS / "eda_online_shoppers_by_class.png")
    plt.close(fig)
    return facts


def fig_correlation(os_df: pd.DataFrame, os_num: list[str], db_df: pd.DataFrame, db_num: list[str]) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 8.6 / 2.54), gridspec_kw={"wspace": 0.75})
    facts = {}
    for ax, title, df, cols in [(axes[0], "Online Shoppers (numerical features)", os_df, os_num), (axes[1], "Dry Bean", db_df, db_num)]:
        c = df[cols].astype(float).corr(method="spearman")
        im = ax.imshow(c.values, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=6)
        ax.set_yticks(range(len(cols)), cols, fontsize=6)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        iu = np.triu_indices(len(cols), 1)
        pairs = sorted(((abs(c.values[i, j]), cols[i], cols[j], c.values[i, j]) for i, j in zip(*iu)), reverse=True)
        facts[title.split(" (")[0]] = {"n_pairs": len(pairs), "pairs_abs_ge_0_8": sum(p[0] >= 0.8 for p in pairs),
                                       "top_pairs": [{"a": a, "b": b, "rho": float(r)} for _, a, b, r in pairs[:5]]}
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Spearman correlation", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIGS / "eda_correlation.png", bbox_inches="tight")
    plt.close(fig)
    return facts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    report = {}
    frames = {}
    for ds, load in RAW.items():
        df = load()
        frames[ds] = df
        tgt = TARGET[ds]
        cat = CATEGORICAL[ds]
        num = [c for c in df.columns if c not in cat and c != tgt]
        summ = numeric_summary(df, num)
        summ.to_csv(OUT / f"{ds}_numeric.csv", index=False, float_format="%.4g")
        counts = (df[tgt].map(label_purchase) if ds == "online_shoppers" else df[tgt]).value_counts()
        report[ds] = {"rows": int(len(df)), "columns": int(df.shape[1]), "features": len(num) + len(cat), "numerical": num, "categorical": cat,
                      "missing_values": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()),
                      "class_counts": {str(k): int(v) for k, v in counts.items()},
                      "class_shares": {str(k): float(v / counts.sum()) for k, v in counts.items()},
                      "imbalance_ratio_largest_to_smallest": float(counts.max() / counts.min()),
                      "most_skewed": summ.sort_values("skewness", ascending=False).head(3)[["feature", "skewness"]].to_dict("records"),
                      "features_mostly_zero": summ.loc[summ["share_zero"] >= 0.5, ["feature", "share_zero"]].to_dict("records")}
        if cat:
            rows = []
            for c in cat:
                g = df.groupby(c)[tgt].agg(["size", "mean"])
                for lvl, r in g.iterrows():
                    rows.append({"feature": c, "level": str(lvl), "sessions": int(r["size"]), "purchase_rate": float(r["mean"])})
            pd.DataFrame(rows).to_csv(OUT / f"{ds}_categorical.csv", index=False, float_format="%.4f")
            report[ds]["categorical_levels"] = {c: int(df[c].nunique()) for c in cat}
    os_df, db_df = frames["online_shoppers"], frames["dry_bean"]
    fig_class_balance(os_df, db_df)
    report["online_shoppers"]["by_class"] = fig_by_class(os_df)
    os_num = [c for c in os_df.columns if c not in CATEGORICAL["online_shoppers"] and c != "Revenue"]
    db_num = [c for c in db_df.columns if c != "Class"]
    report["correlation"] = fig_correlation(os_df, os_num, db_df, db_num)
    (OUT / "eda.json").write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    for ds in ("online_shoppers", "dry_bean"):
        r = report[ds]
        print(ds, r["rows"], "rows", r["features"], "features; missing", r["missing_values"], "duplicates", r["duplicate_rows"], r["class_counts"])
    print(json.dumps(report["correlation"], indent=1, default=str)[:1500])
    print(json.dumps(report["online_shoppers"]["by_class"], indent=1, default=str)[:1500])


if __name__ == "__main__":
    main()
