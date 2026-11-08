"""Figures for the report's data section, built from outputs/eda/graphs.csv.

    uv run python report/scripts/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["tile:xla", "layout:xla:random", "layout:xla:default", "layout:nlp:random", "layout:nlp:default"]
INK, MUTED, MARK = "#1f2328", "#6e7781", "#2f6fb0"


def runtime_spread():
    df = pd.read_csv(ROOT / "outputs" / "eda" / "graphs.csv")
    df = df[(df.split == "train") & df.rt_max_over_min.notna()]
    data = [df[df.collection == c].rt_max_over_min.values for c in ORDER]

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.3, 1.9))  # AAAI single column
    bp = ax.boxplot(data[::-1], orientation="horizontal", widths=0.55, showfliers=True, patch_artist=True,
                    medianprops=dict(color=INK, linewidth=1.2),
                    boxprops=dict(facecolor=MARK + "33", edgecolor=MARK, linewidth=0.8),
                    whiskerprops=dict(color=MARK, linewidth=0.8), capprops=dict(color=MARK, linewidth=0.8),
                    flierprops=dict(marker="o", markersize=2, markerfacecolor=MUTED, markeredgewidth=0, alpha=0.5))
    ax.set_yticks(range(1, len(ORDER) + 1), ORDER[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("slowest / fastest runtime per graph")
    ax.grid(axis="x", color="#d0d7de", linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, length=2)
    fig.tight_layout()
    out = ROOT / "report" / "figures" / "fig_runtime_spread.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    runtime_spread()
