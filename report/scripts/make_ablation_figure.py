"""Plot the verified output of ablation/ablation_table.py (see analysis/ablation/README.md)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
LABELS = {
    "a1_no_cross": "A1 no cross-attn",
    "a2_no_se": "A2 no SE attn",
    "a4_numeric": "A4 numeric enc.",
    "a5_no_instnorm": "A5 no inst-norm",
    "a6_no_padfix": "A6 no pad fix",
}


def main():
    df = pd.read_csv(REPORT / "analysis/ablation/ablation_summary.csv").set_index("variant")
    df = df.loc[list(LABELS)]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    y = range(len(df))
    delta = df.mean_delta.to_numpy()
    ax.barh(y, delta, color=["#a94442" if x < 0 else "#777777" for x in delta], height=0.58)
    ax.errorbar(delta, list(y), xerr=[delta - df.fam_ci_lo, df.fam_ci_hi - delta],
                fmt="none", ecolor="#222222", capsize=3, linewidth=1)
    ax.set_yticks(list(y), list(LABELS.values()))
    ax.invert_yaxis()
    ax.axvline(0, color="#444444", linewidth=0.7)
    ax.set_xlim(-0.070, 0.025)
    ax.set_xlabel(r"$\Delta\tau$ vs A0 (95% family-bootstrap CI)")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(pad=0.5)
    output = REPORT / "figures/fig_ablation_delta.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
