#!/usr/bin/env python3
"""
Aortic aging charts — centile-curve plotter
============================================

Render the centile chart for a phenotype from the released reference
table (`aorta_centile_curves.csv`): centile bands vs. age, per sex, with an
optional patient point overlaid and annotated with its centile.

CLI:
    # Both sexes, side by side
    python centile_plot.py --table aorta_centile_curves.csv \
        --phenotype aortic_arch_mean_diameter_cm --out arch_diam.png

    # One sex, with a patient measurement overlaid
    python centile_plot.py --table aorta_centile_curves.csv \
        --phenotype aortic_arch_mean_diameter_cm --sex female \
        --age 55 --value 3.1 --out arch_diam_female.png
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from compute_centile import centile_score

# Centile columns to draw (outer -> inner); median highlighted separately.
BANDS = ["c2.5", "c5", "c10", "c25", "c50", "c75", "c90", "c95", "c97.5"]


def _plot_one(ax, curve: pd.DataFrame, phenotype: str, sex: str):
    c = curve.sort_values("age")
    age = c["age"].to_numpy()
    present = [b for b in BANDS if b in c.columns and c[b].notna().any()]

    # Shade nested centile intervals (lighter toward the extremes).
    pairs = [("c2.5", "c97.5"), ("c5", "c95"), ("c10", "c90"), ("c25", "c75")]
    for i, (lo, hi) in enumerate(pairs):
        if lo in present and hi in present:
            ax.fill_between(age, c[lo], c[hi], color="#4C72B0",
                            alpha=0.10 + 0.06 * i, linewidth=0)
    for b in present:
        is_median = b == "c50"
        ax.plot(age, c[b], color="#1F3B73" if is_median else "#4C72B0",
                lw=2.2 if is_median else 0.9,
                ls="-" if is_median else "--", zorder=3 if is_median else 2)
        ax.annotate(b.replace("c", ""), xy=(age[-1], c[b].iloc[-1]),
                    xytext=(3, 0), textcoords="offset points",
                    fontsize=7, color="#1F3B73" if is_median else "#4C72B0",
                    va="center")

    ax.set_title(f"{sex}", fontsize=11)
    ax.set_xlabel("Age (years)")
    ax.grid(True, alpha=0.25)


def plot_phenotype(table: pd.DataFrame, phenotype: str, sex: str | None = None,
                   age: float | None = None, value: float | None = None,
                   out: str | None = None):
    sub = table[table["phenotype"] == phenotype]
    if sub.empty:
        raise ValueError(f"phenotype {phenotype!r} not in table")

    sexes = [sex.capitalize()] if sex else sorted(sub["sex"].unique())
    fig, axes = plt.subplots(1, len(sexes), figsize=(6.2 * len(sexes), 5.0),
                             sharey=True, squeeze=False)
    for ax, sx in zip(axes[0], sexes):
        curve = sub[sub["sex"] == sx]
        if curve.empty:
            continue
        _plot_one(ax, curve, phenotype, sx)
        if age is not None and value is not None and (not sex or sx.lower() == sex.lower()):
            r = centile_score(table, phenotype, sx, age, value)
            ax.scatter([age], [value], color="#C44E52", s=55, zorder=5,
                       edgecolor="white", linewidth=1.2)
            ax.annotate(f"{value:g}\n({r['centile']:.0f}th)", xy=(age, value),
                        xytext=(6, 6), textcoords="offset points",
                        fontsize=9, color="#C44E52", fontweight="bold")

    axes[0][0].set_ylabel(phenotype)
    fig.suptitle(f"Aortic aging chart — {phenotype}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"saved: {out}")
    else:
        plt.show()
    return fig


def main():
    ap = argparse.ArgumentParser(description="Plot aortic centile curves")
    ap.add_argument("--table", required=True, help="aorta_centile_curves.csv")
    ap.add_argument("--phenotype", required=True)
    ap.add_argument("--sex", default=None, help="female / male (default: both)")
    ap.add_argument("--age", type=float, default=None, help="overlay point: age")
    ap.add_argument("--value", type=float, default=None, help="overlay point: measurement")
    ap.add_argument("--out", default=None, help="output PNG (default: interactive window)")
    args = ap.parse_args()

    table = pd.read_csv(args.table)
    plot_phenotype(table, args.phenotype, args.sex, args.age, args.value, args.out)


if __name__ == "__main__":
    main()
