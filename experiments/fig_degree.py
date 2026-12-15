"""Degree and strength distributions of the three travel networks (Appendix B).

Reads results/revision/network/network_nodes.csv (written by network_measures.py).
Top row: number of communities by degree. Bottom row: strength (daily travellers
in and out) of each community against its population, log-log, entry points marked.

Usage: uv run --with pandas --with matplotlib python fig_degree.py <paper_dir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import ROOT  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
d = pd.read_csv(f"{ROOT}/results/revision/network/network_nodes.csv")
INK, MUTED, GRID, NODE, ENTRY = "#0b0b0b", "#52514e", "#e4e3df", "#5b5a57", "#eb6834"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
for k, c in enumerate(("Fiji", "French Polynesia", "Samoa")):
    x = d[d.country == c]
    ax = axes[0, k]
    counts = x.degree.value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=NODE, width=0.7)
    ax.set_title(c, fontsize=8, color=INK)
    ax.set_xlabel("degree (number of links)")
    ax.set_xlim(0, max(counts.index.max(), 4) + 1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", color=GRID, lw=0.5)
    if k == 0:
        ax.set_ylabel("communities")
    ax = axes[1, k]
    e = x.entry_point.astype(str) == "True"
    ax.scatter(x.population[~e], x.strength_per_day[~e], s=14, color=NODE, edgecolor="white", lw=0.4)
    ax.scatter(x.population[e], x.strength_per_day[e], s=22, color=ENTRY, edgecolor="white", lw=0.4,
               label="entry point")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("population")
    ax.grid(color=GRID, lw=0.5)
    if k == 0:
        ax.set_ylabel("strength (travellers a day)")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_degree.png", dpi=300)
print("wrote", f"{OUT}/fig_degree.png")
