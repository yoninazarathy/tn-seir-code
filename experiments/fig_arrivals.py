"""Figure B1: 2019 international arrivals per 100,000 residents by month, with the
modelled arrival scenario shaded. Data: data/raw/mobility/arrive by month.xlsx
(UN Tourism; Fiji Bureau of Statistics), census populations.

Usage: uv run --with pandas --with openpyxl --with matplotlib python fig_arrivals.py [paper_dir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = sys.argv[1] if len(sys.argv) > 1 else "."
d = pd.read_excel(f"{ROOT}/data/raw/mobility/arrive by month.xlsx")
CENSUS = {"FJ": 884887, "PF": 278786, "WS": 205557}
MODEL_N = {"FJ": 490239, "PF": 274284, "WS": 205103}           # modelled residents
ENTRY = {"FJ": 2, "PF": 1, "WS": 2}                             # entry points, 200-400 arrivals each
NAME = {"FJ": "Fiji", "PF": "French Polynesia", "WS": "Samoa"}
COL = {"FJ": "#1baf7a", "PF": "#6250d6", "WS": "#eb6834"}
INK, GREY = "#2b2b2b", "#7a7974"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
months = range(12)
for ax, c in zip(axs, ("FJ", "PF", "WS")):
    g = d[d.Country == c]
    y = g.Daily.values / CENSUS[c] * 1e5
    lo, hi = (ENTRY[c] * a / MODEL_N[c] * 1e5 for a in (200, 400))
    ax.axhspan(lo, hi, color=COL[c], alpha=0.15, lw=0, label="model scenario")
    ax.plot(months, y, color=COL[c], lw=2, marker="o", ms=3, label="2019")
    ax.set_title(NAME[c], fontsize=9, loc="left", color=INK)
    ax.set_xticks([0, 3, 6, 9], ["Jan", "Apr", "Jul", "Oct"])
    ax.set_ylim(0, 420)
    ax.grid(axis="y", color="#e6e5e3", lw=0.5)
    ax.text(11, lo + 6, "model", fontsize=7, color=GREY, ha="right", va="bottom")
axs[0].set_ylabel("international arrivals\nper 100,000 residents a day")
fig.tight_layout()
fig.savefig(f"{PAPER}/fig_arrivals.png", dpi=300)
print("wrote", f"{PAPER}/fig_arrivals.png")
