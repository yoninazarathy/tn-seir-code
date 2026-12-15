"""Two extreme networks for the Model analysis section: a line and a complete mesh.

Ten communities of 10,000 people, one entry point (community 0) receiving
200-400 visitors a day, R0 = 1.3, as in the illustrative island. Every interior
community sends the same number of travellers a day in both networks (2% of its
population); in the line they go to its two neighbours, in the mesh to all nine
others. Writes fig_extremes.png to the paper repo and prints the numbers quoted
in the text.

Usage: uv run --with numpy --with matplotlib python toy_extremes.py [paper_dir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import outcomes, simulate, well_mixed  # noqa: E402

PAPER = sys.argv[1] if len(sys.argv) > 1 else "."
BETA, GAMMA, R0 = 1 / 16, 1 / 6, 1.3
ALPHA = R0 * BETA
D, POP, OUT_SHARE, NRUN, TMAX = 10, 10000, 0.02, 50, 1200
n = np.full(D, POP)
entry = np.zeros(D, np.int64)
entry[0] = 1

line = np.zeros((D, D), np.int64)
for i in range(D - 1):
    line[i, i + 1] = line[i + 1, i] = int(OUT_SHARE * POP / 2)
mesh = np.full((D, D), int(round(OUT_SHARE * POP / (D - 1))), np.int64)
np.fill_diagonal(mesh, 0)
NETS = {"line": dict(names=[str(i) for i in range(D)], n=n, W=line, entry=entry, country="line"),
        "mesh": dict(names=[str(i) for i in range(D)], n=n, W=mesh, entry=entry, country="mesh")}
COL = {"line": "#6250d6", "mesh": "#eb6834", "well-mixed": "#7a7974"}
INK, GRID = "#2b2b2b", "#e4e3df"

res = {k: [simulate(g, ALPHA, BETA, GAMMA, seed=s, Tmax=TMAX, per_node=True) for s in range(1, NRUN + 1)]
       for k, g in NETS.items()}
res["well-mixed"] = [simulate(well_mixed(NETS["line"]), ALPHA, BETA, GAMMA, seed=s, Tmax=TMAX)
                     for s in range(1, NRUN + 1)]


def med_national(runs):
    return np.median([1e5 * r["I"] / r["N"] for r in runs], axis=0)


def med_nodes(runs):
    return np.median([1e5 * r["I_node"] / POP for r in runs], axis=0)  # T x D


for k, runs in res.items():
    o = [outcomes(r) for r in runs]
    msg = f"{k}: peak {np.mean([x['peak_I_100k'] for x in o]):.0f} on day {np.mean([x['peak_day'] for x in o]):.0f}, " \
          f"final {np.mean([x['ci_final'] for x in o]):.3f}"
    if k != "well-mixed":
        pk = np.argmax(med_nodes(runs), axis=0)
        msg += f"; community peak days {pk.min()}-{pk.max()}"
    print(msg)

# How the line-mesh difference depends on the volume of travel (panel c, and quoted in the text).
SHARES = (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.24, 0.35)
ratio = {}
for share in SHARES:
    peaks = {}
    for name in ("line", "mesh"):
        if name == "line":
            Wv = np.zeros((D, D), np.int64)
            for i in range(D - 1):
                Wv[i, i + 1] = Wv[i + 1, i] = int(share * POP / 2)
        else:
            Wv = np.full((D, D), int(round(share * POP / (D - 1))), np.int64)
            np.fill_diagonal(Wv, 0)
        g = dict(names=[str(i) for i in range(D)], n=n, W=Wv, entry=entry, country=name)
        o = [outcomes(simulate(g, ALPHA, BETA, GAMMA, seed=s, Tmax=TMAX)) for s in range(1, 21)]
        peaks[name] = np.mean([x["peak_I_100k"] for x in o])
        print(f"travel {share:.1%} {name}: peak {peaks[name]:.0f} "
              f"day {np.mean([x['peak_day'] for x in o]):.0f} final {np.mean([x['ci_final'] for x in o]):.3f}")
    ratio[share] = peaks["line"] / peaks["mesh"]
    print(f"travel {share:.1%}: line/mesh peak ratio {ratio[share]:.2f}")

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(7.2, 2.8))
gs = fig.add_gridspec(2, 3, width_ratios=(1, 2.2, 1.3), height_ratios=(1, 1.4))

# (a) the two networks
axl = fig.add_subplot(gs[0, 0])
x = np.arange(D)
axl.plot(x, np.zeros(D), color=COL["line"], lw=1.2, zorder=1)
axl.scatter(x, np.zeros(D), s=30, c=["#eb6834" if e else "#5b5a57" for e in entry], edgecolor="white", zorder=2)
axl.set_title("(a) line, diameter 9", fontsize=8, loc="left")
axl.set_xlim(-0.6, D - 0.4); axl.set_ylim(-0.6, 0.6); axl.axis("off")
axm = fig.add_subplot(gs[1, 0])
th = np.pi / 2 + 2 * np.pi * np.arange(D) / D
px, py = np.cos(th), np.sin(th)
for i in range(D):
    for j in range(i + 1, D):
        axm.plot(px[[i, j]], py[[i, j]], color=COL["mesh"], lw=0.5, alpha=0.6, zorder=1)
axm.scatter(px, py, s=30, c=["#eb6834" if e else "#5b5a57" for e in entry], edgecolor="white", zorder=2)
axm.set_title("mesh, diameter 1", fontsize=8, loc="left")
axm.set_aspect("equal"); axm.axis("off")

# (b) national prevalence, with every community faintly behind
ax = fig.add_subplot(gs[:, 1])
for k in ("line", "mesh"):
    nodes = med_nodes(res[k])
    for i in range(D):
        ax.plot(nodes[:, i], color=COL[k], lw=0.6, alpha=0.3)
for k, lab in (("well-mixed", "well-mixed"), ("mesh", "mesh"), ("line", "line")):
    ax.plot(med_national(res[k]), color=COL[k], lw=2.0 if k != "well-mixed" else 1.3,
            ls="--" if k == "well-mixed" else "-", label=f"{lab}, national")
ax.plot([], [], color=INK, lw=0.6, alpha=0.4, label="single communities (faint)")
ax.set_xlabel("day")
ax.set_ylabel("infectious per 100,000")
ax.set_title("(b) prevalence, medians of 50 runs", fontsize=8, loc="left")
ax.grid(color=GRID, lw=0.5)
ax.legend(frameon=False, fontsize=7, loc="upper right")

# (c) line-to-mesh peak ratio against the share of each community travelling daily
axc = fig.add_subplot(gs[:, 2])
xs = np.array(SHARES) * 100
axc.plot(xs, [ratio[s] for s in SHARES], color=INK, lw=1.4, marker="o", ms=4)
axc.axvspan(9, 24, color=GRID, lw=0, zorder=0)
axc.text(16.5, 0.08, "three\ncountries", ha="center", fontsize=6.5, color="#7a7974")
axc.set_xscale("log")
axc.set_xticks([0.5, 1, 2, 5, 10, 20, 35])
axc.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "35"])
axc.set_ylim(0, 1.05)
axc.set_xlabel("daily travel, % of community")
axc.set_ylabel("ratio of peaks")
axc.set_title("(c) line peak / mesh peak", fontsize=8, loc="left")
axc.grid(color=GRID, lw=0.5)
fig.tight_layout()
fig.savefig(f"{PAPER}/fig_extremes.png", dpi=300)
print("wrote", f"{PAPER}/fig_extremes.png")

