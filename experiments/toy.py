"""Illustrative three-community island for the Model analysis section.

A port town (the only entry point), an inland town joined to it by road, and an
outer island joined to it by ferry. Writes fig_toy.png to the paper repo and
prints the numbers quoted in the text.

Usage: uv run --with numpy --with matplotlib python toy.py [paper_dir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import (OW, dominant_growth, network_growth, outcomes, simulate,
                         time_bought_theory, well_mixed)

PAPER = sys.argv[1] if len(sys.argv) > 1 else "."
BETA, GAMMA, R0 = 1 / 16, 1 / 6, 1.3
ALPHA = R0 * BETA
T0, T1, NRUN, TMAX = 30, 130, 50, 730
NAMES = ["Port town", "Inland town", "Outer island"]
n = np.array([60000, 30000, 6000])
W = np.zeros((3, 3), np.int64)
W[0, 1] = W[1, 0] = 1500   # road
W[0, 2] = W[2, 0] = 15     # ferry
net = dict(names=NAMES, n=n, W=W, entry=np.array([1, 0, 0]), country="toy")
N = n.sum()

COL = {"Port town": "#eb6834", "Inland town": "#1baf7a", "Outer island": "#6250d6"}
GREY, INK = "#7a7974", "#2b2b2b"

runs = [simulate(net, ALPHA, BETA, GAMMA, seed=s, Tmax=TMAX, per_node=True) for s in range(1, NRUN + 1)]
wm = [simulate(well_mixed(net), ALPHA, BETA, GAMMA, seed=s, Tmax=TMAX) for s in range(1, NRUN + 1)]
bc = [simulate(net, ALPHA, BETA, GAMMA, seed=s, Tmax=TMAX, close_nodes=[OW], t0=T0, t1=T1)
      for s in range(1, NRUN + 1)]
lam = dominant_growth(ALPHA, BETA, GAMMA)
assert abs(lam - network_growth(net, ALPHA, BETA, GAMMA)) < 1e-9
delta = time_bought_theory(ALPHA, BETA, GAMMA, T0, T1)

med = lambda arr: np.median(np.array(arr), axis=0)
I_node = med([r["I_node"] / n * 1e5 for r in runs])
I_nat = med([r["I"] / N * 1e5 for r in runs])
I_wm = med([r["I"] / N * 1e5 for r in wm])
I_bc = med([r["I"] / N * 1e5 for r in bc])
days = np.arange(TMAX + 1)

o_n, o_w, o_b = ([outcomes(r) for r in x] for x in (runs, wm, bc))
peak_days = [int(np.argmax(I_node[:, k])) for k in range(3)]
print(f"lambda {lam:.4f}  Delta {delta:.1f} d")
print("peak day by community (median curve):", dict(zip(NAMES, peak_days)))
print("peak per 100k by community:", dict(zip(NAMES, I_node.max(0).round(0))))
for lab, o in (("tnseir", o_n), ("well-mixed", o_w), ("border", o_b)):
    print(lab, "peak", round(np.mean([x["peak_I_100k"] for x in o])), "day", round(np.mean([x["peak_day"] for x in o])),
          "final", round(np.mean([x["ci_final"] for x in o]), 3))
print("simulated delay", round(np.mean([b["peak_day"] - a["peak_day"] for a, b in zip(o_n, o_b)]), 1))
print("turnover per day:", dict(zip(NAMES, (W.sum(1) / n).round(3))))

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))

# (a) network, drawn as a small map
from matplotlib.patches import Polygon


def blob(cx, cy, rx, ry, wob, seed):
    th = np.linspace(0, 2 * np.pi, 200)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi, 3)
    r = 1 + wob * (0.5 * np.sin(2 * th + ph[0]) + 0.3 * np.sin(3 * th + ph[1]) + 0.2 * np.sin(5 * th + ph[2]))
    return np.c_[cx + rx * r * np.cos(th), cy + ry * r * np.sin(th)]


LAND, COAST = "#ece8df", "#cfc9bc"
a = ax[0]
a.add_patch(Polygon(blob(0.15, 0.25, 1.2, 0.6, 0.10, 3), closed=True, fc=LAND, ec=COAST, lw=0.8, zorder=0))
a.add_patch(Polygon(blob(1.0, -1.05, 0.28, 0.2, 0.15, 7), closed=True, fc=LAND, ec=COAST, lw=0.8, zorder=0))
pos = {"Port town": (-0.86, -0.11), "Inland town": (0.8, 0.4), "Outer island": (1.0, -1.05)}
(px, py), (ix, iy), (ox, oy) = pos["Port town"], pos["Inland town"], pos["Outer island"]
FS = 7.5
a.plot([px, ix], [py, iy], color=GREY, lw=3.2, solid_capstyle="round", zorder=1)
ang = np.degrees(np.arctan2(iy - py, ix - px))
a.text((px + ix) / 2 + 0.05, (py + iy) / 2 - 0.1, "road, 1,500/day", ha="center", va="top", fontsize=FS,
       color=INK, rotation=ang, rotation_mode="anchor")
a.plot([px, ox], [py, oy], color=GREY, lw=1.0, ls=(0, (3, 2.5)), zorder=1)
a.text((px + ox) / 2 + 0.05, (py + oy) / 2 + 0.05, "ferry, 15/day", ha="left", va="bottom", fontsize=FS, color=INK)
for k, nm in enumerate(NAMES):
    x, y = pos[nm]
    a.scatter([x], [y], s=40 + n[k] / 110, color=COL[nm], zorder=3, edgecolor="white", lw=1.5)
a.text(px + 0.05, py + 0.2, f"Port town, {n[0]:,}", ha="center", va="bottom", fontsize=FS, color=INK)
a.text(ix, iy + 0.17, f"Inland town, {n[1]:,}", ha="center", va="bottom", fontsize=FS, color=INK)
a.text(ox, oy - 0.27, f"Outer island, {n[2]:,}", ha="center", va="top", fontsize=FS, color=INK)
a.annotate("", xy=(px - 0.17, py), xytext=(-2.0, py),
           arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9))
a.text(-2.0, py - 0.08, "international\narrivals,\n200–400/day", ha="left", va="top", fontsize=FS, color=INK)
a.set_xlim(-2.05, 1.5); a.set_ylim(-1.5, 1.05); a.set_aspect("equal"); a.axis("off")
a.set_title("(a) The country", fontsize=9, loc="left", color=INK)

# (b) prevalence by community
b = ax[1]
for k, nm in enumerate(NAMES):
    b.plot(days, I_node[:, k], color=COL[nm], lw=1.8, label=nm)
b.set_xlabel("day"); b.set_ylabel("infectious per 100k present")
b.set_title("(b) Epidemic in each community", fontsize=9, loc="left", color=INK)
b.legend(frameon=False, fontsize=7.5)
b.grid(color="#e6e5e3", lw=0.5)

# (c) national: network vs well-mixed, and border closure vs shifted curve
c = ax[2]
c.axvspan(T0, T1, color="#ecebe8", lw=0)
c.plot(days, I_nat, color=INK, lw=1.8, label="TN-SEIR, no restriction")
c.plot(days, I_wm, color=GREY, lw=1.2, ls=":", label="well-mixed, same importation")
c.plot(days, I_bc, color="#eb6834", lw=1.8, label="border closed, days 30–130")
c.plot(days + delta, I_nat, color="#eb6834", lw=1.0, ls="--", label=f"no restriction shifted by Δ = {delta:.0f} d")
c.set_xlabel("day"); c.set_ylabel("national prevalence per 100k")
c.set_title("(c) National epidemic", fontsize=9, loc="left", color=INK)
c.legend(frameon=False, fontsize=6.8, loc="upper right", handlelength=1.8, borderaxespad=0.2)
c.grid(color="#e6e5e3", lw=0.5)
c.set_xlim(0, TMAX); c.set_ylim(-80, 4300); b.set_ylim(-80, 4300)
fig.tight_layout()
fig.savefig(f"{PAPER}/fig_toy.png", dpi=200)
print("wrote", f"{PAPER}/fig_toy.png")
