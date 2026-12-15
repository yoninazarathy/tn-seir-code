"""Figures for the revised paper, from results/revision/clean/*.csv.

Usage: uv run --with matplotlib --with pandas --with numpy python figures.py <outdir>
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import LABEL, ROOT, time_bought_theory  # noqa: E402

IN = f"{ROOT}/results/revision/clean"
OUT = sys.argv[1] if len(sys.argv) > 1 else IN
COUNTRIES = ("fiji", "french_polynesia", "samoa")
ALPHA = {"fiji": 0.077, "french_polynesia": 0.28, "samoa": 0.081}
BETA, GAMMA, T0, T1 = 1 / 16, 1 / 6, 30, 130
STRAT = {"border": "Border closure", "entry_isolation": "Entry-point isolation",
         "busiest_routes": "Busiest-route closure", "nationwide": "Nationwide restriction"}
COL = {"border": "#c23b6b", "entry_isolation": "#eb6834", "busiest_routes": "#1baf7a",
       "nationwide": "#6250d6", "none": "#7a7974"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "lines.linewidth": 1.4, "legend.frameon": False,
                     "savefig.dpi": 300, "font.family": "sans-serif"})


def band(ax, d, color, label, field="I"):
    ax.fill_between(d.day, d[f"{field}_lo"], d[f"{field}_hi"], color=color, alpha=0.18, lw=0)
    ax.plot(d.day, d[f"{field}_med"], color=color, label=label)


def fig_restrictions():
    b = pd.read_csv(f"{IN}/lockdown_bands.csv")
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.8))
    for r, c in enumerate(COUNTRIES):
        ctrl = b[b.tag == f"{c}|none"]
        ymax = 0
        for k, s in enumerate(STRAT):
            ax = axes[r, k]
            ax.axvspan(T0, T1, color=GRID, alpha=0.6, lw=0)
            band(ax, ctrl, COL["none"], "No restriction")
            band(ax, b[b.tag == f"{c}|{s}"], COL[s], STRAT[s])
            ymax = max(ymax, b[b.tag.str.startswith(c)].I_hi.max())
            if r == 0:
                ax.set_title(STRAT[s], fontsize=8, color=INK)
            if k == 0:
                ax.set_ylabel(f"{LABEL[c]}\nprevalence per 100k")
            if r == 2:
                ax.set_xlabel("day")
        for ax in axes[r]:
            ax.set_ylim(0, ymax * 1.05)
            ax.set_xlim(0, 250 if c == "french_polynesia" else 730)
    h = [plt.Line2D([], [], color=COL["none"]), plt.Rectangle((0, 0), 1, 1, color=GRID)]
    fig.legend(h, ["No restriction (median, 90% band)", "Restriction in force (days 30-130)"],
               loc="upper center", ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{OUT}/fig_restrictions.png")


def fig_restrictions_ci():
    """As fig_restrictions, cumulative incidence (share of residents infected so far)."""
    b = pd.read_csv(f"{IN}/lockdown_bands.csv")
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.8), sharey="row")
    for r, c in enumerate(COUNTRIES):
        ctrl = b[b.tag == f"{c}|none"]
        for k, s in enumerate(STRAT):
            ax = axes[r, k]
            ax.axvspan(T0, T1, color=GRID, alpha=0.6, lw=0)
            band(ax, ctrl, COL["none"], "No restriction", field="C")
            band(ax, b[b.tag == f"{c}|{s}"], COL[s], STRAT[s], field="C")
            ax.axvline(365, color=MUTED, lw=0.6, ls=":")
            if r == 0:
                ax.set_title(STRAT[s], fontsize=8, color=INK)
            if k == 0:
                ax.set_ylabel(f"{LABEL[c]}\ncumulative incidence")
            if r == 2:
                ax.set_xlabel("day")
            ax.set_xlim(0, 250 if c == "french_polynesia" else 730)
            ax.set_ylim(0, None)
    h = [plt.Line2D([], [], color=COL["none"]), plt.Rectangle((0, 0), 1, 1, color=GRID)]
    fig.legend(h, ["No restriction (median, 90% band)", "Restriction in force (days 30-130)"],
               loc="upper center", ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{OUT}/fig_restrictions_ci.png")


def fig_comparators():
    b = pd.read_csv(f"{IN}/baseline_bands.csv")
    var = {"tnseir": ("TN-SEIR", "#6250d6"), "well_mixed": ("Well-mixed, same importation", "#eb6834"),
           "no_domestic": ("No domestic travel", "#1baf7a")}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
    for k, c in enumerate(COUNTRIES):
        own = round(ALPHA[c] / BETA, 3)
        for r, R0 in enumerate((own, 1.25)):
            ax = axes[r, k]
            for v, (lab, col) in var.items():
                d = b[b.tag == f"{c}|{R0:g}|{v}"]
                if d.empty:
                    d = b[b.tag == f"{c}|{R0}|{v}"]
                band(ax, d, col, lab)
            ax.set_xlim(0, 730)
            ax.set_title(f"{LABEL[c]}, " + (f"own $\\alpha$ ($R_0$ = {own:.2f})" if r == 0 else "$R_0$ = 1.25"),
                         fontsize=8, color=INK)
            if k == 0:
                ax.set_ylabel("prevalence per 100k")
            if r == 1:
                ax.set_xlabel("day")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{OUT}/fig_comparators.png")


def fig_timebought():
    t = pd.read_csv(f"{IN}/timebought.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    R = np.linspace(1.05, 3.05, 200)
    th = [time_bought_theory(r * BETA, BETA, GAMMA, T0, T1) for r in R]
    off = dict(zip(STRAT, (-0.03, -0.01, 0.01, 0.03)))
    for k, c in enumerate(COUNTRIES):
        ax = axes[k]
        ax.plot(R, th, color=INK, lw=1.0, ls="--", label=os.environ.get("TB_LABEL", "Proposition 2"))  # "predicted delay" for the talk
        for s in STRAT:
            d = t[(t.country == c) & (t.strategy == s)]
            ax.errorbar(d.R0 + off[s], d.peak_delay,
                        yerr=[d.peak_delay - d.peak_delay_lo, d.peak_delay_hi - d.peak_delay],
                        fmt="o", ms=3.5, color=COL[s], elinewidth=0.8, capsize=0, label=STRAT[s])
        ax.set_title(LABEL[c], fontsize=8, color=INK)
        ax.set_xlabel("$R_0 = \\alpha/\\beta$")
        ax.axhline(T1 - T0, color=MUTED, lw=0.6, ls=":")
    axes[0].set_ylabel("time bought: peak delay (days)")
    h, l = axes[0].get_legend_handles_labels()
    talk = "TB_LABEL" in os.environ  # longer label: legend on two rows
    fig.legend(h, l, loc="upper center", ncol=3 if talk else 5, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.85 if talk else 0.9))
    fig.savefig(f"{OUT}/fig_timebought.png")


def fig_window():
    w = pd.read_csv(f"{IN}/window.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    kcol = {1.0: ("Travel only ($\\kappa = 1$)", "#6250d6"), 0.5: ("Transmission halved ($\\kappa = 0.5$)", "#eb6834")}
    for k, c in enumerate(COUNTRIES):
        ax = axes[k]
        d0 = w[(w.country == c) & w.kappa.isna()]
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(float(d0.peak_day.iloc[0]), color=MUTED, lw=0.8, ls=":", label="Unrestricted peak")
        for kap, (lab, col) in kcol.items():
            d = w[(w.country == c) & (w.kappa == kap)]
            ax.fill_between(d.t0, d.final_change_lo, d.final_change_hi, color=col, alpha=0.18, lw=0)
            ax.plot(d.t0, d.final_change, "o-", ms=2.5, color=col, label=lab)
        ax.set_title(LABEL[c], fontsize=8, color=INK)
        ax.set_xlabel("start day $t_0$")
    axes[0].set_ylabel("change in final size")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(f"{OUT}/fig_window.png")


def fig_disparity():
    d = pd.read_csv(f"{IN}/disparity.csv")
    b = pd.read_csv(f"{IN}/baseline_bands.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.9), sharex="col")
    for k, c in enumerate(COUNTRIES):
        own = round(ALPHA[c] / BETA, 3)
        xmax = 250 if c == "french_polynesia" else 730
        x = d[d.country == c]
        ax = axes[0, k]
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.fill_between(x.day, x.d_lo, x.d_hi, color="#6250d6", alpha=0.18, lw=0)
        ax.plot(x.day, x.d_med, color="#6250d6")
        ax.set_title(LABEL[c], fontsize=8, color=INK)
        tn = b[b.tag == f"{c}|{own:g}|tnseir"].set_index("day").I_med
        wm = b[b.tag == f"{c}|{own:g}|well_mixed"].set_index("day").I_med
        ax = axes[1, k]
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.plot(tn.index, tn - wm, color="#eb6834")
        ax.set_xlabel("day")
        ax.set_xlim(0, xmax)
    axes[0, 0].set_ylabel("disparity\n$\\bar\\sigma_J - $ national $\\sigma$")
    axes[1, 0].set_ylabel("TN-SEIR minus well-mixed\nprevalence per 100k")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_disparity.png")


POLICY = {"fixed": "Fixed, days 30-130",
          "threshold0.02_lag0": "Threshold 0.02, no lag",
          "threshold0.02_lag14": "Threshold 0.02",
          "threshold0.02_lag28": "Threshold 0.02, 28-day lag",
          "threshold0.005_lag14": "Threshold 0.005",
          "threshold0.05_lag14": "Threshold 0.05",
          "hysteresis_lag14": "Close 0.02, reopen 0.005",
          "trigger100_lag14": "100 days from 0.02",
          "warning100_lag14": "100 days from doubling"}


def fig_outside():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from revised import eps_wave
    o = pd.read_csv(f"{IN}/outside.csv")
    b = pd.read_csv(f"{IN}/outside_bands.csv")
    T = 1000
    eps = eps_wave(T)
    col = {"fixed": "#6250d6", "threshold0.02_lag14": "#eb6834", "warning100_lag14": "#1baf7a"}
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=(1.25, 1))
    ax = fig.add_subplot(gs[0, :])
    ax.plot(np.arange(T + 1), eps, color=INK, lw=1.2)
    ax.axhline(0.02, color=MUTED, lw=0.6, ls="--")
    ax.text(2, 0.022, "0.02", fontsize=6.5, color=MUTED)
    for k, (name, lab) in enumerate(POLICY.items()):
        r = o[(o.country == "fiji") & (o.policy == name)].iloc[0]
        y = 0.19 - 0.0105 * k
        ax.plot([r.start, r.end], [y, y], color=col.get(name, MUTED), lw=2.6, solid_capstyle="butt")
        ax.text(r.end + 5, y, lab, fontsize=6.5, color=INK, va="center")
    ax.set_xlim(0, 320)
    ax.set_ylim(0, 0.2)
    ax.set_yticks([0, 0.05, 0.1])
    ax.set_ylabel("$\\varepsilon(t)$, and days\nwith the border closed")
    ax.set_xlabel("day")
    show = ("fixed", "threshold0.02_lag14", "warning100_lag14")
    for k, c in enumerate(COUNTRIES):
        ax = fig.add_subplot(gs[1, k])
        band(ax, b[b.tag == f"{c}|none"], COL["none"], "No restriction")
        for name in show:
            band(ax, b[b.tag == f"{c}|{name}"], col[name], POLICY[name])
        ax.set_title(LABEL[c], fontsize=8, color=INK)
        ax.set_xlim(0, 300 if c == "french_polynesia" else 1000)
        ax.set_xlabel("day")
        if k == 0:
            ax.set_ylabel("prevalence per 100k")
    h = [plt.Line2D([], [], color=COL["none"])] + [plt.Line2D([], [], color=col[n]) for n in show]
    fig.legend(h, ["No restriction"] + [POLICY[n] + (" (14-day lag)" if "lag14" in n else "") for n in show],
               loc="lower center", ncol=4, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT}/fig_outside.png")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        for f in sys.argv[2:]:
            globals()["fig_" + f]()
    else:
        fig_restrictions()
        fig_restrictions_ci()
        fig_comparators()
        fig_timebought()
        fig_window()
        fig_disparity()
        fig_outside()
    print("written to", OUT)
