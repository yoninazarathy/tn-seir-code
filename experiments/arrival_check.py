"""Validation check: days from a single introduction until each community has
its first infection, with no further importation and no restrictions.

Seeds 5 infectious residents where each country's first community cases were
reported (Fiji 2021: Nadi; Samoa 2022: Apia (Vaimauga); French Polynesia 2020:
Tahiti), runs 100 times, and prints the median and 10-90% range of the day of
first infection (first resident exposure) in each community, ordered by median.

Usage: uv run --with numpy python arrival_check.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import load_network, simulate  # noqa: E402

BETA, GAMMA = 1 / 16, 1 / 6
ALPHA = {"fiji": 0.077, "french_polynesia": 0.28, "samoa": 0.081}
SEED = {"fiji": "Nadi", "samoa": "Vaimauga", "french_polynesia": "Tahiti"}
NRUN, TMAX = 100, 400

for c, where in SEED.items():
    net = load_network(c)
    first = []
    for s in range(1, NRUN + 1):
        o = simulate(net, ALPHA[c], BETA, GAMMA, arrivals=(0, 0), Tmax=TMAX, seed=s, per_node=True,
                     seed_infectious={where: 5})
        X = o["X_node"]                                     # T x D x 4
        infected = X[:, :, 1:].sum(2) > 0                   # any E, I or R present
        f = np.where(infected.any(0), infected.argmax(0), np.nan)
        if np.nansum(o["inc"]) > 50:                        # keep runs that took off
            first.append(f)
    F = np.array(first)
    med = np.nanmedian(F, 0)
    print(f"\n{c}: seeded in {where}; {len(F)} of {NRUN} runs took off")
    for i in np.argsort(med):
        lo, hi = np.nanquantile(F[:, i], [0.1, 0.9])
        print(f"  {net['names'][i]:42s} {med[i]:6.0f}  ({lo:.0f}-{hi:.0f})")
