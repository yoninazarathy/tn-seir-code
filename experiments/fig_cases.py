"""Figure: reported cumulative COVID-19 cases per 100,000 (WHO), Fiji, French Polynesia, Samoa.

Data: WHO COVID-19 dashboard daily data (data.who.int), downloaded 11 Nov 2026,
subset in data/raw/who/. Denominators: national census populations
(Fiji 2017: 884,887; French Polynesia 2022: 278,786; Samoa 2021: 205,557).
Usage: uv run --with matplotlib --with pandas python fig_cases.py <outdir>
"""
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
POP = {"FJ": 884887, "PF": 278786, "WS": 205557}
NAME = {"FJ": "Fiji", "PF": "French Polynesia", "WS": "Samoa"}
COL = {"FJ": "#6250d6", "PF": "#eb6834", "WS": "#1baf7a"}
d = pd.read_csv(f"{ROOT}/data/raw/who/who_covid19_daily_FJ_PF_WS.csv", parse_dates=["Date_reported"])
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5,
                     "savefig.dpi": 300, "legend.frameon": False})
fig, ax = plt.subplots(figsize=(5.0, 2.8))
for c in POP:
    s = d[d.Country_code == c].sort_values("Date_reported")
    s = s[s.Date_reported <= "2024-01-31"]
    y = 1e5 * s.Cumulative_cases / POP[c]
    ax.plot(s.Date_reported, y, color=COL[c], lw=1.6, label=NAME[c])
    print(NAME[c], int(s.Cumulative_cases.iloc[-1]), round(y.iloc[-1]))
ax.set_ylabel("cumulative reported cases\nper 100,000")
ax.legend(loc="upper left")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(f"{OUT}/fig_cases_per_capita.png")
