"""LaTeX table of the outside-wave experiment, from results/revision/clean/outside.csv.

Usage: uv run --with pandas python outside_table.py <out.tex>
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import ROOT  # noqa: E402
from figures import POLICY  # noqa: E402

o = pd.read_csv(f"{ROOT}/results/revision/clean/outside.csv")
order = ("fiji", "samoa")
lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Border closures during one wave outside the country (Figure~\ref{fig:outside}). "
    r"Responsive rules act on the exposed probability $\varepsilon(t)$ as reported 14 days late unless "
    r"stated. For each country, time bought is the mean delay of the prevalence peak, with $\Delta$ from "
    r"the time-varying form of Proposition~\ref{prop:timebought} in brackets, and $\delta$ is the change "
    r"in final size (by day 1,000). In French Polynesia no rule buys more than a day or changes the "
    r"final size by more than 0.001. 50 runs.}",
    r"\label{tab:outside}",
    r"\small\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}lcrrrr@{}}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{Fiji} & \multicolumn{2}{c}{Samoa} \\",
    r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
    r"Rule & Days closed & Time bought & $\delta$ & Time bought & $\delta$ \\",
    r"\midrule",
]
for name, lab in POLICY.items():
    cells = []
    for c in order:
        r = o[(o.country == c) & (o.policy == name)].iloc[0]
        cells += [f"{r.peak_delay:.0f} ({r.theory:.0f})", f"${r.final_change:+.3f}$".replace("-", "-", 1)]
    r = o[(o.country == "fiji") & (o.policy == name)].iloc[0]
    lab = lab.replace("30-130", "30--130")
    lines.append(f"{lab} & {int(r.start)}--{int(r.end)} ({int(r.length)}) & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
print("wrote", sys.argv[1])
