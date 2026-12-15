"""Write the LaTeX sensitivity table (Section 5.4) from results/revision/clean/sensitivity.csv.

Usage: uv run --with pandas python sensitivity_table.py <out.tex>
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(f"{ROOT}/results/revision/clean/sensitivity.csv")
out = sys.argv[1]
C = ("fiji", "samoa", "french_polynesia")
HEAD = {"fiji": "Fiji", "samoa": "Samoa", "french_polynesia": "French Polynesia"}


def label(v):
    v = v.replace("inf_period=", "$1/\\beta$ = ").replace("lat_period=", "$1/\\gamma$ = ")
    v = v.replace("|R0 fixed", " ($R_0$)").replace("|alpha fixed", " ($\\alpha$)")
    v = v.replace("alpha x", "$\\alpha$ $\\times$").replace("domestic travel x", "travel $\\times$")
    v = v.replace("arrivals x", "arrivals $\\times$").replace("eps=", "$\\varepsilon$ = ")
    v = v.replace("stay=", "$\\tau$ = ").replace("base", "Baseline")
    return v


def fmt_delay(x):
    return "--" if pd.isna(x) else f"{x:.0f}".replace("-0", "0")


lines = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{One-at-a-time sensitivity (20 runs per variant). For each country: $R_0$, peak "
         r"prevalence per 100,000, final size, and the time bought (peak delay, days) by a "
         r"100-day border closure from day 30, with $\Delta$ from Proposition~\ref{prop:timebought} in "
         r"brackets. Variants with $R_0 < 1$ have no self-sustaining epidemic, so the time bought is "
         r"not reported. For the infectious period, ($R_0$) and ($\alpha$) mark which of the two is held "
         r"fixed; ``travel'' scales domestic travel volumes.}",
         r"\label{tab:sensitivity}", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\begin{tabular}{@{}l" + "rrrr" * 3 + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{HEAD[c]}}}" for c in C) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 4 * k}-{5 + 4 * k}}}" for k in range(3)),
         "Variant & " + " & ".join(["$R_0$ & peak & final & border"] * 3) + r" \\", r"\midrule"]
for v in d[d.country == "fiji"].variant:
    cells = []
    for c in C:
        r = d[(d.country == c) & (d.variant == v)].iloc[0]
        ok = r.R0 > 1.02
        th = f" ({r.theory_delay:.0f})" if ok and not pd.isna(r.theory_delay) else ""
        cells += [f"{r.R0:.2f}", f"{r.peak_I_100k:,.0f}", f"{r.ci_final:.2f}",
                  (fmt_delay(r.border_delay) + th) if ok else "--"]
    lines.append(label(v) + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(out, "w").write("\n".join(lines) + "\n")
print("wrote", out)
