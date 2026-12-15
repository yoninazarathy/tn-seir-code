"""Appendix B tables: every community and every link of the three networks.

Reads results/revision/network/network_nodes.csv and link_lengths.csv (written by
network_measures.py) and the networks themselves, and writes two LaTeX longtables,
tab_communities.tex and tab_links.tex, to the paper directory.

Usage: uv run --with numpy --with pandas python appendix_tables.py [paper_dir]
"""
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import COUNTRIES, ROOT, load_network  # noqa: E402

PAPER = sys.argv[1] if len(sys.argv) > 1 else "."
NET = f"{ROOT}/results/revision/network"
LABEL = {"fiji": "Fiji", "french_polynesia": "French Polynesia", "samoa": "Samoa"}
# Display names: the data name Fiji's nodes after a tikina and, in brackets,
# the resorts or town served. Two are better known by their town or province.
RENAME = {"Sawakasa": "Tailevu (Sawakasa)", "Vuda(Lautoka)": "Lautoka (Vuda)",
          "LomaivitiOtherIslands": "Lomaiviti, other islands",
          "Vuda(Treasure/Beachconber)": "Vuda (Treasure, Beachcomber)"}


def name(s):
    if s in RENAME:
        return RENAME[s]
    s = re.sub(r"\s*\(", " (", s).replace("/", ", ")
    return s.replace("&", r"\&")


def tex(s):
    return name(s)


nodes = pd.read_csv(f"{NET}/network_nodes.csv")
links = pd.read_csv(f"{NET}/link_lengths.csv")

# --- communities ---
L = [r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{4.4cm}rrrrrr@{}}",
     r"\caption{The communities of the three networks. Population is the modelled population; "
     r"degree is the number of links; strength is the number of travellers leaving the community a "
     r"day, equal to the number arriving, and turnover is strength as a share of population; "
     r"betweenness (Betw.) uses path length $1/w_{ij}$; module is the Louvain module "
     r"(Section~\ref{sec:network-measures}). Entry points are marked $\ast$.}"
     r"\label{tab:communities}\\",
     r"\toprule",
     r"Community & Population & Degree & Strength & Turnover & Betw. & Module \\",
     r"\midrule\endfirsthead",
     r"\toprule",
     r"Community & Population & Degree & Strength & Turnover & Betw. & Module \\",
     r"\midrule\endhead",
     r"\bottomrule\endlastfoot"]
for c in COUNTRIES:
    x = nodes[nodes.country == LABEL[c]].sort_values("population", ascending=False)
    L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{LABEL[c]}}}}} \\")
    for r in x.itertuples():
        star = r"$^\ast$" if str(r.entry_point) == "True" else ""
        L.append(f"{tex(r.community)}{star} & {r.population:,} & {r.degree} & {r.strength_per_day:,.0f} & "
                 f"{100 * r.strength_per_day / r.population:.0f}\\% & {r.betweenness:.2f} & {r.module + 1} \\\\")
    if c != COUNTRIES[-1]:
        L.append(r"\addlinespace")
L.append(r"\end{longtable}")
open(f"{PAPER}/tab_communities.tex", "w").write("\n".join(L) + "\n")

# --- links: one row per pair of communities, with all modes serving it ---
T = [r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{7.6cm}lrr@{}}",
     r"\caption{The links of the three networks, with the modes serving each link, the straight-line "
     r"distance between the two communities, and the daily number of travellers $w_{ij}$ in each "
     r"direction. Fiji's three road links are described in "
     r"Section~\ref{sec:travel-volumes}.}\label{tab:links}\\",
     r"\toprule",
     r"Link & Mode & km & $w_{ij}$ \\",
     r"\midrule\endfirsthead",
     r"\toprule",
     r"Link & Mode & km & $w_{ij}$ \\",
     r"\midrule\endhead",
     r"\bottomrule\endlastfoot"]
for c in COUNTRIES:
    net = load_network(c)
    idx = {s: k for k, s in enumerate(net["names"])}
    x = links[links.country == c].copy()
    x["pair"] = x.apply(lambda r: tuple(sorted((r.a, r.b))), axis=1)
    g = x.groupby("pair").agg(mode=("mode", lambda m: ", ".join(sorted(set(m)))), km=("km", "first")).reset_index()
    g["w"] = [int(net["W"][idx[a], idx[b]]) for a, b in g.pair]
    g = g.sort_values("w", ascending=False)
    T.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{LABEL[c]}}}}} \\")
    for r in g.itertuples():
        a, b = r.pair
        T.append(f"{tex(a)} -- {tex(b)} & {r.mode} & {r.km:,.0f} & {r.w:,} \\\\")
    if c != COUNTRIES[-1]:
        T.append(r"\addlinespace")
T.append(r"\end{longtable}")
open(f"{PAPER}/tab_links.tex", "w").write("\n".join(T) + "\n")
print("wrote", f"{PAPER}/tab_communities.tex", f"{PAPER}/tab_links.tex")
