"""Figure: the three travel networks drawn on maps (replaces the original Figure 2).

Coastlines: Natural Earth 10m land and minor islands (public domain), path given
as argv[1]. Community positions: data/processed/community_coordinates.csv.
Network: clean_model.load_network (corrected data).

Usage: uv run --with numpy --with matplotlib --with pyshp python fig_networks.py <ne_dir> [paper_dir]
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapefile
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import ROOT, link_modes, load_network

NE = sys.argv[1]
PAPER = sys.argv[2] if len(sys.argv) > 2 else "."
LAND, COAST, INK, GREY = "#ece8df", "#bdb6a6", "#2b2b2b", "#7a7974"
ENTRY, NODE = "#eb6834", "#5b5a57"
# line style by mode: road dark solid, sea mid-grey solid, air light grey dashed
MODE = {"road": dict(color="#4d4b47", ls="-"), "sea": dict(color="#8f8a80", ls="-"),
        "air": dict(color="#a9a49a", ls=(0, (2.4, 1.2)))}
POP_SCALE = 0.0016  # marker area (pt^2) per resident
FLOW_SCALE = 0.42   # line width per sqrt(travellers/day)

coords = {}
for r in csv.DictReader(open(f"{ROOT}/data/processed/community_coordinates.csv")):
    coords[(r["country"], r["community"])] = (float(r["lat"]), float(r["lon"]))

LABEL = {
    "fiji": {"Nadi": ("Nadi", -4, -13, "center"), "Suva": ("Suva", 8, -11, "left"),
             "Vuda(Lautoka)": ("Lautoka", 0, 14, "center"), "Bua/Macuata/Cakaudrove": ("Vanua Levu", 9, 4, "left"),
             "Kadavu": ("Kadavu", 8, -8, "left"), "Ovalau": ("Ovalau", 8, -8, "left"),
             "Wainikeli": ("Taveuni", 8, 3, "left"), "Yasawa": ("Yasawa", 8, 3, "left"),
             "Lakeba": ("Lakeba", -8, 5, "right"), "Sawakasa": ("Tailevu", 7, 11, "left")},
    "french_polynesia": {"Tahiti": ("Tahiti", 9, -14, "left"), "Rangiroa": ("Rangiroa", 12, -5, "left"),
                         "Nuku Hiva": ("Nuku Hiva", 8, 8, "left"), "Hiva Oa": ("Hiva Oa", 8, -5, "left"),
                         "Tubuai": ("Tubuai", -8, -9, "right"), "Rurutu": ("Rurutu", 5, 8, "left"),
                         "Gambier": ("Mangareva", -3, 10, "right"), "Hao": ("Hao", 8, 0, "left"),
                         "Raivavae": ("Raivavae", 8, 7, "left")},
    "samoa": {"Vaimauga": ("Apia", 9, 9, "left"), "Aana Alofi": ("Faleolo", 5, 12, "center"),
              "Faasaleleaga": ("Salelologa", -8, -13, "right"), "Aiga i le Tai": ("Mulifanua", -7, -13, "right")},
}
INSET_LABEL = {"Tahiti": ("Tahiti", -4, 13, "right"), "Moorea": ("Moorea", -9, -9, "right"),
               "Bora Bora": ("Bora Bora", 0, 12, "center"), "Raiatea": ("Raiatea", 0, -13, "center"),
               "Huahine": ("Huahine", 8, 3, "left"),
               "Maupiti": ("Maupiti", 0, -12, "center")}


def lon_fix(country, lon):
    return lon + 360 if country == "fiji" and lon < 0 else lon


def load_land(box, shift=False):
    """Polygons (lists of (lon, lat) arrays) intersecting box = (lon0, lon1, lat0, lat1)."""
    out = []
    for name in ("ne_10m_land", "ne_10m_minor_islands"):
        sf = shapefile.Reader(f"{NE}/{name}/{name}.shp")
        for sh in sf.shapes():
            bx = sh.bbox
            for off in ((0, 360) if shift else (0,)):
                if bx[2] + off < box[0] or bx[0] + off > box[1] or bx[3] < box[2] or bx[1] > box[3]:
                    continue
                pts = np.array(sh.points)
                parts = list(sh.parts) + [len(pts)]
                for a, b in zip(parts[:-1], parts[1:]):
                    p = pts[a:b].copy()
                    p[:, 0] += off
                    out.append(p)
    return out


def draw(ax, country, box, labels, label_fs=9, inset=False, lw_scale=1.0, size_scale=1.0):
    net = load_network(country)
    modes = link_modes(country)
    names, n, W, entry = net["names"], net["n"], net["W"], net["entry"]
    lat0 = np.mean(box[2:])
    for p in load_land(box, shift=(country == "fiji")):
        ax.add_patch(Polygon(p, closed=True, fc=LAND, ec=COAST, lw=0.4, zorder=0))
    xy = np.array([[lon_fix(country, coords[(country, c)][1]), coords[(country, c)][0]] for c in names])
    D = len(names)
    inside = (xy[:, 0] >= box[0]) & (xy[:, 0] <= box[1]) & (xy[:, 1] >= box[2]) & (xy[:, 1] <= box[3])
    for i in range(D):
        for j in range(i + 1, D):
            if W[i, j] > 0 and not (inset and not (inside[i] and inside[j])):
                m = modes.get(tuple(sorted((names[i], names[j]))), {"air"})
                st = MODE["road" if "road" in m else "sea" if "sea" in m else "air"]
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], alpha=0.9, solid_capstyle="round", dash_capstyle="butt",
                        lw=lw_scale * FLOW_SCALE * np.sqrt(W[i, j]) / 10 + 0.3, zorder=1, **st)
    order = np.argsort(-n)
    ax.scatter(xy[order, 0], xy[order, 1], s=size_scale * (POP_SCALE * n[order] + 6),
               c=[ENTRY if entry[k] else NODE for k in order], edgecolor="white", lw=0.7, zorder=3)
    for k, c in enumerate(names):
        if c in labels:
            txt, dx, dy, ha = labels[c]
            ax.annotate(txt, xy[k], xytext=(dx, dy), textcoords="offset points", fontsize=label_fs,
                        color=INK, zorder=4, ha=ha, va="center")
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_aspect(1 / np.cos(np.radians(lat0)))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d8d4cb" if not inset else GREY); s.set_linewidth(0.6)


def scalebar(ax, km, box, where=(0.05, 0.06), fs=9):
    lat0 = np.mean(box[2:])
    dlon = km / (111.32 * np.cos(np.radians(lat0)))
    x0 = box[0] + where[0] * (box[1] - box[0]); y0 = box[2] + where[1] * (box[3] - box[2])
    ax.plot([x0, x0 + dlon], [y0, y0], color=INK, lw=1.2)
    ax.text(x0 + dlon / 2, y0 + 0.02 * (box[3] - box[2]), f"{km} km", ha="center", va="bottom", fontsize=fs, color=INK)


plt.rcParams.update({"font.size": 8})
BF = (176.85, 181.75, -19.4, -15.9)
BS = (-172.85, -171.35, -14.15, -13.35)
BP = (-153.5, -133.5, -24.5, -7.5)


def ratio(b):  # width / height of a map box on the page
    return (b[1] - b[0]) * np.cos(np.radians(np.mean(b[2:]))) / (b[3] - b[2])


# Layout in inches: Fiji large on the left; French Polynesia above Samoa on the
# right; one legend strip under all three.
FW, TITLE, GAP, PAD, VGAP, LEGH = 7.2, 0.22, 0.14, 0.04, 0.08, 0.36
WL = 4.2
WR = FW - WL - GAP - 2 * PAD
hP, hS = WR / ratio(BP), WR / ratio(BS)
HR = TITLE + hP + VGAP + TITLE + hS          # right column
hF = HR - TITLE
# stretch Fiji's box north-south so that it fills the left column
cF = -17.75
span = (BF[1] - BF[0]) * np.cos(np.radians(cF)) * hF / WL
BF = (BF[0], BF[1], cF - span / 2, cF + span / 2)
FH = PAD + LEGH + HR + PAD
fig = plt.figure(figsize=(FW, FH))
def box(x, y, w, h):
    return [x / FW, y / FH, w / FW, h / FH]
base = PAD + LEGH
axF = fig.add_axes(box(PAD, base, WL, hF))
axS = fig.add_axes(box(PAD + WL + GAP, base, WR, hS))
axP = fig.add_axes(box(PAD + WL + GAP, base + hS + TITLE + VGAP, WR, hP))
draw(axF, "fiji", BF, LABEL["fiji"], label_fs=8.5); scalebar(axF, 100, BF, where=(0.04, 0.05))
draw(axS, "samoa", BS, LABEL["samoa"], label_fs=7.5); scalebar(axS, 20, BS, fs=7.5)
draw(axP, "french_polynesia", BP, LABEL["french_polynesia"], label_fs=7)
scalebar(axP, 500, BP, where=(0.52, 0.04), fs=7.5)
for a, t in ((axF, "Fiji"), (axS, "Samoa"), (axP, "French Polynesia")):
    a.set_title(t, fontsize=9.5, loc="left", color=INK, pad=3)
# inset: Society Islands
BI = (-152.75, -149.1, -17.95, -16.0)
ins = axP.inset_axes([0.012, 0.545, 0.56, 0.43])
draw(ins, "french_polynesia", BI, INSET_LABEL, label_fs=6.5, inset=True)
ins.set_title("Society Islands", fontsize=7, loc="right", color=INK, pad=2)
from matplotlib.patches import Rectangle
axP.add_patch(Rectangle((BI[0], BI[2]), BI[1] - BI[0], BI[3] - BI[2], fill=False, ec=GREY, lw=0.6, zorder=5))
# legend strip: residents, entry point, mode, travellers
def pop_h(p, lab):
    return Line2D([], [], ls="", marker="o", ms=np.sqrt(POP_SCALE * p + 6), mfc=NODE, mec="white", label=lab)
def flow_h(f, lab):
    return Line2D([], [], color=MODE["sea"]["color"], lw=FLOW_SCALE * np.sqrt(f) / 10 + 0.3, label=lab)
def mode_h(m, lab):
    return Line2D([], [], lw=1.6, label=lab, **MODE[m])
entry_h = Line2D([], [], ls="", marker="o", ms=6, mfc=ENTRY, mec="white", label="entry point")
hs = [pop_h(5000, "5,000 residents"), pop_h(50000, "50,000"), pop_h(190000, "190,000"), entry_h,
      mode_h("road", "road"), mode_h("sea", "ferry"), mode_h("air", "air"),
      flow_h(100, "100 travellers/day"), flow_h(1000, "1,000"), flow_h(5000, "5,000")]
fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, PAD / FH), ncol=10, fontsize=6.6, frameon=False,
           handlelength=2.0, handletextpad=0.5, columnspacing=1.0, borderaxespad=0.1)
fig.savefig(f"{PAPER}/fig_networks.png", dpi=300)
print("wrote", f"{PAPER}/fig_networks.png")
