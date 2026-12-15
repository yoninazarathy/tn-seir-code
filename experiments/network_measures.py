"""Network summary measures for the three TN-SEIR travel networks (R1.1, R2.2).

Builds the community-level network exactly as the simulation does
(src/data/con_matrix.py in DataCody/TN-SEIR: port-level links summed onto
communities, symmetric volumes), then reports descriptive measures.

Domestic edge weight is the *simulated* daily flow, i.e. 0.8 * w_ij in each
direction (migration.py's undocumented factor). Outside-world links carry no
volume in the simulation: arrivals are drawn U{200..400} per entry link per day.

Usage:
    uv run --with networkx --with numpy --with pandas \
        scripts/network_measures.py [repo_root] [outdir]
"""
import json
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd

CODE = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CODE, "results", "revision", "network")
os.makedirs(OUT, exist_ok=True)

COUNTRIES = {"fiji": "Fiji", "french_polynesia": "French Polynesia", "samoa": "Samoa"}
OW = "Outside World"
DOMESTIC_FACTOR = 0.8          # migration.py
ARRIVALS_PER_LINK = (200, 400)  # what the published runs used


def load(country):
    """Community-level populations and daily capacities, with the same
    corrections as the simulation (clean_model.CORRECTIONS)."""
    sys.path.insert(0, os.path.join(CODE, "experiments"))
    from clean_model import CORRECTIONS
    d = json.load(open(f"{CODE}/data/processed/{country}.json"))
    corr = CORRECTIONS.get(country, {})
    pop = {k: v for k, v in d["n"].items() if k != OW}
    pop.update(corr.get("population", {}))
    port_to_loc = {p.strip(): loc for loc, ports in d["ports_according_communities"].items() for p in ports}
    flows = {}
    for key, vol in d["Connectivity Matrix W"].items():
        a, b = (port_to_loc.get(s.strip()) for s in key.split(","))
        if a and b and a != b:
            if "road_share" in corr and key.count("LR") == 2 and OW not in (a, b):
                vol = corr["road_share"] * min(pop[a], pop[b])
            k = tuple(sorted((a, b)))
            flows[k] = flows.get(k, 0) + vol
    for old, new in corr.get("move_entry", {}).items():
        k_old = tuple(sorted((OW, old)))
        if k_old in flows:
            flows[tuple(sorted((OW, new)))] = flows.pop(k_old)
    for (a, b), cap in corr.get("capacity", {}).items():
        flows[tuple(sorted((a, b)))] = cap
    for a, b in corr.get("roads", []):
        k = tuple(sorted((a, b)))
        flows[k] = flows.get(k, 0) + corr["road_share"] * min(pop[a], pop[b])
    return pop, flows


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())


summary, nodes_all = {}, []
for key, name in COUNTRIES.items():
    pop, flows = load(key)
    G = nx.Graph()
    G.add_nodes_from(pop)
    entry = set()
    for (a, b), vol in flows.items():
        if OW in (a, b):
            entry.add(b if a == OW else a)
        else:
            G.add_edge(a, b, w=DOMESTIC_FACTOR * vol, dist=1.0 / vol)
    # Isolated communities are a modelling fact worth surfacing, not hiding.
    isolated = [n for n in G if G.degree(n) == 0]
    comps = list(nx.connected_components(G))
    H = G.subgraph(max(comps, key=len))

    N = sum(pop.values())
    strength = dict(G.degree(weight="w"))
    deg = dict(G.degree())
    btw = nx.betweenness_centrality(G, weight="dist", normalized=True)
    eig = nx.eigenvector_centrality_numpy(H, weight="w")
    clo = nx.closeness_centrality(G, distance="dist")
    total_flow = sum(nx.get_edge_attributes(G, "w").values())  # one direction per edge
    s_sorted = sorted(strength.values(), reverse=True)
    # The simulation collapses parallel port links onto one community edge, and
    # draws arrivals once per community-level edge -- so French Polynesia, whose
    # airport and ferry links both land on Tahiti, gets one draw, not two.
    arr_lo, arr_hi = (len(entry) * a for a in ARRIVALS_PER_LINK)
    parts = nx.community.louvain_communities(G, weight="w", seed=1)
    Q = nx.community.modularity(G, parts, weight="w")
    module = {n: i for i, p in enumerate(sorted(parts, key=len, reverse=True)) for n in p}

    summary[name] = {
        "Communities (domestic nodes)": G.number_of_nodes(),
        "Domestic links": G.number_of_edges(),
        "Density": nx.density(G),
        "Connected components": len(comps),
        "Isolated communities": len(isolated),
        "Diameter (hops, largest comp.)": nx.diameter(H),
        "Mean shortest path (hops)": nx.average_shortest_path_length(H),
        "Mean degree": np.mean(list(deg.values())),
        "Max degree": max(deg.values()),
        "Avg clustering": nx.average_clustering(G),
        "Degree assortativity": nx.degree_assortativity_coefficient(G) if G.number_of_edges() > 1 else np.nan,
        "Simulated population": N,
        "Population Gini": gini(list(pop.values())),
        "Daily domestic movers (both dirs)": 2 * total_flow,
        "Domestic movers per 100k per day": 1e5 * 2 * total_flow / N,
        "Louvain modules (weighted)": len(parts),
        "Modularity Q (weighted)": Q,
        "Strength Gini": gini(s_sorted),
        "Top-node share of strength": s_sorted[0] / sum(s_sorted),
        "Top-3 share of strength": sum(s_sorted[:3]) / sum(s_sorted),
        "Entry-point communities": len(entry),
        "Daily arrivals (simulated)": f"{arr_lo}-{arr_hi}",
        "Arrivals per 100k per day": f"{1e5*arr_lo/N:.0f}-{1e5*arr_hi/N:.0f}",
        "Exposed imports per 100k per day": f"{1e4*arr_lo/N:.0f}-{1e4*arr_hi/N:.0f}",
        "Entry-point pop. share": sum(pop[e] for e in entry) / N,
    }
    for n in G:
        nodes_all.append({
            "country": name, "community": n, "population": pop[n],
            "entry_point": n in entry, "degree": deg[n],
            "strength_per_day": strength[n],
            "strength_per_100k_resident": 1e5 * strength[n] / pop[n] if pop[n] else np.nan,
            "betweenness": btw[n], "eigenvector": eig.get(n, 0.0), "closeness": clo[n],
            "module": module[n],
        })
    if isolated:
        print(f"[{name}] isolated communities: {isolated}")

S = pd.DataFrame(summary)
nodes = pd.DataFrame(nodes_all)
S.to_csv(f"{OUT}/network_summary.csv")
nodes.to_csv(f"{OUT}/network_nodes.csv", index=False)

pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format)
print(S.to_string())
for name in COUNTRIES.values():
    t = nodes[nodes.country == name].sort_values("betweenness", ascending=False).head(5)
    print(f"\n{name}: top 5 by betweenness")
    print(t.drop(columns="country").to_string(index=False))


# Link lengths: great-circle (straight-line) distance between the communities'
# locations (data/processed/community_coordinates.csv, as in Figure 2), for every
# domestic link, by mode. The port suffix gives the mode: AP airport, FP ferry
# port, LR road. A link corrected to a ferry in clean_model.CORRECTIONS
# ("capacity", the Upolu-Savai'i crossing) is counted as sea, not road.
def link_lengths():
    sys.path.insert(0, os.path.join(CODE, "experiments"))
    from clean_model import CORRECTIONS, load_network

    def corr_roads(c):
        return CORRECTIONS.get(c, {}).get("roads", [])
    xy = pd.read_csv(f"{CODE}/data/processed/community_coordinates.csv")
    rows = []
    for c in COUNTRIES:
        d = json.load(open(f"{CODE}/data/processed/{c}.json"))
        net = load_network(c)
        idx = {x: k for k, x in enumerate(net["names"])}
        p2l = {p.strip(): loc for loc, ps in d["ports_according_communities"].items() for p in ps}
        ferry = {tuple(sorted(k)) for k in CORRECTIONS.get(c, {}).get("capacity", {})}
        P = {r.community: (np.radians(r.lat), np.radians(r.lon)) for r in xy[xy.country == c].itertuples()}
        seen = set()
        for key in d["Connectivity Matrix W"]:
            ports = [x.strip() for x in key.split(",")]
            a, b = (p2l.get(x) for x in ports)
            if not (a and b) or a == b or OW in (a, b) or net["W"][idx[a], idx[b]] == 0:
                continue
            pair = tuple(sorted((a, b)))
            mode = {"AP": "air", "FP": "sea", "LR": "road"}[ports[0][-2:]]
            if pair in ferry:
                mode = "sea"
            if (pair, mode) in seen:
                continue
            seen.add((pair, mode))
            (a1, o1), (a2, o2) = P[a], P[b]
            h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
            rows.append(dict(country=c, a=pair[0], b=pair[1], mode=mode,
                             km=2 * 6371 * np.arcsin(np.sqrt(h)), travellers=int(net["W"][idx[a], idx[b]])))
        for a, b in corr_roads(c):  # roads added in clean_model.CORRECTIONS
            pair = tuple(sorted((a, b)))
            if (pair, "road") in seen:
                continue
            seen.add((pair, "road"))
            (a1, o1), (a2, o2) = P[a], P[b]
            h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
            rows.append(dict(country=c, a=pair[0], b=pair[1], mode="road",
                             km=2 * 6371 * np.arcsin(np.sqrt(h)), travellers=int(net["W"][idx[a], idx[b]])))
    L = pd.DataFrame(rows)
    L.to_csv(f"{OUT}/link_lengths.csv", index=False)

    def summary(x):
        o = x.sort_values("km")
        wmed = o.km.iloc[np.searchsorted(np.cumsum(o.travellers) / o.travellers.sum(), 0.5)]
        return pd.Series(dict(links=len(x), median=x.km.median(), min=x.km.min(), max=x.km.max(),
                              median_per_traveller=wmed))
    pairs = L.drop_duplicates(["country", "a", "b"])  # a pair served by two modes is one link
    print("\nLink lengths, km (straight line), all links")
    print(pairs.groupby("country").apply(summary).round(1).to_string())
    print("\nBy mode")
    print(L.groupby(["country", "mode"]).apply(summary).round(1).to_string())


link_lengths()
