"""TN-SEIR, the clean model of the revised paper (Section 2).

Differences from the model as originally run (https://github.com/DataCody/TN-SEIR),
each of which
is stated in the paper:

  * migration is simultaneous: every departure is drawn from the state at the
    start of the day, x(t), and only then are arrivals added (Eq. 2). The
    original code moved people link by link and updated the state in place;
  * international visitors are a separate population: entry community j
    receives A_j(t) ~ U{lo..hi} arrivals a day, each exposed with probability
    eps and otherwise susceptible. Visitors stay at their entry community, mix
    with whoever is there, and leave with probability 1/stay a day. Residents
    do not travel abroad. (The original code instead sent A_j(t) randomly
    chosen occupants abroad every day, so residents emigrated at tourist rates
    and were replaced by susceptible visitors.) The resident population is
    conserved exactly;
  * infection probability is 1 - exp(-alpha * I / n) rather than
    min(1, alpha * I / n); the two agree to first order;
  * resident cumulative incidence, visitor infections and imported
    exposures are tracked separately;
  * a restriction is a set of closed nodes over a window [t0, t1): every
    domestic link of a closed node is removed, and arrivals to and departures
    from a closed entry community stop. Closing the outside-world node stops
    all international exchange. An optional factor kappa scales alpha inside
    closed communities (kappa = 1, travel-only, unless stated).

Network data are those of the original study: data/processed/<country>.json.
Domestic volume on a link is w_ij = floor(0.8 * v_ij), v_ij being the
scheduled daily capacity summed over the ports in each community (0.8 is a
load factor).
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OW = "Outside World"
LOAD_FACTOR = 0.8
COUNTRIES = ("fiji", "french_polynesia", "samoa")
LABEL = {"fiji": "Fiji", "french_polynesia": "French Polynesia", "samoa": "Samoa"}


# Corrections to the original network data, applied when corrected=True.
# Sources are in data/corrections/ (Samoa Bureau of Statistics 2021 district
# profiles; Samoa Shipping Corporation ferry routes).
CORRECTIONS = {
    "fiji": {
        # Fiji nodes are 2017 census tikina (district) populations. "Kadavu"
        # held the whole province (10,869), which includes Tavuki tikina
        # (4,033), itself a separate node: Kadavu excluding Tavuki is 6,836.
        "population": {"Kadavu": 10869 - 4033},
        # Road links missing from the original data, between neighbouring
        # modelled communities on Viti Levu's ring road (Queens and Kings
        # roads): Nadi-Lautoka, Suva-Sawakasa (Tailevu) and Suva-Serua. Daily
        # capacity by the Samoa road rule, 20% of the smaller population.
        "roads": [("Nadi", "Vuda(Lautoka)"), ("Suva", "Sawakasa"), ("Suva", "Serua")],
        "road_share": 0.2,
    },
    "samoa": {
        "population": {  # 10x transcription errors, and Satupaitea omitted
            "Falealupo": 1106, "Falelatai & Samatau": 3256, "Falealili": 4958,
            "Lotofaga": 1935, "Palauli & Satupaitea": 8338 + 1819,
        },
        # The international ferry (Apia-Pago Pago) sails from Matautu wharf,
        # Apia (Vaimauga), not from Salelologa (Faasaleleaga).
        "move_entry": {"Faasaleleaga": "Vaimauga"},
        # Mulifanua (Aiga i le Tai) - Salelologa (Faasaleleaga) ferry: about 3
        # sailings each way a day on the Lady Samoa III (740 passengers), i.e.
        # 2,220 seats a day each way. The original data had this pair as a road
        # link (1,176) plus a ferry link (50); a sea crossing has no road.
        "capacity": {("Aiga i le Tai", "Faasaleleaga"): 3 * 740},
        # Road links have no timetable. Assumed daily capacity between
        # neighbouring districts: 20% of the smaller district's population
        # (the rule behind the original data), recomputed with the corrected
        # populations.
        "road_share": 0.2,
    },
}


def load_network(country, corrected=True):
    """Return dict(names, n, W, entry): domestic communities only.

    entry[i] is the number of international links landing in community i
    (each brings U{lo..hi} arrivals per day).
    """
    d = json.load(open(f"{ROOT}/data/processed/{country}.json"))
    pop = {k: v for k, v in d["n"].items() if k != OW}
    names = sorted(pop)
    idx = {c: k for k, c in enumerate(names)}
    port_to_loc = {p.strip(): loc for loc, ports in d["ports_according_communities"].items() for p in ports}
    D = len(names)
    V = np.zeros((D, D))
    entry = np.zeros(D, dtype=np.int64)
    ow_links = set()
    corr = CORRECTIONS.get(country, {}) if corrected else {}
    pop.update(corr.get("population", {}))
    for key, vol in d["Connectivity Matrix W"].items():
        a, b = (port_to_loc.get(s.strip()) for s in key.split(","))
        if "road_share" in corr and key.count("LR") == 2 and a and b and OW not in (a, b):
            vol = corr["road_share"] * min(pop[a], pop[b])
        if not (a and b) or a == b:
            continue
        if OW in (a, b):
            ow_links.add(b if a == OW else a)
            continue
        V[idx[a], idx[b]] += vol
        V[idx[b], idx[a]] += vol
    for old, new in corr.get("move_entry", {}).items():
        if old in ow_links:
            ow_links.discard(old)
            ow_links.add(new)
    for (a, b), cap in corr.get("capacity", {}).items():
        V[idx[a], idx[b]] = V[idx[b], idx[a]] = cap
    for a, b in corr.get("roads", []):
        V[idx[a], idx[b]] += corr["road_share"] * min(pop[a], pop[b])
        V[idx[b], idx[a]] = V[idx[a], idx[b]]
    for c in ow_links:
        entry[idx[c]] = 1  # one community-level link per entry community
    W = np.floor(LOAD_FACTOR * V).astype(np.int64)
    n = np.array([pop[c] for c in names], dtype=np.int64)
    return dict(names=names, n=n, W=W, entry=entry, country=country)


def link_modes(country, corrected=True):
    """Modes of each domestic link, {(a, b) sorted community names: set of 'air', 'sea', 'road'}.
    The port suffix gives the mode (AP airport, FP ferry port, LR road); corrected
    ferry capacities are sea and added roads are road."""
    d = json.load(open(f"{ROOT}/data/processed/{country}.json"))
    p2l = {p.strip(): loc for loc, ps in d["ports_according_communities"].items() for p in ps}
    corr = CORRECTIONS.get(country, {}) if corrected else {}
    ferry = {tuple(sorted(k)) for k in corr.get("capacity", {})}
    modes = {}
    for key in d["Connectivity Matrix W"]:
        ports = [x.strip() for x in key.split(",")]
        a, b = (p2l.get(x) for x in ports)
        if not (a and b) or a == b or OW in (a, b):
            continue
        k = tuple(sorted((a, b)))
        m = "sea" if k in ferry else {"AP": "air", "FP": "sea", "LR": "road"}[ports[0][-2:]]
        modes.setdefault(k, set()).add(m)
    for a, b in corr.get("roads", []):
        modes.setdefault(tuple(sorted((a, b))), set()).add("road")
    return modes


def well_mixed(net):
    """One community with the same population and the same importation."""
    return dict(names=["all"], n=np.array([net["n"].sum()]), W=np.zeros((1, 1), np.int64),
                entry=np.array([net["entry"].sum()]), country=net["country"] + "_wm")


def busiest_links(net, k=3):
    W = net["W"]
    iu = np.triu_indices_from(W, 1)
    order = np.argsort(W[iu])[::-1][:k]
    return [(net["names"][iu[0][o]], net["names"][iu[1][o]]) for o in order]


def simulate(net, alpha, beta, gamma, arrivals=(200, 400), eps=0.1, stay=10.0, Tmax=730, seed=1,
             close_nodes=(), close_links=(), t0=30, t1=130, kappa=1.0, w_scale=1.0,
             stop_at=None, per_node=False, on_days=None, seed_infectious=None):
    """Simulate one realisation.

    Returns a dict of daily national series of length Tmax + 1 (day 0..Tmax):
    S, E, I, R (residents), Iv (visitors infectious), inc (new resident
    infections that day), inc_v (new visitor infections), imp (exposed
    arrivals that day); plus N (resident population).

    close_nodes: community names, may include "Outside World".
    close_links: pairs of community names.
    stop_at: stop once resident cumulative incidence / N reaches this level.
    eps: a number, or an array giving the exposed probability of arrivals on each day.
    seed_infectious: optional {community: count} of residents infectious at t = 0.
    on_days: optional boolean array; if given, the restriction is in force on
        day t when on_days[t] is True, instead of on [t0, t1).
    """
    rng = np.random.default_rng(seed)
    names, n, W0 = net["names"], net["n"], net["W"]
    D = len(names)
    W0 = np.floor(W0 * w_scale).astype(np.int64) if w_scale != 1 else W0
    idx = {c: k for k, c in enumerate(names)}
    closed = np.zeros(D, bool)
    for c in close_nodes:
        if c != OW:
            closed[idx[c]] = True
    Wc = W0.copy()
    Wc[closed, :] = 0
    Wc[:, closed] = 0
    for a, b in close_links:
        Wc[idx[a], idx[b]] = Wc[idx[b], idx[a]] = 0
    entry_c = net["entry"].copy()
    entry_c[closed] = 0
    if OW in close_nodes:
        entry_c[:] = 0
    q = 1.0 / stay
    alpha_v = np.broadcast_to(np.asarray(alpha, dtype=float), (D,)).copy()  # scalar or per community

    x = np.zeros((D, 4), dtype=np.int64)  # residents, by current location
    x[:, 0] = n
    for c, k in (seed_infectious or {}).items():
        x[idx[c], 0] -= k
        x[idx[c], 2] += k
    v = np.zeros((D, 4), dtype=np.int64)  # visitors, at their entry community
    N = int(n.sum())
    keys = ("S", "E", "I", "R", "Iv", "inc", "inc_v", "imp")
    out = {k: np.zeros(Tmax + 1, dtype=np.int64) for k in keys}
    out["S"][0] = N
    links = [(i, np.nonzero(W0[i])[0]) for i in range(D)]
    if per_node:  # infectious residents present in each community, by day
        out["I_node"] = np.zeros((Tmax + 1, D), dtype=np.int64)
        out["X_node"] = np.zeros((Tmax + 1, D, 4), dtype=np.int64)  # residents present, S E I R
        out["X_node"][0] = x
        # susceptible fraction averaged over the infectious present (sigma-bar_J of
        # Proposition 1) and the national susceptible fraction among those present
        out["sigJ"] = np.full(Tmax + 1, np.nan)
        out["sig"] = np.full(Tmax + 1, np.nan)
    cum = 0
    for t in range(Tmax):
        on = bool(on_days[t]) if on_days is not None else t0 <= t < t1
        eps_t = float(eps[t]) if np.ndim(eps) else eps
        W = Wc if on else W0
        entry = entry_c if on else net["entry"]
        a_loc = np.where(closed, kappa * alpha_v, alpha_v) if on else alpha_v
        # --- domestic migration: every departure is drawn from x(t) ---
        delta = np.zeros_like(x)
        for i, js in links:
            pool = x[i].copy()
            for j in js:
                w = W[i, j]
                if w == 0:
                    continue
                m = rng.multivariate_hypergeometric(pool, w)
                pool -= m
                delta[i] -= m
                delta[j] += m
        x = x + delta
        # --- international visitors: departures, then arrivals ---
        v = v - rng.binomial(v, q)
        for i in np.nonzero(entry)[0]:
            for _ in range(entry[i]):
                A = rng.integers(arrivals[0], arrivals[1] + 1)
                Ein = rng.binomial(A, eps_t)
                v[i, 0] += A - Ein
                v[i, 1] += Ein
                out["imp"][t + 1] += Ein
        # --- infection: residents and visitors present at i mix ---
        nloc = x.sum(1) + v.sum(1)
        p = -np.expm1(-a_loc * (x[:, 2] + v[:, 2]) / np.maximum(nloc, 1))
        if per_node:
            Sloc, Jloc = x[:, 0] + v[:, 0], x[:, 2] + v[:, 2]
            if Jloc.sum() > 0:
                out["sigJ"][t] = (Sloc / np.maximum(nloc, 1) * Jloc).sum() / Jloc.sum()
            out["sig"][t] = Sloc.sum() / nloc.sum()
        new = []
        for y in (x, v):
            S, E, I, R = y.T
            dSE = rng.binomial(S, p)
            dEI = rng.binomial(E, gamma)
            dIR = rng.binomial(I, beta)
            new.append((np.stack([S - dSE, E + dSE - dEI, I + dEI - dIR, R + dIR], axis=1), dSE.sum()))
        (x, inc), (v, inc_v) = new
        for k, val in zip("SEIR", x.sum(axis=0)):
            out[k][t + 1] = val
        out["Iv"][t + 1] = v[:, 2].sum()
        if per_node:
            out["I_node"][t + 1] = x[:, 2]
            out["X_node"][t + 1] = x
        out["inc"][t + 1] = inc
        out["inc_v"][t + 1] = inc_v
        cum += inc
        if stop_at is not None and cum >= stop_at * N:
            for k in keys:
                out[k] = out[k][: t + 2]
            break
    out["N"] = N
    return out


def dominant_growth(alpha, beta, gamma):
    """Dominant eigenvalue of the linearised national (E, I) map."""
    M = np.array([[1 - gamma, alpha], [gamma, 1 - beta]])
    return float(max(abs(np.linalg.eigvals(M))))


def network_growth(net, alpha, beta, gamma):
    """Perron root of the linearised mean (E, I) map on the network.

    Expected migration moves a fraction w_ij/n_i of those present in i to j;
    then infectious people present in i cause alpha_i new exposures a day.
    With alpha the same everywhere this equals dominant_growth().
    """
    n, W = net["n"].astype(float), net["W"].astype(float)
    D = len(n)
    P = W / n[:, None]
    P[np.arange(D), np.arange(D)] = 1 - P.sum(1)
    a = np.broadcast_to(np.asarray(alpha, dtype=float), (D,))
    Mig = np.kron(np.eye(2), P.T)
    T = np.block([[(1 - gamma) * np.eye(D), np.diag(a)], [gamma * np.eye(D), (1 - beta) * np.eye(D)]])
    return float(max(abs(np.linalg.eigvals(T @ Mig))))


def network_R0(net, alpha, beta, gamma):
    """Spectral radius of the next-generation matrix of the linearised mean
    (E, I) map on the network: new exposures F = [[0, diag(alpha)], [0, 0]] Mig,
    other transitions Sigma = [[(1-gamma)I, 0], [gamma I, (1-beta)I]] Mig, and
    R0 = rho(F (I - Sigma)^{-1}). With alpha the same everywhere this is alpha/beta.
    """
    n, W = net["n"].astype(float), net["W"].astype(float)
    D = len(n)
    P = W / n[:, None]
    P[np.arange(D), np.arange(D)] = 1 - P.sum(1)
    a = np.broadcast_to(np.asarray(alpha, dtype=float), (D,))
    Mig = np.kron(np.eye(2), P.T)
    Z = np.zeros((D, D))
    F = np.block([[Z, np.diag(a)], [Z, Z]]) @ Mig
    Sig = np.block([[(1 - gamma) * np.eye(D), Z], [gamma * np.eye(D), (1 - beta) * np.eye(D)]]) @ Mig
    K = F @ np.linalg.inv(np.eye(2 * D) - Sig)
    return float(max(abs(np.linalg.eigvals(K))))


def time_bought_theory(alpha, beta, gamma, t0, t1, after=True, lam=None):
    """Delay from suspending importation on [t0, t1) (Proposition 2)."""
    lam = dominant_growth(alpha, beta, gamma) if lam is None else lam
    L = np.log(lam)
    r = 1 - lam ** (-t0) + (lam ** (-t1) if after else 0.0)
    return -np.log(r) / L


def outcomes(o):
    """Per-run outcomes from a simulate() result."""
    N = o["N"]
    ci = np.cumsum(o["inc"]) / N
    I = o["I"]
    k = int(I.argmax())

    def first(level):
        h = np.nonzero(ci >= level)[0]
        return float(h[0]) if len(h) else np.nan

    def at(day):
        return float(ci[min(day, len(ci) - 1)])

    return dict(peak_I_100k=1e5 * I[k] / N, peak_day=k, ci_365=at(365), ci_final=float(ci[-1]),
                t01=first(0.01), t05=first(0.05), t10=first(0.10), t25=first(0.25),
                imported=float(o["imp"].sum()), visitor_inf=float(o["inc_v"].sum()))
