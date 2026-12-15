"""All simulation experiments of the revised paper, on the clean model.

Usage: python revised.py <experiment> [n_seeds]
  baseline   no intervention on each network at its own alpha, plus the
             well-mixed and no-domestic-travel comparators and the matched-R0
             grid (Sections 4.1-4.2)
  lockdown   the four restriction strategies on each network (Section 4.3)
  timebought delay bought by each strategy over a grid of R0 (Section 4.4)
  sensitivity one-at-a-time sensitivity (Section 4.5)
  hetero     transmission rate differing between communities: towns transmit
             at twice the rate of other communities, population-weighted mean
             unchanged; restrictions compared with the homogeneous model
Writes CSVs to results/revision/clean/.
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_model import (COUNTRIES, OW, ROOT, busiest_links, load_network, network_growth,
                         outcomes, simulate, time_bought_theory, well_mixed)

BETA, GAMMA = 1 / 16, 1 / 6
ALPHA = {"fiji": 0.077, "french_polynesia": 0.28, "samoa": 0.081}
OUT = f"{ROOT}/results/revision/clean"
T0, T1 = 30, 130
os.makedirs(OUT, exist_ok=True)


def strategies(net):
    names = net["names"]
    entry = [names[i] for i in np.nonzero(net["entry"])[0]]
    W = net["W"]
    entry_links = [(names[i], names[j]) for i in np.nonzero(net["entry"])[0]
                   for j in np.nonzero(W[i])[0]]
    return {
        "border": dict(close_nodes=[OW]),
        "entry_isolation": dict(close_links=entry_links),
        "busiest_routes": dict(close_links=busiest_links(net, 3)),
        "nationwide": dict(close_nodes=[OW] + list(names)),
    }, entry


ONLY = os.environ.get("TNSEIR_COUNTRIES")  # e.g. "fiji": rerun these, keep the others' rows
if ONLY:
    COUNTRIES = tuple(c for c in COUNTRIES if c in ONLY.split(","))


def write(name, rows):
    if ONLY and os.path.exists(f"{OUT}/{name}.csv"):
        with open(f"{OUT}/{name}.csv", newline="") as f:
            old = list(csv.DictReader(f))
        key = lambda r: r.get("country") or r.get("tag", "").split("|")[0]
        rows = [r for r in old if key(r) not in COUNTRIES] + rows
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def bands(series_list, N):
    """Daily 5/50/95% quantiles of resident prevalence per 100k and cumulative incidence."""
    I = np.array([s["I"] for s in series_list]) * 1e5 / N
    C = np.array([np.cumsum(s["inc"]) for s in series_list]) / N
    q = lambda a: np.quantile(a, [0.05, 0.5, 0.95], axis=0)
    return q(I), q(C)


def save_bands(tag, series_list, N, store):
    (I5, I50, I95), (C5, C50, C95) = bands(series_list, N)
    for t in range(len(I50)):
        store.append(dict(tag=tag, day=t, I_lo=I5[t], I_med=I50[t], I_hi=I95[t],
                          C_lo=C5[t], C_med=C50[t], C_hi=C95[t]))


def summarise(rows, key_cols, runs):
    o = [outcomes(r) for r in runs]
    d = dict(key_cols)
    for k in o[0]:
        v = np.array([x[k] for x in o], float)
        d[k] = np.nanmean(v)
        d[k + "_lo"] = np.nanquantile(v, 0.05) if np.isfinite(v).any() else np.nan
        d[k + "_hi"] = np.nanquantile(v, 0.95) if np.isfinite(v).any() else np.nan
    rows.append(d)
    return o


def baseline(n):
    rows, store = [], []
    for c in COUNTRIES:
        net = load_network(c)
        N = int(net["n"].sum())
        for R0 in sorted({round(ALPHA[c] / BETA, 3), 1.25, 2.5, 4.5}):
            a = R0 * BETA
            own = abs(a - ALPHA[c]) < 1e-9
            for variant, g, kw in (("tnseir", net, {}), ("well_mixed", well_mixed(net), {}),
                                   ("no_domestic", net, dict(w_scale=0.0))):
                runs = [simulate(g, a, BETA, GAMMA, seed=s, **kw) for s in range(1, n + 1)]
                summarise(rows, dict(country=c, R0=R0, alpha=a, own_alpha=own, variant=variant), runs)
                if own or R0 == 1.25:
                    save_bands(f"{c}|{R0}|{variant}", runs, N, store)
                print(c, R0, variant, f"{rows[-1]['peak_I_100k']:.0f}", f"{rows[-1]['ci_final']:.3f}", flush=True)
    write("baseline", rows)
    write("baseline_bands", store)


def lockdown(n):
    rows, store = [], []
    for c in COUNTRIES:
        net = load_network(c)
        N = int(net["n"].sum())
        strat, _ = strategies(net)
        ctrl = [simulate(net, ALPHA[c], BETA, GAMMA, seed=s) for s in range(1, n + 1)]
        oc = summarise(rows, dict(country=c, kappa=1.0, strategy="none"), ctrl)
        save_bands(f"{c}|none", ctrl, N, store)
        for kappa in (1.0, 0.5):
            for s_name, kw in strat.items():
                if kappa != 1.0 and s_name != "nationwide":
                    continue  # kappa only acts in closed communities
                runs = [simulate(net, ALPHA[c], BETA, GAMMA, seed=s, t0=T0, t1=T1, kappa=kappa, **kw)
                        for s in range(1, n + 1)]
                o = summarise(rows, dict(country=c, kappa=kappa, strategy=s_name), runs)
                r = rows[-1]
                for k in ("peak_I_100k", "peak_day", "ci_365", "ci_final", "t05", "t10"):
                    diff = np.array([x[k] - b[k] for x, b in zip(o, oc)], float)
                    r["d_" + k] = np.nanmean(diff)
                    r["d_" + k + "_lo"] = np.nanquantile(diff, 0.05)
                    r["d_" + k + "_hi"] = np.nanquantile(diff, 0.95)
                if kappa == 1.0:
                    save_bands(f"{c}|{s_name}", runs, N, store)
                print(c, kappa, s_name, f"peak {r['peak_I_100k']:.0f} ({r['d_peak_I_100k']:+.0f})",
                      f"delay {r['d_peak_day']:+.1f}", f"final {r['ci_final']:.3f}", flush=True)
    write("lockdown", rows)
    write("lockdown_bands", store)


def timebought(n):
    rows = []
    grid = (1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0)
    for c in COUNTRIES:
        net = load_network(c)
        strat, _ = strategies(net)
        for R0 in grid:
            a = R0 * BETA
            Tmax = 1100 if R0 < 1.25 else 730
            base = [outcomes(simulate(net, a, BETA, GAMMA, seed=s, Tmax=Tmax)) for s in range(1, n + 1)]
            for s_name, kw in strat.items():
                o = [outcomes(simulate(net, a, BETA, GAMMA, seed=s, Tmax=Tmax, t0=T0, t1=T1, **kw))
                     for s in range(1, n + 1)]
                d = np.array([x["peak_day"] - b["peak_day"] for x, b in zip(o, base)], float)
                dp = np.array([x["peak_I_100k"] / b["peak_I_100k"] - 1 for x, b in zip(o, base)])
                df = np.array([x["ci_final"] - b["ci_final"] for x, b in zip(o, base)])
                rows.append(dict(country=c, R0=R0, alpha=a, strategy=s_name,
                                 peak_delay=d.mean(), peak_delay_lo=np.quantile(d, 0.05),
                                 peak_delay_hi=np.quantile(d, 0.95),
                                 peak_change=dp.mean(), final_change=df.mean(),
                                 base_peak_day=np.mean([b["peak_day"] for b in base]),
                                 theory=time_bought_theory(a, BETA, GAMMA, T0, T1)))
                print(c, R0, s_name, f"{d.mean():+.1f} d (theory {rows[-1]['theory']:.1f})",
                      f"peak {100 * dp.mean():+.1f}%", flush=True)
    write("timebought", rows)


def sensitivity(n):
    """One-at-a-time variation around each country's baseline. Outcomes: the
    no-intervention epidemic and the effect of border closure and of a
    nationwide restriction."""
    rows = []
    variants = [("base", {}, {})]
    for p in (7, 10, 20):
        variants.append((f"inf_period={p}|R0 fixed", dict(beta=1 / p), dict(fix_R0=True)))
        variants.append((f"inf_period={p}|alpha fixed", dict(beta=1 / p), {}))
    for p in (3, 4, 8):
        variants.append((f"lat_period={p}", dict(gamma=1 / p), {}))
    for f in (0.5, 0.75, 1.25, 1.5):
        variants.append((f"alpha x{f}", dict(alpha_f=f), {}))
    for w in (0.0, 0.25, 0.5, 1.5):  # x2 would exceed some populations
        variants.append((f"domestic travel x{w}", dict(w_scale=w), {}))
    for s in (0.25, 0.5, 2.0, 4.0):
        variants.append((f"arrivals x{s}", dict(arr=s), {}))
    for e in (0.001, 0.01, 0.05, 0.2):
        variants.append((f"eps={e}", dict(eps=e), {}))
    for st in (5, 20):
        variants.append((f"stay={st}", dict(stay=st), {}))
    only = os.environ.get("SENS_ONLY")  # e.g. "eps=0.001,eps=0.01" to rerun some variants
    if only:
        variants = [x for x in variants if x[0] in only.split(",")]
    for c in COUNTRIES:
        net = load_network(c)
        strat, _ = strategies(net)
        for name, v, flags in variants:
            beta = v.get("beta", BETA)
            gamma = v.get("gamma", GAMMA)
            alpha = ALPHA[c] * v.get("alpha_f", 1.0)
            if flags.get("fix_R0"):
                alpha = ALPHA[c] / BETA * beta
            kw = dict(eps=v.get("eps", 0.1), stay=v.get("stay", 10.0), w_scale=v.get("w_scale", 1.0),
                      arrivals=tuple(int(round(x * v.get("arr", 1.0))) for x in (200, 400)))
            kw["Tmax"] = 1500 if kw["eps"] <= 0.01 else 730  # slow epidemics need longer to finish
            base = [outcomes(simulate(net, alpha, beta, gamma, seed=s, **kw)) for s in range(1, n + 1)]
            r = dict(country=c, variant=name, Tmax=kw["Tmax"], alpha=alpha, beta=beta, gamma=gamma, R0=alpha / beta,
                     peak_I_100k=np.mean([b["peak_I_100k"] for b in base]),
                     peak_day=np.mean([b["peak_day"] for b in base]),
                     ci_365=np.mean([b["ci_365"] for b in base]),
                     ci_final=np.mean([b["ci_final"] for b in base]),
                     imported_share=np.mean([b["imported"] / (b["imported"] + b["ci_final"] * net["n"].sum())
                                             for b in base]))
            for s_name in ("border", "nationwide"):
                o = [outcomes(simulate(net, alpha, beta, gamma, seed=s, t0=T0, t1=T1, **kw, **strat[s_name]))
                     for s in range(1, n + 1)]
                r[f"{s_name}_delay"] = np.mean([x["peak_day"] - b["peak_day"] for x, b in zip(o, base)])
                r[f"{s_name}_peak_change"] = np.mean([x["peak_I_100k"] / b["peak_I_100k"] - 1
                                                      for x, b in zip(o, base)])
                r[f"{s_name}_final_change"] = np.mean([x["ci_final"] - b["ci_final"] for x, b in zip(o, base)])
            r["theory_delay"] = time_bought_theory(alpha, beta, gamma, T0, T1) if alpha > beta else np.nan
            rows.append(r)
            print(c, name, f"R0 {r['R0']:.2f} peak {r['peak_I_100k']:.0f} final {r['ci_final']:.3f}",
                  f"border {r['border_delay']:+.1f} d nationwide {r['nationwide_delay']:+.1f} d "
                  f"{100 * r['nationwide_peak_change']:+.1f}%", flush=True)
    write("sensitivity_" + only.replace(",", "_").replace("=", "") if only else "sensitivity", rows)


URBAN = {"fiji": ("Suva", "Nadi", "Vuda(Lautoka)"), "french_polynesia": ("Tahiti",),
         "samoa": ("Vaimauga", "Faleata")}  # main towns: Suva, Nadi, Lautoka; Papeete; Apia


def alpha_vector(net, mean_alpha, ratio=2.0):
    """alpha_i = ratio * base in the towns, base elsewhere; population-weighted mean = mean_alpha."""
    c = np.array([ratio if x in URBAN[net["country"]] else 1.0 for x in net["names"]])
    n = net["n"].astype(float)
    return mean_alpha * c * n.sum() / (c * n).sum()


def hetero(n):
    rows = []
    for c in COUNTRIES:
        net = load_network(c)
        strat, _ = strategies(net)
        for R0 in (round(ALPHA[c] / BETA, 3), 2.5):
            a_mean = R0 * BETA
            for model, a in (("homogeneous", a_mean), ("heterogeneous", alpha_vector(net, a_mean))):
                lam = network_growth(net, a, BETA, GAMMA)
                th = time_bought_theory(a_mean, BETA, GAMMA, T0, T1, lam=lam)
                base = [outcomes(simulate(net, a, BETA, GAMMA, seed=s)) for s in range(1, n + 1)]
                rows.append(dict(country=c, R0_mean=R0, model=model, strategy="none", lam=lam, theory=th,
                                 peak_I_100k=np.mean([b["peak_I_100k"] for b in base]),
                                 peak_day=np.mean([b["peak_day"] for b in base]),
                                 ci_final=np.mean([b["ci_final"] for b in base])))
                print(c, R0, model, "none", f"lam {lam:.4f} peak {rows[-1]['peak_I_100k']:.0f}",
                      f"final {rows[-1]['ci_final']:.3f}", flush=True)
                for s_name, kw in strat.items():
                    o = [outcomes(simulate(net, a, BETA, GAMMA, seed=s, t0=T0, t1=T1, **kw))
                         for s in range(1, n + 1)]
                    d = np.array([x["peak_day"] - b["peak_day"] for x, b in zip(o, base)], float)
                    rows.append(dict(country=c, R0_mean=R0, model=model, strategy=s_name, lam=lam, theory=th,
                                     peak_I_100k=np.mean([x["peak_I_100k"] for x in o]),
                                     peak_day=np.mean([x["peak_day"] for x in o]),
                                     ci_final=np.mean([x["ci_final"] for x in o]),
                                     peak_delay=d.mean(), peak_delay_lo=np.quantile(d, 0.05),
                                     peak_delay_hi=np.quantile(d, 0.95),
                                     peak_change=np.mean([x["peak_I_100k"] / b["peak_I_100k"] - 1
                                                          for x, b in zip(o, base)]),
                                     final_change=np.mean([x["ci_final"] - b["ci_final"] for x, b in zip(o, base)])))
                    r = rows[-1]
                    print(c, R0, model, s_name, f"delay {r['peak_delay']:+.1f} (theory {th:.1f})",
                          f"peak {100 * r['peak_change']:+.1f}% final {r['final_change']:+.3f}", flush=True)
    write("hetero", rows)


def window(n):
    """Final size against the start day t0 of a 100-day nationwide restriction,
    with kappa = 1 (travel only) and kappa = 0.5, at each country's own alpha."""
    rows = []
    grid = list(range(0, 401, 20))
    Tmax = 1000  # late windows push the end of the epidemic past day 730
    for c in COUNTRIES:
        net = load_network(c)
        strat, _ = strategies(net)
        base = [outcomes(simulate(net, ALPHA[c], BETA, GAMMA, seed=s, Tmax=Tmax)) for s in range(1, n + 1)]
        rows.append(dict(country=c, kappa=np.nan, t0=np.nan, ci_final=np.mean([b["ci_final"] for b in base]),
                         peak_day=np.mean([b["peak_day"] for b in base]), final_change=0.0))
        print(c, "none", f"final {rows[-1]['ci_final']:.3f} peak day {rows[-1]['peak_day']:.0f}", flush=True)
        for kappa in (1.0, 0.5):
            for t0 in grid:
                o = [outcomes(simulate(net, ALPHA[c], BETA, GAMMA, seed=s, Tmax=Tmax, t0=t0, t1=t0 + 100,
                                       kappa=kappa, **strat["nationwide"])) for s in range(1, n + 1)]
                d = np.array([x["ci_final"] - b["ci_final"] for x, b in zip(o, base)])
                rows.append(dict(country=c, kappa=kappa, t0=t0, ci_final=np.mean([x["ci_final"] for x in o]),
                                 final_change=d.mean(), final_change_lo=np.quantile(d, 0.05),
                                 final_change_hi=np.quantile(d, 0.95),
                                 peak_day=np.mean([x["peak_day"] for x in o])))
                print(c, kappa, t0, f"final {rows[-1]['ci_final']:.3f} ({d.mean():+.3f})", flush=True)
    write("window", rows)


def disparity(n):
    """sigma-bar_J minus the national susceptible fraction, by day, at each
    country's own alpha (median and 90% band over runs)."""
    rows = []
    for c in COUNTRIES:
        net = load_network(c)
        runs = [simulate(net, ALPHA[c], BETA, GAMMA, seed=s, per_node=True) for s in range(1, n + 1)]
        dis = np.array([r["sigJ"] - r["sig"] for r in runs])
        q = np.nanquantile(dis, [0.05, 0.5, 0.95], axis=0)
        for t in range(dis.shape[1]):
            rows.append(dict(country=c, day=t, d_lo=q[0, t], d_med=q[1, t], d_hi=q[2, t]))
        print(c, f"min median disparity {np.nanmin(q[1]):.4f} on day {int(np.nanargmin(q[1]))}", flush=True)
    write("disparity", rows)


def eps_wave(T, peak=0.1, background=0.002, day=120, width=35.0):
    """Exposed probability of arrivals on each day during one outside wave."""
    t = np.arange(T + 1)
    return background + (peak - background) * np.exp(-((t - day) / width) ** 2)


def responsive_days(eps, threshold, lag):
    """Border closed on day t when the reported exposed probability, eps(t - lag), exceeds threshold."""
    rep = np.concatenate([np.full(lag, eps[0]), eps[: len(eps) - lag]]) if lag else eps
    return rep > threshold


def reported(eps, lag):
    """The exposed probability as known on day t: eps(t - lag)."""
    return np.concatenate([np.full(lag, eps[0]), eps[: len(eps) - lag]]) if lag else eps.copy()


def hysteresis_days(eps, on, off, lag):
    """Close when the reported value rises above `on`; reopen only once it falls below `off`."""
    r, days, closed = reported(eps, lag), np.zeros(len(eps), bool), False
    for t, x in enumerate(r):
        closed = x > on if not closed else x >= off
        days[t] = closed
    return days


def trigger_days(eps, lag, length=100, threshold=None, doubling=None):
    """Close for `length` days from the first day on which the reported value exceeds
    `threshold`, or has at least doubled over the previous `doubling` days."""
    r = reported(eps, lag)
    if threshold is not None:
        hit = np.nonzero(r > threshold)[0]
    else:
        hit = np.nonzero(r[doubling:] >= 2 * r[:-doubling])[0] + doubling
    days = np.zeros(len(eps), bool)
    days[hit[0]: hit[0] + length] = True
    return days


def outside_policies(eps):
    fixed = np.zeros(len(eps), bool)
    fixed[T0:T1] = True
    p = {"fixed": fixed}
    for lag in (0, 14, 28):
        p[f"threshold0.02_lag{lag}"] = responsive_days(eps, 0.02, lag)
    p["threshold0.005_lag14"] = responsive_days(eps, 0.005, 14)
    p["threshold0.05_lag14"] = responsive_days(eps, 0.05, 14)
    p["hysteresis_lag14"] = hysteresis_days(eps, 0.02, 0.005, 14)
    p["trigger100_lag14"] = trigger_days(eps, 14, threshold=0.02)
    p["warning100_lag14"] = trigger_days(eps, 14, doubling=14)
    return p


def outside(n):
    """One wave outside the country: fixed versus responsive border closure."""
    rows, store = [], []
    Tmax = 1000
    eps = eps_wave(Tmax)
    policies = outside_policies(eps)
    for c in COUNTRIES:
        net = load_network(c)
        N = int(net["n"].sum())
        lam = network_growth(net, ALPHA[c], BETA, GAMMA)
        w = lam ** -np.arange(Tmax + 1.0)
        base_runs = [simulate(net, ALPHA[c], BETA, GAMMA, eps=eps, Tmax=Tmax, seed=s) for s in range(1, n + 1)]
        base = [outcomes(r) for r in base_runs]
        save_bands(f"{c}|none", base_runs, N, store)
        rows.append(dict(country=c, policy="none", peak_I_100k=np.mean([b["peak_I_100k"] for b in base]),
                         peak_day=np.mean([b["peak_day"] for b in base]),
                         ci_final=np.mean([b["ci_final"] for b in base])))
        print(c, "none", f"peak {rows[-1]['peak_I_100k']:.0f} day {rows[-1]['peak_day']:.0f}",
              f"final {rows[-1]['ci_final']:.3f}", flush=True)
        for name, days in policies.items():
            F = (w * eps)[days].sum() / (w * eps).sum()
            th = -np.log(1 - F) / np.log(lam)
            runs = [simulate(net, ALPHA[c], BETA, GAMMA, eps=eps, Tmax=Tmax, seed=s, on_days=days,
                             close_nodes=[OW]) for s in range(1, n + 1)]
            o = [outcomes(r) for r in runs]
            save_bands(f"{c}|{name}", runs, N, store)
            d = np.array([x["peak_day"] - b["peak_day"] for x, b in zip(o, base)], float)
            on = np.nonzero(days)[0]
            rows.append(dict(country=c, policy=name, start=int(on[0]), end=int(on[-1]) + 1, length=int(days.sum()),
                             theory=th, peak_delay=d.mean(), peak_delay_lo=np.quantile(d, 0.05),
                             peak_delay_hi=np.quantile(d, 0.95),
                             peak_I_100k=np.mean([x["peak_I_100k"] for x in o]),
                             peak_day=np.mean([x["peak_day"] for x in o]),
                             ci_final=np.mean([x["ci_final"] for x in o]),
                             final_change=np.mean([x["ci_final"] - b["ci_final"] for x, b in zip(o, base)])))
            r = rows[-1]
            print(c, name, f"days {r['start']}-{r['end']} ({r['length']})",
                  f"delay {r['peak_delay']:+.1f} ({r['peak_delay_lo']:.0f}, {r['peak_delay_hi']:.0f}) theory {th:.1f}",
                  f"final {r['final_change']:+.3f}", flush=True)
    write("outside", rows)
    write("outside_bands", store)


if __name__ == "__main__":
    exp = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else {"baseline": 50, "lockdown": 100,
                                                     "timebought": 30, "sensitivity": 20, "hetero": 50,
                                                     "window": 20, "disparity": 30, "outside": 50}[exp]
    t = time.time()
    globals()[exp](n)
    print(f"done in {time.time() - t:.0f} s", flush=True)
