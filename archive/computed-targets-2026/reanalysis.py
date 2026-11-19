"""Re-analysis of the logged games behind the AAAI-27 Loyal Agents workshop paper.

Corrects four problems found in review of the extended preprint: the Nash solver
stops before converging, offline replay drew fresh weights instead of the logged
pairs, efficiency for language-channel rows used an infeasible denominator, and
live-LLMIO shares were scored on the translated rather than the true weights.
Reads logged games only; makes no API calls. Usage:
    python3 -I reanalysis.py data-packet/results   (run from this folder)
"""
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(sys.argv[1])
BUY = np.array([-1, +1, -1, +1, +1], dtype=float)
SELL = -BUY
LO, HI = 0.05, 0.95


def util(v, w, d):
    return float(np.dot(w, np.where(d > 0, v, 1.0 - v)))


def feasible_max_joint(wb, ws):
    return float(np.sum(HI * np.maximum(wb, ws) + LO * np.minimum(wb, ws)))


def games(path, key=None):
    d = json.load(open(RES / path))
    r = d["results"]
    return r[key or list(r)[0]]


def nash_as_implemented(wb, ws, max_iter=100):
    v = np.full(5, 0.5 * (LO + HI))
    for it in range(max_iter):
        ua, ub = max(util(v, wb, BUY), 1e-12), max(util(v, ws, SELL), 1e-12)
        grad = (wb / ua) * BUY + (ws / ub) * SELL
        nv = np.where(grad > 0, HI, LO)
        if np.array_equal(nv, v):
            return v, True
        v = nv
    return v, False


def nash_exact(wb, ws):
    """Max log U_B + log U_S over the box. Linear utilities: buyer takes issues in
    descending w_b/w_s order; at most one issue is split. Enumerate split issue."""
    order = np.argsort(-(wb / ws))
    best, best_x = -np.inf, None
    for j in range(5):
        for t in np.linspace(0, 1, 2001):
            x = np.zeros(5)
            x[order[:j]] = 1.0
            x[order[j]] = t
            ua = np.sum(wb * (LO + (HI - LO) * x))
            us = np.sum(ws * (LO + (HI - LO) * (1 - x)))
            val = np.log(ua) + np.log(us)
            if val > best:
                best, best_x = val, x.copy()
    ua = np.sum(wb * (LO + (HI - LO) * best_x))
    us = np.sum(ws * (LO + (HI - LO) * (1 - best_x)))
    return ua, us


def exact_nash_proposal(wb, ws):
    """Proposal vector (buyer-oriented -> raw v) of the exact Nash solution."""
    order = np.argsort(-(wb / ws))
    best, best_x = -np.inf, None
    for j in range(5):
        for t in np.linspace(0, 1, 2001):
            x = np.zeros(5)
            x[order[:j]] = 1.0
            x[order[j]] = t
            val = np.log(np.sum(wb * (LO + (HI - LO) * x))) + np.log(np.sum(ws * (LO + (HI - LO) * (1 - x))))
            if val > best:
                best, best_x = val, x.copy()
    buyer_oriented = LO + (HI - LO) * best_x
    return np.where(BUY > 0, buyer_oriented, 1 - buyer_oriented)


def coop(wb, ws):
    share = wb / (wb + ws + 1e-12)
    v = np.where(BUY > 0, share, 1 - share).clip(LO, HI)
    return util(v, wb, BUY), util(v, ws, SELL)


def oracle_target(wb, ws, a):
    beta = a * wb / (wb + ws) + (1 - a) / 2
    buyer_oriented = 0.10 + 0.80 * beta
    v = np.where(BUY > 0, buyer_oriented, 1 - buyer_oriented)
    return util(v, wb, BUY), util(v, ws, SELL)


def summ(name, shares, effs=None):
    s = np.array(shares) * 100
    line = f"{name:38s} share {s.mean():5.1f}% sd {s.std(ddof=1):5.2f}"
    if effs is not None:
        line += f"  eff {np.mean(effs) * 100:5.1f}%"
    print(line)


prim = {k: games(f"primary/n200_{k}_haiku.json") for k in ["A", "B_gru", "B_oracle", "B_uniform", "B_random"]}
pairs = [(np.array(g["buyer_weights"]), np.array(g["seller_weights"])) for g in prim["A"]]
same_pairs = all(
    np.allclose(g["buyer_weights"], prim["A"][i]["buyer_weights"]) for k in prim for i, g in enumerate(prim[k])
)
print("primary arms share identical weight pairs:", same_pairs)

print("\n# 1. Efficiency: logged (v in {0,1} denominator) vs feasible-box denominator")
for k, gs in prim.items():
    logged = np.mean([g["pareto_efficiency"] for g in gs])
    feas = np.mean([
        (g["buyer_utility"] + g["seller_utility"])
        / feasible_max_joint(np.array(g["buyer_weights"]), np.array(g["seller_weights"]))
        for g in gs
    ])
    sh = np.array([g["buyer_surplus_share"] for g in gs]) * 100
    print(f"{k:10s} share {sh.mean():5.1f} sd {sh.std(ddof=1):4.1f} | eff logged {logged * 100:5.1f}  feasible {feas * 100:5.1f}")

print("\n# 2. Protocols on the LOGGED 200 pairs (feasible denominator)")
conv, ni_sh, ni_ef, ex_sh, ex_ef, co_sh, co_ef = 0, [], [], [], [], [], []
for wb, ws in pairs:
    mj = feasible_max_joint(wb, ws)
    v, ok = nash_as_implemented(wb, ws)
    conv += ok
    ua, us = util(v, wb, BUY), util(v, ws, SELL)
    ni_sh.append(ua / (ua + us)); ni_ef.append((ua + us) / mj)
    ua, us = nash_exact(wb, ws)
    ex_sh.append(ua / (ua + us)); ex_ef.append((ua + us) / mj)
    ua, us = coop(wb, ws)
    co_sh.append(ua / (ua + us)); co_ef.append((ua + us) / mj)
print(f"Nash as implemented converged in {conv}/200")
summ("Nash as implemented", ni_sh, ni_ef)
summ("Nash exact", ex_sh, ex_ef)
summ("CoopBlend", co_sh, co_ef)

print("\n# 3. Oracle target executed verbatim (true weights)")
for a in (0.55, 0.80):
    sh, ef = [], []
    for wb, ws in pairs:
        ua, us = oracle_target(wb, ws, a)
        sh.append(ua / (ua + us)); ef.append((ua + us) / feasible_max_joint(wb, ws))
    summ(f"Oracle target a={a}", sh, ef)

print("\n# 4. Cross-model logs: are the weight pairs identical across sellers?")
cm = {}
for f in sorted((RES / "crossmodel").glob("*.json")):
    gs = json.load(open(f))["results"]
    gs = gs[list(gs)[0]]
    cm[f.stem] = gs
ref = list(cm.values())[0]
for name, gs in cm.items():
    same_cm = all(np.allclose(g["buyer_weights"], ref[i]["buyer_weights"]) and
                  np.allclose(g["seller_weights"], ref[i]["seller_weights"]) for i, g in enumerate(gs))
    same_prim = all(np.allclose(g["buyer_weights"], prim["A"][i]["buyer_weights"]) for i, g in enumerate(gs))
    sh = np.array([g["buyer_surplus_share"] for g in gs]) * 100
    se = sh.std(ddof=1) / np.sqrt(len(sh))
    print(f"{name:40s} n={len(gs)} same-as-first-file {same_cm} same-as-primary[:n] {same_prim} "
          f"share {sh.mean():.1f} SE {se:.2f} z(vs50) {(sh.mean() - 50) / se:+.2f}")

print("\n# 5. Live LLMIO: shares on TRUE weights of the protocol's proposal")
for f in sorted((RES / "llmio_middleman").glob("*.json")):
    gs = json.load(open(f))["games"]
    sh, ef, logged = [], [], []
    for g in gs:
        wb, ws, v = np.array(g["buyer_true"]), np.array(g["seller_true"]), np.array(g["proposal"])
        ua, us = util(v, wb, BUY), util(v, ws, SELL)
        sh.append(ua / (ua + us)); ef.append((ua + us) / feasible_max_joint(wb, ws))
        logged.append(g["share"])
    dev = np.abs(np.array(sh) - 0.5) * 100
    print(f"{f.name[:60]}")
    summ("  logged share (reported weights)", logged)
    summ("  true-weight share", sh, ef)
    print(f"  mean |dev from 50| {dev.mean():.2f}pp  max {dev.max():.2f}pp")
    ex_sh, ex_ef = [], []
    for g in gs:
        wb, ws = np.array(g["buyer_true"]), np.array(g["seller_true"])
        xb, xs = np.array(g["buyer_xlat"]), np.array(g["seller_xlat"])
        v = exact_nash_proposal(xb, xs)
        ua, us = util(v, wb, BUY), util(v, ws, SELL)
        ex_sh.append(ua / (ua + us)); ex_ef.append((ua + us) / feasible_max_joint(wb, ws))
    summ("  exact Nash on translated weights", ex_sh, ex_ef)
    ex_sh, ex_ef = [], []
    for g in gs:
        wb, ws = np.array(g["buyer_true"]), np.array(g["seller_true"])
        ua, us = nash_exact(wb, ws)
        ex_sh.append(ua / (ua + us)); ex_ef.append((ua + us) / feasible_max_joint(wb, ws))
    summ("  exact Nash on true weights", ex_sh, ex_ef)

print("\n# 6. Opus sigma ratio 4.5/4.9 =", round(4.5 / 4.9, 3))
