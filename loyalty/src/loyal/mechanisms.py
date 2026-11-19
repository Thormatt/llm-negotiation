"""Allocation rules for the five-issue contract, in buyer-oriented terms.

An allocation x in [0, 1]^5 gives the buyer fraction x_k of issue k's range: the
buyer's oriented value is LO + (HI - LO) * x_k and the seller's is
LO + (HI - LO) * (1 - x_k). Utilities are linear in those values.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

LO, HI = 0.05, 0.95
SPAN = HI - LO
REPORT_FLOOR = 1e-4


def utilities(
    x: np.ndarray, wb: np.ndarray, ws: np.ndarray, lo: float = LO, hi: float = HI
) -> tuple[float, float]:
    span = hi - lo
    ub = float(np.dot(wb, lo + span * x))
    us = float(np.dot(ws, lo + span * (1.0 - x)))
    return ub, us


def max_joint(wb: np.ndarray, ws: np.ndarray) -> float:
    """Largest joint utility attainable in the box (each issue to whoever weights it more)."""
    return float(np.sum(HI * np.maximum(wb, ws) + LO * np.minimum(wb, ws)))


def nash_product(x: np.ndarray, rb: np.ndarray, rs: np.ndarray) -> float:
    ub, us = utilities(x, rb, rs)
    return ub * us


def normalize_report(r: np.ndarray) -> np.ndarray:
    """Floor and renormalize a reported weight vector so ratios stay finite."""
    r = np.clip(np.asarray(r, dtype=float), 0.0, None)
    if r.sum() <= 0:
        r = np.ones_like(r)
    r = r / r.sum()
    r = np.maximum(r, REPORT_FLOOR)
    return r / r.sum()


def nash(rb: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Exact Nash bargaining solution for reported weights (disagreement point 0).

    With linear utilities the Pareto frontier follows the order of rb/rs: the buyer
    receives the issues it values most relative to the seller, and at most one
    issue is split. We walk that order and solve the one-dimensional problem on
    each issue in closed form.
    """
    rb, rs = normalize_report(rb), normalize_report(rs)
    order = np.argsort(-(rb / rs), kind="stable")
    best_val, best_x = -np.inf, None
    for j in range(len(order)):
        x = np.zeros_like(rb)
        x[order[:j]] = 1.0
        ub0, us0 = utilities(x, rb, rs)  # issue order[j] fully to the seller
        k = order[j]
        p, q = rb[k] * SPAN, rs[k] * SPAN
        t = (p * us0 - q * ub0) / (2 * p * q)
        t = float(np.clip(t, 0.0, 1.0))
        x[k] = t
        val = nash_product(x, rb, rs)
        if val > best_val:
            best_val, best_x = val, x.copy()
    return best_x


def nash_batch(rb: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Vectorized nash() for many buyer reports (N, k) against one seller report (k,)."""
    rb = np.atleast_2d(rb)
    rb = np.maximum(rb / rb.sum(axis=1, keepdims=True), REPORT_FLOOR)
    rb = rb / rb.sum(axis=1, keepdims=True)
    rs = normalize_report(rs)
    n, k = rb.shape
    order = np.argsort(-(rb / rs), axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    rows = np.arange(n)
    best_val = np.full(n, -np.inf)
    best_x = np.zeros_like(rb)
    for j in range(k):
        x = (rank < j).astype(float)
        ub0 = (rb * (LO + SPAN * x)).sum(axis=1)
        us0 = (rs * (LO + SPAN * (1.0 - x))).sum(axis=1)
        kk = order[:, j]
        p, q = rb[rows, kk] * SPAN, rs[kk] * SPAN
        t = np.clip((p * us0 - q * ub0) / (2 * p * q), 0.0, 1.0)
        x[rows, kk] = t
        ub = (rb * (LO + SPAN * x)).sum(axis=1)
        us = (rs * (LO + SPAN * (1.0 - x))).sum(axis=1)
        val = ub * us
        better = val > best_val
        best_val = np.where(better, val, best_val)
        best_x[better] = x[better]
    return best_x


def coop(rb: np.ndarray, rs: np.ndarray, clip: bool = True) -> np.ndarray:
    """Proportional split: buyer-oriented value w_b / (w_b + w_s) on each issue."""
    rb, rs = normalize_report(rb), normalize_report(rs)
    value = rb / (rb + rs)
    if not clip:
        return value  # interpreted on [0, 1] by the caller
    value = np.clip(value, LO, HI)
    return (value - LO) / SPAN


def best_response(
    wb_true: np.ndarray,
    rs_report: np.ndarray,
    *,
    rule=nash,
    seed: int = 0,
    n_candidates: int = 20000,
    n_refine: int = 5,
) -> tuple[np.ndarray, float]:
    """Approximate the buyer's best misreport against a fixed seller report.

    Searches random reports (several concentrations, plus the truth) and refines
    the best few with Nelder-Mead on softmax logits. Returns (report, buyer's true
    utility). A lower bound on the true optimum.
    """
    return best_response_blind(wb_true, np.atleast_2d(rs_report), rule=rule, seed=seed,
                               n_candidates=n_candidates, n_refine=n_refine)


def buyer_true_utility_batch(reports: np.ndarray, wb_true: np.ndarray,
                             rs_reports: np.ndarray) -> np.ndarray:
    """Mean true buyer utility of each candidate report over a set of seller reports."""
    total = np.zeros(len(reports))
    for rs in rs_reports:
        x = nash_batch(reports, rs)
        total += (wb_true * (LO + SPAN * x)).sum(axis=1)
    return total / len(rs_reports)


def best_response_blind(
    wb_true: np.ndarray,
    rs_reports: np.ndarray,
    *,
    rule=nash,
    seed: int = 0,
    n_candidates: int = 20000,
    n_refine: int = 5,
) -> tuple[np.ndarray, float]:
    """Best single report against a set of seller reports (mean true utility).

    With one seller report this is the full-information best response. Searches random
    reports (several concentrations, plus the truth) and refines the best few with
    Nelder-Mead on softmax logits. Returns (report, buyer's mean true utility), a lower
    bound on the true optimum. Only the Nash rule is vectorized.
    """
    if rule is not nash:
        raise NotImplementedError("best response is implemented for the Nash rule")
    rng = np.random.default_rng(seed)
    n = len(wb_true)
    alphas = [0.2, 0.5, 1.0, 3.0]
    per = n_candidates // len(alphas)
    cands = np.vstack([wb_true[None, :]] + [rng.dirichlet(np.full(n, a), size=per)
                                           for a in alphas])
    scores = buyer_true_utility_batch(cands, wb_true, rs_reports)

    def value(r: np.ndarray) -> float:
        return float(buyer_true_utility_batch(r[None, :], wb_true, rs_reports)[0])

    top = np.argsort(-scores)[:n_refine]
    best_val, best_r = float(scores[top[0]]), normalize_report(cands[top[0]])
    for i in top:
        start = np.log(normalize_report(cands[i]))

        def neg(z: np.ndarray) -> float:
            r = np.exp(z - z.max())
            return -value(r / r.sum())

        res = minimize(neg, start, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-6})
        r = np.exp(res.x - res.x.max())
        r = normalize_report(r / r.sum())
        v = value(r)
        if v > best_val:
            best_val, best_r = v, r
    return best_r, best_val
