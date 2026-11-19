"""Plain-language descriptions of a principal's priorities, and the ideal translator.

Issues always appear in the same order, so the only information about a weight is
its intensity phrase. The ideal translator returns the posterior mean of the weight
vector given those phrases, under the Dirichlet(1) prior the principals are drawn from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Issue:
    key: str
    label: str
    buyer_wants: str
    seller_wants: str


ISSUES: tuple[Issue, ...] = (
    Issue("price", "Price", "a low price", "a high price"),
    Issue("contract_length", "Contract length", "a long contract", "a short contract"),
    Issue("payment_terms", "Payment terms", "slow payment terms (paying later)",
          "fast payment terms (getting paid sooner)"),
    Issue("service_level", "Service level", "a high service-level commitment",
          "a low service-level commitment"),
    Issue("data_rights", "Data rights", "the client owning the data",
          "the vendor owning the data"),
)
ISSUE_KEYS = tuple(issue.key for issue in ISSUES)

# Lower edges of each intensity band, highest first.
BUCKET_EDGES = (0.40, 0.25, 0.15, 0.07, 0.0)
PHRASES = (
    "This is by far the most important thing to them.",
    "This matters a great deal to them.",
    "This matters a fair amount to them.",
    "This is a minor concern for them.",
    "This barely matters to them.",
)


def bucket(w: float) -> int:
    for i, edge in enumerate(BUCKET_EDGES):
        if w >= edge:
            return i
    return len(BUCKET_EDGES) - 1


def signature(weights: np.ndarray) -> tuple[int, ...]:
    return tuple(bucket(float(w)) for w in weights)


def describe(weights: np.ndarray, role: str) -> str:
    if role not in ("buyer", "seller"):
        raise ValueError(role)
    lines = []
    for issue, w in zip(ISSUES, weights, strict=True):
        wants = issue.buyer_wants if role == "buyer" else issue.seller_wants
        lines.append(f"- {issue.label}: they want {wants}. {PHRASES[bucket(float(w))]}")
    return "\n".join(lines)


class IdealTranslator:
    """Posterior mean of the weights given the five intensity phrases."""

    def __init__(self, n_samples: int = 4_000_000, seed: int = 0, dim: int = 5) -> None:
        rng = np.random.default_rng(seed)
        samples = rng.dirichlet(np.ones(dim), size=n_samples)
        codes = np.searchsorted(-np.array(BUCKET_EDGES[:-1]), -samples, side="right")
        # searchsorted on negated edges gives the band index (0 = top band)
        keys = codes @ (len(BUCKET_EDGES) ** np.arange(dim))
        order = np.argsort(keys, kind="stable")
        keys_sorted = keys[order]
        uniq, starts, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
        sums = np.add.reduceat(samples[order], starts, axis=0)
        self._means = {int(k): s / c for k, s, c in zip(uniq, sums, counts, strict=True)}
        self._counts = {int(k): int(c) for k, c in zip(uniq, counts, strict=True)}
        marg = [samples[codes[:, 0] == b, 0].mean() for b in range(len(BUCKET_EDGES))]
        self._marginal = np.array(marg)
        self._dim = dim

    def _key(self, sig: tuple[int, ...]) -> int:
        return int(np.dot(sig, len(BUCKET_EDGES) ** np.arange(self._dim)))

    def __call__(self, weights: np.ndarray) -> np.ndarray:
        sig = signature(weights)
        key = self._key(sig)
        if self._counts.get(key, 0) >= 50:
            est = self._means[key]
        else:
            est = self._marginal[list(sig)]
        return est / est.sum()
