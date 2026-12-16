"""Small, dependency-light statistics used by the monitor (NumPy only)."""
from __future__ import annotations

import math

import numpy as np

from .config import PSI_EPS


def psi(ref_shares, cur_shares, eps: float = PSI_EPS) -> float:
    """Population Stability Index between two share vectors over the same bins.

    PSI = sum((cur - ref) * ln(cur / ref)). 0 means identical; a common rule of
    thumb reads < 0.1 as stable, 0.1-0.25 as moderate and > 0.25 as a big shift.
    """
    r = np.clip(np.asarray(ref_shares, dtype=float), eps, None)
    c = np.clip(np.asarray(cur_shares, dtype=float), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def kolmogorov_sf(lam: float) -> float:
    """P(K > lam) for the Kolmogorov distribution (asymptotic series)."""
    if lam <= 0:
        return 1.0
    if lam < 0.2:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = 2.0 * (-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-12:
            break
    return float(min(1.0, max(0.0, total)))


def ks_2samp(ref_sorted, cur) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic D and asymptotic p-value.

    ref_sorted must be sorted ascending. Uses Stephens' small-sample
    correction: lam = (sqrt(ne) + 0.12 + 0.11 / sqrt(ne)) * D.
    """
    a = np.asarray(ref_sorted, dtype=float)
    b = np.sort(np.asarray(cur, dtype=float))
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0, 1.0
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / n
    cdf_b = np.searchsorted(b, allv, side="right") / m
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    ne = n * m / (n + m)
    sq = math.sqrt(ne)
    p = kolmogorov_sf((sq + 0.12 + 0.11 / sq) * d)
    return d, p


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
