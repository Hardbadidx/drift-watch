"""The statistics behind each check. Each function is small and pure so it
can be tested on its own and mirrored exactly in the browser (docs/drift.js)."""

from __future__ import annotations

import math

import numpy as np

from .profile import EPS


def psi(ref_shares, batch_shares, eps=EPS):
    """Population Stability Index: sum over bins of (b - r) * ln(b / r)."""
    r = np.maximum(np.asarray(ref_shares, float), eps)
    b = np.maximum(np.asarray(batch_shares, float), eps)
    return float(np.sum((b - r) * np.log(b / r)))


def kolmogorov_p(d, n, m):
    """Asymptotic p-value of the two-sample Kolmogorov-Smirnov statistic d
    (Numerical Recipes form with a small-sample correction)."""
    if n == 0 or m == 0:
        return 1.0
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 0.2:
        return 1.0
    total, sign = 0.0, 1.0
    for k in range(1, 101):
        term = sign * math.exp(-2.0 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-12:
            break
        sign = -sign
    return min(1.0, max(0.0, 2.0 * total))


def ks_2samp(ref_sorted, batch):
    """Two-sample KS statistic D and p-value. ref_sorted must be sorted."""
    a = np.asarray(ref_sorted, float)
    b = np.sort(np.asarray(batch, float))
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0, 1.0
    pts = np.concatenate([a, b])
    fa = np.searchsorted(a, pts, side="right") / n
    fb = np.searchsorted(b, pts, side="right") / m
    d = float(np.max(np.abs(fa - fb)))
    return d, kolmogorov_p(d, n, m)


def missing_z(ref_rate, batch_rate, n):
    """How many standard errors the batch missing rate is above the reference."""
    if n == 0:
        return 0.0
    p = min(max(ref_rate, 0.001), 0.999)
    return (batch_rate - ref_rate) / math.sqrt(p * (1 - p) / n)


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))
