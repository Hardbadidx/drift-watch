"""Build a reference profile: everything the monitor needs to know about the
training-time data, stored as plain JSON so the raw data can stay private."""

from __future__ import annotations

import numpy as np

from .data import SCHEMA_BOUNDS

KS_SAMPLE_SIZE = 5000
N_BINS = 10
EPS = 1e-4  # floor for bin shares so PSI never divides by or takes log of 0


def _r(v):
    return round(float(v), 6)


def numeric_bins(edges, values):
    """Bin index for each value: 0..len(edges), using right-closed edges."""
    return np.searchsorted(np.asarray(edges, float), values, side="right")


def bin_shares(idx, n_bins):
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    total = counts.sum()
    if total == 0:
        return np.zeros(n_bins)
    return counts / total


def build_profile(table, schema_bounds=None, seed=0):
    """Summarise a reference table.

    schema_bounds: dict col -> (lo, hi) of hard valid limits. Defaults to the
    sample-data schema for the columns it knows; other columns get none.
    """
    if schema_bounds is None:
        schema_bounds = {c: b for c, b in SCHEMA_BOUNDS.items() if c in table}
    rng = np.random.default_rng(seed)
    cols = {}
    n = len(next(iter(table.values())))
    for col, x in table.items():
        if x.dtype.kind == "f":
            miss = np.isnan(x)
            v = x[~miss]
            if len(v) == 0:
                raise ValueError(f"column {col} has no values in the reference")
            edges = sorted({_r(e) for e in np.quantile(v, np.linspace(0.1, 0.9, N_BINS - 1))})
            props = bin_shares(numeric_bins(edges, v), len(edges) + 1)
            sample = v if len(v) <= KS_SAMPLE_SIZE else rng.choice(v, KS_SAMPLE_SIZE, replace=False)
            lo, hi = np.quantile(v, [0.001, 0.999])
            sb = schema_bounds.get(col)
            cols[col] = {
                "type": "numeric",
                "missing_rate": _r(miss.mean()),
                "edges": edges,
                "ref_shares": [_r(p) for p in props],
                "range": [_r(lo), _r(hi)],
                "schema": [float(sb[0]), float(sb[1])] if sb else None,
                "ks_sample": [_r(s) for s in np.sort(sample)],
                "mean": _r(v.mean()), "std": _r(v.std()),
                "p05": _r(np.quantile(v, 0.05)), "p50": _r(np.quantile(v, 0.5)),
                "p95": _r(np.quantile(v, 0.95)),
            }
        else:
            miss = x == ""
            v = x[~miss]
            cats, counts = np.unique(v.astype(str), return_counts=True)
            order = np.argsort(-counts, kind="stable")
            cats, counts = cats[order], counts[order]
            cols[col] = {
                "type": "categorical",
                "missing_rate": _r(miss.mean()),
                "categories": [str(c) for c in cats],
                "ref_shares": [_r(c / counts.sum()) for c in counts],
            }
    return {"version": 1, "n_rows": int(n), "columns": cols}
