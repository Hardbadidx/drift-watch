"""Synthetic online-shop checkout data with planted, labelled problems.

Each row is one checkout session: customer age, monthly income, credit score,
basket value, minutes on site, items in cart, device, marketing channel and
country. Clean batches vary a little from day to day (as real data does);
drifted batches have exactly one planted problem on one column, recorded in
the label so detection can be scored.
"""
from __future__ import annotations

import numpy as np

NUMERIC = ["age", "income", "credit_score", "txn_amount", "session_minutes", "items_in_cart"]
CATEGORICAL = ["device", "channel", "country"]
COLUMNS = NUMERIC + CATEGORICAL

# Declared valid ranges (also in data/schema.json). None = learn from reference.
SCHEMA = {
    "age": {"type": "numeric", "min": 18, "max": 100},
    "income": {"type": "numeric", "min": 0},
    "credit_score": {"type": "numeric", "min": 300, "max": 850},
    "txn_amount": {"type": "numeric", "min": 0},
    "session_minutes": {"type": "numeric", "min": 0, "max": 1440},
    "items_in_cart": {"type": "numeric", "min": 0, "max": 200},
    "device": {"type": "categorical"},
    "channel": {"type": "categorical"},
    "country": {"type": "categorical"},
}

DEFAULT_POP = {
    "age_shape": 4.0, "age_scale": 4.5,
    "income_log_mean": 8.3, "income_log_sd": 0.5,
    "credit_mean": 680.0, "credit_sd": 60.0,
    "txn_log_base": 4.0, "txn_income_beta": 0.7, "txn_log_sd": 0.55,
    "session_shape": 2.0, "session_scale": 6.0,
    "items_base": 1.0, "items_per_minute": 1 / 8,
    "device": {"mobile": 0.62, "desktop": 0.30, "tablet": 0.08},
    "channel": {"organic": 0.35, "paid_search": 0.25, "social": 0.20, "email": 0.12, "referral": 0.08},
    "country": {"MY": 0.40, "SG": 0.20, "IN": 0.15, "DE": 0.13, "UK": 0.12},
    "missing": {"income": 0.02, "credit_score": 0.01, "channel": 0.01},
}


def _dirichlet(rng, probs: dict, concentration: float) -> dict:
    keys = list(probs)
    g = rng.gamma(np.array([probs[k] for k in keys]) * concentration, 1.0)
    g = g / g.sum()
    return dict(zip(keys, g))


def jitter_pop(rng, pop: dict, strength: float = 1.0) -> dict:
    """Day-to-day natural variation of a clean batch (small, realistic)."""
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in pop.items()}
    s = strength
    p["age_scale"] *= 1 + rng.normal(0, 0.02 * s)
    p["income_log_mean"] += rng.normal(0, 0.02 * s)
    p["credit_mean"] += rng.normal(0, 2.0 * s)
    p["txn_log_base"] += rng.normal(0, 0.03 * s)
    p["session_scale"] *= 1 + rng.normal(0, 0.03 * s)
    for c in CATEGORICAL:
        p[c] = _dirichlet(rng, p[c], 600 / max(s, 1e-6))
    p["missing"] = {k: v * rng.uniform(1 - 0.3 * s, 1 + 0.3 * s) for k, v in p["missing"].items()}
    return p


def sample(rng, n: int, pop: dict = DEFAULT_POP) -> dict:
    """Draw n rows. Returns {column: numpy array} (numeric NaN = missing; '' = missing)."""
    age = np.clip(np.round(18 + rng.gamma(pop["age_shape"], pop["age_scale"], n)), 18, 95)
    income = np.round(np.exp(rng.normal(pop["income_log_mean"], pop["income_log_sd"], n)), 2)
    credit = np.round(np.clip(rng.normal(pop["credit_mean"], pop["credit_sd"], n), 300, 850))
    log_txn = (pop["txn_log_base"] + pop["txn_income_beta"] * (np.log(income) - 8.3)
               + rng.normal(0, pop["txn_log_sd"], n))
    txn = np.round(np.exp(log_txn), 2)
    session = np.round(rng.gamma(pop["session_shape"], pop["session_scale"], n), 1)
    items = np.minimum(rng.poisson(pop["items_base"] + pop["items_per_minute"] * session), 200).astype(float)
    t = {
        "age": age, "income": income, "credit_score": credit, "txn_amount": txn,
        "session_minutes": session, "items_in_cart": items,
    }
    for c in CATEGORICAL:
        keys = list(pop[c])
        pr = np.array([pop[c][k] for k in keys])
        t[c] = np.array(keys, dtype=object)[rng.choice(len(keys), size=n, p=pr / pr.sum())]
    for col, rate in pop["missing"].items():
        mask = rng.random(n) < rate
        if col in CATEGORICAL:
            t[col] = t[col].copy()
            t[col][mask] = ""
        else:
            t[col] = t[col].copy()
            t[col][mask] = np.nan
    return t


def to_strings(t: dict) -> dict[str, list[str]]:
    """Format arrays like a CSV export would (integers without '.0')."""
    out = {}
    for c in COLUMNS:
        v = t[c]
        if c in CATEGORICAL:
            out[c] = [str(x) for x in v]
        else:
            col = []
            for x in v:
                if isinstance(x, str):
                    col.append(x)
                elif np.isnan(x):
                    col.append("")
                elif float(x).is_integer():
                    col.append(str(int(x)))
                else:
                    col.append(f"{x:.2f}".rstrip("0").rstrip("."))
            out[c] = col
    return out


# ------------------------------------------------------------ planted drifts
# Severity levels used on the dev set
DEV_SEVERITY = {
    "mean_shift": {"mild": 0.35, "strong": 0.8},        # shift in reference standard deviations
    "scale_change": {"mild": 1.4, "strong": 2.0},       # spread multiplied around the mean
    "category_mix": {"mild": 0.12, "strong": 0.30},     # share moved away from the top category
    "missing_spike": {"mild": 0.06, "strong": 0.25},    # extra share of blank values
    "out_of_range": {"mild": 0.015, "strong": 0.06},    # share of impossible values
    "new_category": {"mild": 0.02, "strong": 0.08},     # share of an unseen label
}
NUMERIC_TYPES = {"mean_shift", "scale_change", "out_of_range"}
CATEGORICAL_TYPES = {"category_mix", "new_category"}
ANY_TYPES = {"missing_spike"}

NEW_LABELS = {"device": "smart_tv", "channel": "affiliate", "country": "ID"}
IMPOSSIBLE = {
    "age": [0, 150], "income": [-1500.0, -1.0], "credit_score": [0, 999],
    "txn_amount": [-25.0, -0.01], "session_minutes": [-1.0, 2000.0], "items_in_cart": [-3, 500],
}
REF_STATS = {}  # filled lazily: reference mean/std per numeric column


def ref_stats(pop: dict = DEFAULT_POP, seed: int = 12345) -> dict:
    key = id(pop)
    if key not in REF_STATS:
        t = sample(np.random.default_rng(seed), 20000, pop)
        REF_STATS[key] = {c: (float(np.nanmean(t[c])), float(np.nanstd(t[c]))) for c in NUMERIC}
    return REF_STATS[key]


def apply_drift(rng, t: dict, kind: str, column: str, level: float, pop: dict = DEFAULT_POP) -> dict:
    """Plant one problem of a given kind and strength on one column (in place)."""
    n = len(t[column])
    if kind == "mean_shift":
        mu, sd = ref_stats(pop)[column]
        x = t[column] + level * sd
        t[column] = np.round(x) if column in ("age", "credit_score", "items_in_cart") else np.round(x, 2)
    elif kind == "scale_change":
        x = t[column]
        m = np.nanmean(x)
        y = m + (x - m) * level
        t[column] = np.round(y) if column in ("age", "credit_score", "items_in_cart") else np.round(y, 2)
    elif kind == "out_of_range":
        idx = rng.choice(n, size=max(1, int(round(level * n))), replace=False)
        x = t[column].copy()
        lo, hi = IMPOSSIBLE[column]
        x[idx] = rng.choice([lo, hi], size=len(idx))
        t[column] = x
    elif kind == "missing_spike":
        mask = rng.random(n) < level
        x = t[column].copy()
        x[mask] = "" if column in CATEGORICAL else np.nan
        t[column] = x
    elif kind == "category_mix":
        x = t[column].copy()
        present = x[x != ""]
        top = max(set(present), key=lambda c: (present == c).sum())
        others = [c for c in pop[column] if c != top]
        idx = np.where(x == top)[0]
        k = min(len(idx), int(round(level * n)))
        chosen = rng.choice(idx, size=k, replace=False)
        x[chosen] = np.array(others, dtype=object)[rng.integers(0, len(others), size=k)]
        t[column] = x
    elif kind == "new_category":
        x = t[column].copy()
        k = max(1, int(round(level * n)))
        idx = rng.choice(n, size=k, replace=False)
        x[idx] = NEW_LABELS[column]
        t[column] = x
    else:
        raise ValueError(f"unknown drift kind {kind}")
    return t


def columns_for(kind: str) -> list[str]:
    if kind in NUMERIC_TYPES:
        return NUMERIC
    if kind in CATEGORICAL_TYPES:
        return CATEGORICAL
    return COLUMNS


def reference(seed: int = 2024, n: int = 10000, pop: dict = DEFAULT_POP) -> dict[str, list[str]]:
    return to_strings(sample(np.random.default_rng(seed), n, pop))


def dev_batches(seed: int = 7, n_rows: int = 2000, n_clean: int = 80, per_cell: int = 10):
    """The dev set: n_clean clean batches and per_cell drifted batches for
    each (drift type, severity). Yields (label, table)."""
    rng = np.random.default_rng(seed)
    jobs = [("clean", None, None)] * n_clean
    for kind in DEV_SEVERITY:
        for sev in ("mild", "strong"):
            jobs += [(kind, sev, None)] * per_cell
    order = rng.permutation(len(jobs))
    for i, j in enumerate(order):
        kind, sev, _ = jobs[j]
        brng = np.random.default_rng([seed, int(i)])
        pop = jitter_pop(brng, DEFAULT_POP)
        t = sample(brng, n_rows, pop)
        label = {"batch": f"dev_{i:03d}", "kind": kind, "severity": sev, "column": None, "n_rows": n_rows}
        if kind != "clean":
            cols = columns_for(kind)
            col = cols[int(brng.integers(0, len(cols)))]
            apply_drift(brng, t, kind, col, DEV_SEVERITY[kind][sev])
            label["column"] = col
        yield label, to_strings(t)
