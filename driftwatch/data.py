"""Synthetic online-order data, planted drifts, and CSV input/output.

A "table" in this project is a plain dict: column name -> 1-D numpy array.
Numeric columns are float arrays with NaN for missing values.
Categorical columns are object arrays of str with "" for missing values.
"""

from __future__ import annotations

import csv
import math

import numpy as np

NUMERIC = ["order_value", "items", "discount_pct", "customer_age",
           "account_age_days", "delivery_km", "hour"]
CATEGORICAL = ["payment_method", "device", "region"]
COLUMNS = NUMERIC + CATEGORICAL

# Hard limits a valid value must respect (a "schema"). Anything outside is a
# data-quality error, not drift.
SCHEMA_BOUNDS = {
    "order_value": (0.0, 100000.0),
    "items": (1.0, 100.0),
    "discount_pct": (0.0, 100.0),
    "customer_age": (16.0, 110.0),
    "account_age_days": (0.0, 20000.0),
    "delivery_km": (0.0, 500.0),
    "hour": (0.0, 23.0),
}

PAYMENT = (["card", "ewallet", "bank_transfer", "cod"], [0.45, 0.30, 0.15, 0.10])
DEVICE = (["mobile", "desktop", "tablet"], [0.68, 0.27, 0.05])
REGION = (["central", "north", "south", "east", "borneo"], [0.40, 0.20, 0.18, 0.10, 0.12])
DISCOUNTS = ([5, 10, 15, 20, 25, 30, 40, 50], [0.22, 0.25, 0.14, 0.14, 0.08, 0.08, 0.05, 0.04])
BASE_MISSING = {"customer_age": 0.010, "delivery_km": 0.005}

# The kinds of planted drift used on the dev set, with three magnitudes each
# (small, medium, large) and the columns each one can be applied to.
DRIFT_TYPES = {
    "mean_shift": {"magnitudes": [0.10, 0.25, 0.50],
                   "columns": ["order_value", "customer_age", "account_age_days", "delivery_km"]},
    "scale_change": {"magnitudes": [0.15, 0.30, 0.60],
                     "columns": ["order_value", "customer_age", "delivery_km"]},
    "missing_spike": {"magnitudes": [0.03, 0.08, 0.25],
                      "columns": ["customer_age", "delivery_km", "order_value", "region", "device"]},
    "unit_error": {"magnitudes": [0.005, 0.02, 0.10],
                   "columns": ["order_value", "delivery_km"]},
    "category_shift": {"magnitudes": [0.03, 0.08, 0.20],
                       "columns": ["payment_method", "device", "region"]},
    "new_category": {"magnitudes": [0.01, 0.03, 0.10],
                     "columns": ["payment_method", "region"]},
}
MAGNITUDE_NAMES = ["small", "medium", "large"]


def _choice(rng, options, n):
    values, probs = options
    p = np.asarray(probs, dtype=float)
    return np.asarray(values, dtype=object)[rng.choice(len(values), size=n, p=p / p.sum())]


def _orders(rng, n, weekend_share, value_shift=0.0, mobile_extra=0.0):
    """Draw n orders. weekend_share is the share of rows from weekend days."""
    weekend = rng.random(n) < weekend_share
    items = 1 + rng.poisson(1.3, n)
    log_mu = 3.3 + 0.18 * items + 0.06 * weekend + value_shift
    order_value = np.round(np.exp(rng.normal(log_mu, 0.55)), 2)

    discount = np.zeros(n)
    has_disc = rng.random(n) < 0.40
    disc_vals, disc_p = DISCOUNTS
    discount[has_disc] = np.asarray(disc_vals, float)[
        rng.choice(len(disc_vals), size=int(has_disc.sum()), p=np.asarray(disc_p) / sum(disc_p))]

    age = np.clip(np.round(rng.normal(36, 11, n)), 18, 85)
    account = np.minimum(np.floor(rng.gamma(0.8, 400.0, n)), 4000)
    km = np.round(rng.gamma(2.0, 6.0, n), 1)

    u = rng.random(n)
    lunch = rng.normal(12.5, 1.5, n)
    evening = rng.normal(20.5 + 0.5 * weekend, 2.0, n)
    anytime = rng.uniform(0, 24, n)
    hour = np.where(u < 0.30, lunch, np.where(u < 0.80, evening, anytime))
    hour = np.floor(hour) % 24

    dev_vals, dev_p = DEVICE
    device = np.empty(n, dtype=object)
    p_weekday = np.asarray(dev_p, float)
    p_weekend = p_weekday + np.array([0.06, -0.05, -0.01])
    for mask, p in ((~weekend, p_weekday), (weekend, p_weekend)):
        k = int(mask.sum())
        if k:
            q = p.copy()
            q[0] += mobile_extra
            q[1] -= mobile_extra
            device[mask] = np.asarray(dev_vals, dtype=object)[rng.choice(3, size=k, p=q / q.sum())]

    table = {
        "order_value": order_value.astype(float),
        "items": items.astype(float),
        "discount_pct": discount,
        "customer_age": age.astype(float),
        "account_age_days": account.astype(float),
        "delivery_km": km.astype(float),
        "hour": hour.astype(float),
        "payment_method": _choice(rng, PAYMENT, n),
        "device": device,
        "region": _choice(rng, REGION, n),
    }
    for col, rate in BASE_MISSING.items():
        miss = rng.random(n) < rate
        table[col][miss] = np.nan
    return table


def generate_reference(n=10000, seed=7):
    """Reference (training-time) data: a mix of weekday and weekend orders."""
    rng = np.random.default_rng(seed)
    return _orders(rng, n, weekend_share=2 / 7)


def generate_clean_batch(rng, n, day_type):
    """A batch with no planted drift: one weekday or weekend day of orders.

    Clean batches still differ from the reference in harmless ways: a weekend
    day has higher order values and more mobile orders than the weekly mix,
    and every day has a little random wobble.
    """
    weekend_share = 1.0 if day_type == "weekend" else 0.0
    wobble = float(rng.normal(0, 0.02))
    mobile_extra = float(rng.normal(0, 0.01))
    return _orders(rng, n, weekend_share, value_shift=wobble, mobile_extra=mobile_extra)


def _is_cat(col):
    return col in CATEGORICAL


def apply_drift(table, kind, column, magnitude, rng):
    """Return a copy of table with one planted drift of the given kind."""
    t = {k: v.copy() for k, v in table.items()}
    x = t[column]
    n = len(x)
    if kind == "mean_shift":
        sd = float(np.nanstd(x))
        y = x + magnitude * sd
        if column in ("customer_age", "account_age_days"):
            y = np.round(y)
        elif column == "delivery_km":
            y = np.round(y, 1)
        else:
            y = np.round(y, 2)
        t[column] = y
    elif kind == "scale_change":
        med = float(np.nanmedian(x))
        y = med + (x - med) * (1 + magnitude)
        lo, hi = SCHEMA_BOUNDS[column]
        y = np.clip(y, lo if column != "order_value" else 0.5, hi)
        t[column] = np.round(y, 0 if column == "customer_age" else (1 if column == "delivery_km" else 2))
    elif kind == "missing_spike":
        miss = rng.random(n) < magnitude
        if _is_cat(column):
            x[miss] = ""
        else:
            x[miss] = np.nan
    elif kind == "unit_error":
        hit = rng.random(n) < magnitude
        factor = 100.0 if column == "order_value" else 1000.0  # cents, metres
        x[hit] = np.round(x[hit] * factor, 2)
    elif kind == "category_shift":
        target = {"payment_method": "cod", "device": "tablet", "region": "east"}[column]
        hit = rng.random(n) < magnitude
        x[hit] = target
    elif kind == "new_category":
        new = {"payment_method": "crypto", "region": "overseas"}[column]
        hit = rng.random(n) < magnitude
        x[hit] = new
    else:
        raise ValueError(f"unknown drift kind: {kind}")
    return t


def n_rows(table):
    return len(next(iter(table.values())))


def _fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if float(v).is_integer():
        return str(int(v))
    return repr(round(float(v), 6))


def write_csv(table, path, columns=None):
    columns = columns or list(table.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for i in range(n_rows(table)):
            w.writerow([_fmt(table[c][i]) for c in columns])


def _to_float(s):
    s = s.strip()
    if s == "" or s.lower() in ("na", "nan", "null", "none"):
        return math.nan
    return float(s)


def read_csv(path, numeric=None):
    """Read a CSV into a table.

    numeric: optional list of column names to treat as numbers. Without it, a
    column is numeric when every non-empty value parses as a number.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    header = [h.strip() for h in rows[0]]
    body = [r + [""] * (len(header) - len(r)) for r in rows[1:]]
    table = {}
    for j, col in enumerate(header):
        raw = [r[j].strip() for r in body]
        if numeric is not None:
            is_num = col in numeric
        else:
            is_num = True
            for s in raw:
                if s == "" or s.lower() in ("na", "nan", "null", "none"):
                    continue
                try:
                    float(s)
                except ValueError:
                    is_num = False
                    break
        if is_num:
            vals = []
            for s in raw:
                try:
                    vals.append(_to_float(s))
                except ValueError:
                    vals.append(math.nan)  # a non-number in a numeric column counts as missing
            table[col] = np.asarray(vals, dtype=float)
        else:
            table[col] = np.asarray(raw, dtype=object)
    return table
