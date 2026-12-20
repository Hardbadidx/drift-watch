"""Held-out set, written AFTER the rules were frozen (see FROZEN.txt).

Differences from dev, on purpose:
- a different customer population for the reference (older, richer, other country mix)
- smaller batches (500 rows) as well as 2,000-row batches
- 'busy day' clean batches with twice the natural day-to-day variation
- six problem types never seen on dev:
    unit_change       a money column suddenly in cents (x100)
    sentinel_missing  missing values written as a placeholder (0, -1 or 'unknown') instead of blank
    case_change       a category column changes letter case ('MY' -> 'my')
    gradual_shift     a very small mean shift (0.15 standard deviations)
    two_columns       a numeric shift and a category mix change at the same time
    correlation_break basket value no longer follows income (each column alone looks normal)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from driftwatch import data  # noqa: E402

HOLDOUT_POP = {k: (dict(v) if isinstance(v, dict) else v) for k, v in data.DEFAULT_POP.items()}
HOLDOUT_POP.update({
    "age_shape": 5.0, "age_scale": 4.8,
    "income_log_mean": 8.6, "income_log_sd": 0.45,
    "credit_mean": 700.0,
    "txn_log_base": 4.3,
    "session_scale": 5.0,
    "device": {"mobile": 0.55, "desktop": 0.38, "tablet": 0.07},
    "country": {"DE": 0.30, "UK": 0.25, "MY": 0.20, "SG": 0.15, "IN": 0.10},
    "missing": {"income": 0.03, "credit_score": 0.02, "channel": 0.005},
})

SENTINEL = {"age": -1, "income": 0, "credit_score": 0, "txn_amount": 0, "session_minutes": -1, "items_in_cart": -1,
            "device": "unknown", "channel": "unknown", "country": "unknown"}


def reference():
    return data.to_strings(data.sample(np.random.default_rng(5050), 8000, HOLDOUT_POP))


def _ref_sd(col):
    t = data.sample(np.random.default_rng(777), 20000, HOLDOUT_POP)
    return float(np.nanstd(t[col]))


def holdout_batches(seed: int = 2026):
    rng = np.random.default_rng(seed)
    jobs = []
    jobs += [("clean", None, 2000, 1.0)] * 30
    jobs += [("clean", None, 500, 1.0)] * 30
    jobs += [("clean", "busy_day", 2000, 2.0)] * 10
    for kind in data.DEV_SEVERITY:
        jobs += [(kind, "small_batch", 500, 1.0)] * 5
    for kind in ["unit_change", "sentinel_missing", "case_change", "gradual_shift", "two_columns", "correlation_break"]:
        jobs += [(kind, None, 2000, 1.0)] * 10
    order = rng.permutation(len(jobs))
    for i, j in enumerate(order):
        kind, note, n, strength = jobs[j]
        b = np.random.default_rng([seed, int(i)])
        pop = data.jitter_pop(b, HOLDOUT_POP, strength)
        t = data.sample(b, n, pop)
        lab = {"batch": f"holdout_{i:03d}", "kind": kind, "severity": note, "column": None, "columns": None, "n_rows": n}
        if kind in data.DEV_SEVERITY:
            cols = data.columns_for(kind)
            col = cols[int(b.integers(0, len(cols)))]
            sev = ["mild", "strong"][int(b.integers(0, 2))]
            lab["severity"] = f"small_batch/{sev}"
            if kind == "mean_shift":
                x = t[col] + data.DEV_SEVERITY[kind][sev] * _ref_sd(col)
                t[col] = np.round(x) if col in ("age", "credit_score", "items_in_cart") else np.round(x, 2)
            else:
                data.apply_drift(b, t, kind, col, data.DEV_SEVERITY[kind][sev], HOLDOUT_POP)
            lab["column"] = col
        elif kind == "unit_change":
            col = ["income", "txn_amount"][int(b.integers(0, 2))]
            t[col] = np.round(t[col] * 100, 2)
            lab["column"] = col
        elif kind == "sentinel_missing":
            col = data.COLUMNS[int(b.integers(0, len(data.COLUMNS)))]
            mask = b.random(n) < 0.15
            x = t[col].copy()
            x[mask] = SENTINEL[col]
            t[col] = x
            lab["column"] = col
        elif kind == "case_change":
            col = data.CATEGORICAL[int(b.integers(0, 3))]
            f = str.lower if col == "country" else str.upper
            t[col] = np.array([f(v) for v in t[col]], dtype=object)
            lab["column"] = col
        elif kind == "gradual_shift":
            col = data.NUMERIC[int(b.integers(0, len(data.NUMERIC)))]
            x = t[col] + 0.15 * _ref_sd(col)
            t[col] = np.round(x) if col in ("age", "credit_score", "items_in_cart") else np.round(x, 2)
            lab["column"] = col
        elif kind == "two_columns":
            num = data.NUMERIC[int(b.integers(0, len(data.NUMERIC)))]
            cat = data.CATEGORICAL[int(b.integers(0, 3))]
            x = t[num] + 0.5 * _ref_sd(num)
            t[num] = np.round(x) if num in ("age", "credit_score", "items_in_cart") else np.round(x, 2)
            data.apply_drift(b, t, "category_mix", cat, 0.2, HOLDOUT_POP)
            lab["column"] = num
            lab["columns"] = [num, cat]
        elif kind == "correlation_break":
            t["txn_amount"] = b.permutation(t["txn_amount"])
            lab["column"] = "txn_amount"
        yield lab, data.to_strings(t)
