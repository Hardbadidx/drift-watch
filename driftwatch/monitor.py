"""Profile a reference dataset, then check new batches against it.

A table is a dict {column name: list of raw string values}, exactly what a
CSV file holds. Two steps:

1. fit_reference(table, schema) -> profile (plain JSON-friendly dict)
2. check_batch(profile, table) -> per-column statistics
   decide(stats, thresholds)   -> alerts (what a human should look at)

Statistics and decisions are separate so the dev tuning can try many
thresholds on the same statistics.
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np

from .config import MISSING_TOKENS, MISSING_Z, N_BINS, RANGE_MARGIN, THRESHOLDS
from .stats import ks_2samp, psi

_MISSING = set(MISSING_TOKENS)


# ---------------------------------------------------------------- reading
def read_csv(path_or_text: str, is_text: bool = False) -> dict[str, list[str]]:
    """Read a CSV file (or CSV text) into {column: [raw strings]}."""
    if is_text:
        fh = io.StringIO(path_or_text)
    else:
        fh = open(path_or_text, newline="", encoding="utf-8-sig")
    with fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        cols: dict[str, list[str]] = {h: [] for h in header}
        for row in reader:
            if not row:
                continue
            for i, h in enumerate(header):
                cols[h].append(row[i] if i < len(row) else "")
    return cols


def write_csv(table: dict[str, list[str]], path: str) -> None:
    names = list(table)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(names)
        for row in zip(*(table[n] for n in names)):
            w.writerow(row)


def is_missing(v: str) -> bool:
    return v.strip().lower() in _MISSING


def parse_numeric(values: list[str]):
    """Return (floats of parseable values, n_missing, n_unparseable)."""
    out, n_miss, n_bad = [], 0, 0
    for v in values:
        if is_missing(v):
            n_miss += 1
            continue
        try:
            x = float(v)
        except ValueError:
            n_bad += 1
            continue
        if math.isnan(x) or math.isinf(x):
            n_bad += 1
            continue
        out.append(x)
    return np.asarray(out, dtype=float), n_miss, n_bad


def _looks_numeric(values: list[str]) -> bool:
    present = [v for v in values if not is_missing(v)]
    if not present:
        return False
    ok = 0
    for v in present:
        try:
            float(v)
            ok += 1
        except ValueError:
            pass
    return ok / len(present) >= 0.95


# ---------------------------------------------------------------- profile
def fit_reference(table: dict[str, list[str]], schema: dict | None = None) -> dict:
    """Learn what 'normal' looks like from a reference table."""
    schema = schema or {}
    cols = {}
    for name, values in table.items():
        spec = schema.get(name, {})
        kind = spec.get("type") or ("numeric" if _looks_numeric(values) else "categorical")
        n = len(values)
        if kind == "numeric":
            x, n_miss, _ = parse_numeric(values)
            x.sort()
            qs = np.quantile(x, np.linspace(0, 1, N_BINS + 1)[1:-1]) if len(x) else np.array([])
            edges = np.unique(qs)
            ref_shares = _numeric_shares(x, edges)
            span = float(x[-1] - x[0]) if len(x) else 0.0
            lo = spec.get("min")
            hi = spec.get("max")
            lo = float(lo) if lo is not None else (float(x[0]) - RANGE_MARGIN * span if len(x) else -math.inf)
            hi = float(hi) if hi is not None else (float(x[-1]) + RANGE_MARGIN * span if len(x) else math.inf)
            cols[name] = {
                "type": "numeric",
                "n": n,
                "missing_rate": n_miss / n if n else 0.0,
                "edges": [float(e) for e in edges],
                "shares": [float(s) for s in ref_shares],
                "sorted_values": [float(v) for v in x],
                "range": [lo, hi],
                "range_declared": [spec.get("min") is not None, spec.get("max") is not None],
                "mean": float(x.mean()) if len(x) else 0.0,
                "std": float(x.std()) if len(x) else 0.0,
            }
        else:
            present = [v.strip() for v in values if not is_missing(v)]
            counts: dict[str, int] = {}
            for v in present:
                counts[v] = counts.get(v, 0) + 1
            total = len(present)
            cats = sorted(counts, key=lambda c: (-counts[c], c))
            cols[name] = {
                "type": "categorical",
                "n": n,
                "missing_rate": (n - total) / n if n else 0.0,
                "categories": cats,
                "shares": [counts[c] / total for c in cats] if total else [],
            }
    return {"version": 1, "n_rows": len(next(iter(table.values()))) if table else 0, "columns": cols}


def _numeric_shares(x, edges) -> np.ndarray:
    idx = np.searchsorted(np.asarray(edges), x, side="left")  # bins are right-closed
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / counts.sum() if counts.sum() else counts


# ---------------------------------------------------------------- check
def check_batch(profile: dict, table: dict[str, list[str]]) -> dict:
    """Compute statistics for every reference column in a new batch."""
    out = {"n_rows": len(next(iter(table.values()))) if table else 0, "columns": {}, "extra_columns": []}
    out["extra_columns"] = [c for c in table if c not in profile["columns"]]
    n_numeric = sum(1 for c in profile["columns"].values() if c["type"] == "numeric")
    out["n_numeric"] = n_numeric
    for name, ref in profile["columns"].items():
        if name not in table:
            out["columns"][name] = {"type": ref["type"], "column_missing": True}
            continue
        values = table[name]
        n = len(values)
        if ref["type"] == "numeric":
            x, n_miss, n_bad = parse_numeric(values)
            lo, hi = ref["range"]
            n_out = int(np.sum((x < lo) | (x > hi)))
            n_present = n - n_miss
            cur_shares = _numeric_shares(x, ref["edges"])
            d, p = ks_2samp(ref["sorted_values"], x)
            out["columns"][name] = {
                "type": "numeric",
                "n": n,
                "missing_rate": n_miss / n if n else 0.0,
                "ref_missing_rate": ref["missing_rate"],
                "invalid_share": (n_out + n_bad) / n_present if n_present else 0.0,
                "n_out_of_range": n_out,
                "n_unparseable": n_bad,
                "psi": psi(ref["shares"], cur_shares) if len(x) else 0.0,
                "ks_d": d,
                "ks_p": p,
                "ref_shares": ref["shares"],
                "cur_shares": [float(s) for s in cur_shares],
                "edges": ref["edges"],
                "mean": float(x.mean()) if len(x) else 0.0,
                "ref_mean": ref["mean"],
            }
        else:
            present = [v.strip() for v in values if not is_missing(v)]
            total = len(present)
            counts: dict[str, int] = {}
            for v in present:
                counts[v] = counts.get(v, 0) + 1
            cats = ref["categories"]
            known = set(cats)
            new = {c: k for c, k in counts.items() if c not in known}
            n_new = sum(new.values())
            cur = [counts.get(c, 0) / total if total else 0.0 for c in cats] + [n_new / total if total else 0.0]
            refs = list(ref["shares"]) + [0.0]
            out["columns"][name] = {
                "type": "categorical",
                "n": n,
                "missing_rate": (n - total) / n if n else 0.0,
                "ref_missing_rate": ref["missing_rate"],
                "psi": psi(refs, cur) if total else 0.0,
                "new_share": n_new / total if total else 0.0,
                "new_values": sorted(new, key=lambda c: (-new[c], c))[:5],
                "categories": cats + ["(new)"],
                "ref_shares": refs,
                "cur_shares": cur,
            }
    return out


# ---------------------------------------------------------------- decide
def decide(stats: dict, thresholds: dict | None = None) -> dict:
    """Turn statistics into alerts. Returns {column: [reasons]} plus a status."""
    t = dict(THRESHOLDS)
    if thresholds:
        t.update(thresholds)
    alpha = t["ks_alpha"] / max(1, stats.get("n_numeric", 1))
    alerts: dict[str, list[str]] = {}
    for name, s in stats["columns"].items():
        reasons = []
        if s.get("column_missing"):
            alerts[name] = ["column_missing"]
            continue
        # data quality: missing values
        r0, r1, n = s["ref_missing_rate"], s["missing_rate"], max(1, s["n"])
        se = math.sqrt(max(r0 * (1 - r0), 1e-6) / n)
        if r1 - r0 > max(t["missing_abs"], MISSING_Z * se):
            reasons.append("missing")
        if s["type"] == "numeric":
            if s["invalid_share"] > t["range_share"]:
                reasons.append("range")
            by_psi = s["psi"] >= t["psi_numeric"]
            by_ks = s["ks_p"] < alpha
            rule = t["numeric_rule"]
            if (rule == "psi" and by_psi) or (rule == "ks" and by_ks) or (rule == "both" and by_psi and by_ks):
                reasons.append("drift")
        else:
            if s["new_share"] > t["new_category_share"]:
                reasons.append("new_category")
            if s["psi"] >= t["psi_categorical"]:
                reasons.append("drift")
        if reasons:
            alerts[name] = reasons
    return {"status": "ALERT" if alerts else "OK", "alerts": alerts}


def monitor(profile: dict, table: dict[str, list[str]], thresholds: dict | None = None) -> dict:
    """check_batch + decide in one call."""
    stats = check_batch(profile, table)
    result = decide(stats, thresholds)
    result["stats"] = stats
    return result
