"""Check one batch of data against a reference profile."""

from __future__ import annotations

import numpy as np

from .checks import ks_2samp, missing_z, psi
from .config import THRESHOLDS
from .profile import bin_shares, numeric_bins


def _r(v, nd=6):
    return round(float(v), nd)


def _check_numeric(spec, x, th):
    n = len(x)
    miss = np.isnan(x)
    v = x[~miss]
    stats = {"n": int(n), "n_present": int(len(v))}
    reasons = []
    mr = float(miss.mean()) if n else 0.0
    stats["missing_rate"] = _r(mr)
    stats["missing_ref"] = spec["missing_rate"]
    z = missing_z(spec["missing_rate"], mr, n)
    stats["missing_z"] = _r(z, 3)
    if mr - spec["missing_rate"] >= th["missing_min_increase"] and z >= th["missing_z"]:
        reasons.append(f"missing values up: {mr:.1%} vs {spec['missing_rate']:.1%} in reference")

    invalid = 0
    if spec.get("schema"):
        lo, hi = spec["schema"]
        invalid = int(np.sum((v < lo) | (v > hi)))
    stats["invalid_count"] = invalid
    if invalid > 0:
        reasons.append(f"{invalid} value(s) outside the valid range {spec['schema'][0]:g} to {spec['schema'][1]:g}")

    lo, hi = spec["range"]
    out = int(np.sum((v < lo) | (v > hi)))
    share = out / len(v) if len(v) else 0.0
    stats["out_of_range_share"] = _r(share)
    if share >= th["range_share"] and out >= th["range_min_count"]:
        reasons.append(f"{share:.1%} of values outside the usual range {lo:g} to {hi:g}")

    edges = spec["edges"]
    b = bin_shares(numeric_bins(edges, v), len(edges) + 1) if len(v) else np.zeros(len(edges) + 1)
    p = psi(spec["ref_shares"], b) if len(v) else 0.0
    d, pval = ks_2samp(spec["ks_sample"], v)
    stats.update({"psi": _r(p), "ks_d": _r(d), "ks_p": float(f"{pval:.6g}"),
                  "batch_shares": [_r(s) for s in b],
                  "mean": _r(v.mean()) if len(v) else None,
                  "p50": _r(np.quantile(v, 0.5)) if len(v) else None})
    if p >= th["psi_alert"]:
        reasons.append(f"distribution shift: PSI {p:.3f}")
    if pval < th["ks_alpha"] and d >= th["ks_dmin"]:
        reasons.append(f"distribution shift: KS D {d:.3f} (p {pval:.2g})")
    warn = (not reasons) and p >= th["psi_warn"]
    return stats, reasons, warn


def _check_categorical(spec, x, th):
    n = len(x)
    x = np.asarray(x, dtype=object).astype(str)
    miss = x == ""
    v = x[~miss]
    stats = {"n": int(n), "n_present": int(len(v))}
    reasons = []
    mr = float(miss.mean()) if n else 0.0
    stats["missing_rate"] = _r(mr)
    stats["missing_ref"] = spec["missing_rate"]
    z = missing_z(spec["missing_rate"], mr, n)
    stats["missing_z"] = _r(z, 3)
    if mr - spec["missing_rate"] >= th["missing_min_increase"] and z >= th["missing_z"]:
        reasons.append(f"missing values up: {mr:.1%} vs {spec['missing_rate']:.1%} in reference")

    cats = spec["categories"]
    known = {c: i for i, c in enumerate(cats)}
    counts = np.zeros(len(cats) + 1)
    new = {}
    for s in v:
        i = known.get(s)
        if i is None:
            counts[-1] += 1
            new[s] = new.get(s, 0) + 1
        else:
            counts[i] += 1
    total = counts.sum()
    b = counts / total if total else counts
    p = psi(list(spec["ref_shares"]) + [0.0], b) if total else 0.0
    new_share = float(b[-1]) if total else 0.0
    stats.update({"psi": _r(p), "new_share": _r(new_share),
                  "new_values": dict(sorted(new.items(), key=lambda kv: -kv[1])[:5]),
                  "batch_shares": [_r(s) for s in b]})
    if new_share >= th["new_cat_share"]:
        top = ", ".join(f"'{k}'" for k in list(stats["new_values"])[:3])
        reasons.append(f"unseen values ({new_share:.1%}): {top}")
    if p >= th["cat_psi_alert"]:
        reasons.append(f"category mix changed: PSI {p:.3f}")
    warn = (not reasons) and p >= th["cat_psi_alert"] / 2
    return stats, reasons, warn


def check_batch(profile, batch, thresholds=None):
    """Run every check on every column. Returns a JSON-ready report dict."""
    th = dict(THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    n = len(next(iter(batch.values()))) if batch else 0
    report = {"n_rows": int(n), "columns": {}, "missing_columns": [], "extra_columns": []}
    for col, spec in profile["columns"].items():
        if col not in batch:
            report["missing_columns"].append(col)
            report["columns"][col] = {"type": spec["type"], "status": "alert",
                                      "reasons": ["column missing from batch"], "stats": {}}
            continue
        x = batch[col]
        if spec["type"] == "numeric":
            if x.dtype.kind != "f":
                conv = []
                for s in x:
                    try:
                        conv.append(float(s) if str(s).strip() != "" else np.nan)
                    except ValueError:
                        conv.append(np.nan)
                x = np.asarray(conv, float)
            stats, reasons, warn = _check_numeric(spec, x, th)
        else:
            if x.dtype.kind == "f":
                x = np.asarray(["" if np.isnan(t) else f"{t:g}" for t in x], dtype=object)
            stats, reasons, warn = _check_categorical(spec, x, th)
        status = "alert" if reasons else ("warn" if warn else "ok")
        report["columns"][col] = {"type": spec["type"], "status": status,
                                  "reasons": reasons, "stats": stats}
    report["extra_columns"] = [c for c in batch if c not in profile["columns"]]
    alerts = [c for c, r in report["columns"].items() if r["status"] == "alert"]
    report["alert_columns"] = alerts
    report["problems"] = ["batch has no rows"] if n == 0 else []
    report["status"] = "alert" if (alerts or report["problems"]) else "ok"
    return report
