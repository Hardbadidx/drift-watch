"""Shared scoring for dev and held-out runs."""
from __future__ import annotations

import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from driftwatch.monitor import decide  # noqa: E402
from driftwatch.stats import wilson  # noqa: E402


def score(labels: list[dict], stats: list[dict], thresholds: dict | None = None, keep_rows: bool = False) -> dict:
    """Batch-level scoring.

    detected  = a drifted batch raised an alert on the planted column
    flagged   = a drifted batch raised any alert (maybe on another column)
    false alarm = a clean batch raised any alert
    """
    by_kind = defaultdict(lambda: [0, 0, 0])  # detected, flagged, total
    by_sev = defaultdict(lambda: [0, 0])
    clean_total = clean_flag = 0
    extra_cols = 0
    col_false = defaultdict(int)
    rows = []
    for lab, st in zip(labels, stats):
        res = decide(st, thresholds)
        alerted = set(res["alerts"])
        if lab["kind"] == "clean":
            clean_total += 1
            clean_flag += bool(alerted)
            for c in alerted:
                col_false[c] += 1
            hit = None
        else:
            planted = set(lab.get("columns") or [lab["column"]])
            hit = planted <= alerted
            k = by_kind[lab["kind"]]
            k[0] += hit
            k[1] += bool(alerted)
            k[2] += 1
            s = by_sev[(lab["kind"], lab.get("severity"))]
            s[0] += hit
            s[1] += 1
            extra_cols += len(alerted - planted)
        if keep_rows:
            rows.append({**lab, "status": res["status"], "alerts": res["alerts"], "detected": hit})
    det = sum(v[0] for v in by_kind.values())
    flg = sum(v[1] for v in by_kind.values())
    tot = sum(v[2] for v in by_kind.values())
    out = {
        "n_batches": len(labels),
        "n_clean": clean_total,
        "n_drifted": tot,
        "detection_rate": det / tot if tot else 0.0,
        "detection_ci95": wilson(det, tot),
        "detected": det,
        "flagged_any_rate": flg / tot if tot else 0.0,
        "false_alarm_rate": clean_flag / clean_total if clean_total else 0.0,
        "false_alarm_ci95": wilson(clean_flag, clean_total),
        "false_alarms": clean_flag,
        "extra_column_alerts_per_drifted_batch": extra_cols / tot if tot else 0.0,
        "false_alarm_columns": dict(sorted(col_false.items())),
        "by_kind": {k: {"detected": v[0], "flagged_any": v[1], "total": v[2], "rate": v[0] / v[2]} for k, v in sorted(by_kind.items())},
        "by_kind_severity": {f"{k[0]}/{k[1]}": {"detected": v[0], "total": v[1]} for k, v in sorted(by_sev.items(), key=str)},
    }
    if keep_rows:
        out["rows"] = rows
    return out
