"""Post-hoc look at the held-out misses and the false alarm.

Nothing here changes the frozen rules or the recorded result; it explains them.
Writes eval/diagnostics.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import score  # noqa: E402
from holdout_data import holdout_batches, reference  # noqa: E402

from driftwatch import data  # noqa: E402
from driftwatch.config import THRESHOLDS  # noqa: E402
from driftwatch.monitor import check_batch, fit_reference  # noqa: E402


def corr(t, a, b):
    ok = [(float(u), float(v)) for u, v in zip(t[a], t[b]) if u not in ("",) and v not in ("",)]
    arr = np.array(ok)
    return float(np.corrcoef(np.log(arr[:, 0] + 1), np.log(arr[:, 1] + 1))[0, 1])


def main():
    ref_t = reference()
    prof = fit_reference(ref_t, data.SCHEMA)
    alpha = THRESHOLDS["ks_alpha"] / 6
    labels, stats, out = [], [], {"gradual_shift": [], "correlation_break": [], "false_alarms": []}
    ref_corr = corr(ref_t, "income", "txn_amount")
    for lab, t in holdout_batches():
        st = check_batch(prof, t)
        labels.append(lab)
        stats.append(st)
        if lab["kind"] == "gradual_shift":
            s = st["columns"][lab["column"]]
            out["gradual_shift"].append({"column": lab["column"], "psi": round(s["psi"], 4), "ks_p": s["ks_p"],
                                         "ks_significant": s["ks_p"] < alpha})
        if lab["kind"] == "correlation_break":
            s = st["columns"]["txn_amount"]
            out["correlation_break"].append({"psi_txn_amount": round(s["psi"], 4),
                                             "corr_log_income_txn": round(corr(t, "income", "txn_amount"), 3)})
    rows = score(labels, stats, THRESHOLDS, keep_rows=True)["rows"]
    for r, st in zip(rows, stats):
        if r["kind"] == "clean" and r["alerts"]:
            col = list(r["alerts"])[0]
            s = st["columns"][col]
            out["false_alarms"].append({"batch": r["batch"], "n_rows": r["n_rows"], "note": r["severity"], "alerts": r["alerts"],
                                        "psi": round(s["psi"], 4), "missing_rate": s["missing_rate"],
                                        "ref_missing_rate": s["ref_missing_rate"]})
    out["reference_corr_log_income_txn"] = round(ref_corr, 3)
    gs = out["gradual_shift"]
    out["summary"] = {
        "gradual_shift_max_psi": max(g["psi"] for g in gs),
        "gradual_shift_ks_significant": sum(g["ks_significant"] for g in gs),
        "correlation_break_max_psi": max(c["psi_txn_amount"] for c in out["correlation_break"]),
        "correlation_break_corr_range": [min(c["corr_log_income_txn"] for c in out["correlation_break"]),
                                         max(c["corr_log_income_txn"] for c in out["correlation_break"])],
    }
    # what-if (post hoc, NOT the reported result): KS-only rule with the same alpha
    ks_only = score(labels, stats, {**THRESHOLDS, "numeric_rule": "ks"})
    out["what_if_ks_only_same_alpha"] = {"detection_rate": ks_only["detection_rate"], "false_alarm_rate": ks_only["false_alarm_rate"],
                                         "gradual_shift": ks_only["by_kind"]["gradual_shift"]}
    with open(os.path.join(HERE, "diagnostics.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
