"""Build docs/site_data.js for the browser demo (examples + recorded results)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from driftwatch import data  # noqa: E402
from driftwatch.config import THRESHOLDS  # noqa: E402
from driftwatch.monitor import fit_reference, monitor, read_csv  # noqa: E402

EXAMPLES = [
    ("clean", "Clean batch", "A normal day: nothing planted. It should pass.", None),
    ("mean_shift_income", "Income shifted up", "Planted: income moved up by 0.8 standard deviations.", "income"),
    ("missing_spike_credit_score", "Credit score blanks", "Planted: 25% extra blank credit scores.", "credit_score"),
    ("new_category_country", "New country code", "Planted: 8% of rows with a country never seen before (ID).", "country"),
    ("out_of_range_age", "Impossible ages", "Planted: 6% of ages set to 0 or 150.", "age"),
    ("category_mix_device", "Device mix changed", "Planted: 30% of rows moved from mobile to other devices.", "device"),
]


def extra_examples():
    """Held-out style problems on the dev population (for the demo only)."""
    out = []
    specs = [
        ("unit_change_txn", "Basket value in cents", "Planted: txn_amount multiplied by 100 (a unit change).", "txn_amount"),
        ("case_change_country", "Country codes lower-case", "Planted: 'MY' became 'my' and so on.", "country"),
        ("gradual_shift_age", "Tiny age shift (missed)", "Planted: age up by 0.15 standard deviations. Too small for the frozen rules.", "age"),
        ("correlation_break", "Broken relationship (missed)", "Planted: basket value shuffled so it no longer follows income. Each column alone looks normal.", "txn_amount"),
    ]
    for i, (sid, title, desc, col) in enumerate(specs):
        rng = np.random.default_rng([314, i])
        t = data.sample(rng, 2000, data.jitter_pop(rng, data.DEFAULT_POP))
        if sid == "unit_change_txn":
            t["txn_amount"] = np.round(t["txn_amount"] * 100, 2)
        elif sid == "case_change_country":
            t["country"] = np.array([c.lower() for c in t["country"]], dtype=object)
        elif sid == "gradual_shift_age":
            t["age"] = np.round(t["age"] + 0.15 * data.ref_stats()["age"][1])
        elif sid == "correlation_break":
            t["txn_amount"] = rng.permutation(t["txn_amount"])
        out.append((sid, title, desc, col, data.to_strings(t)))
    return out


def slim(result):
    cols = {}
    for c, s in result["stats"]["columns"].items():
        keep = {k: s[k] for k in s if k not in ("edges",)}
        for k in ("psi", "ks_d", "ks_p", "mean", "ref_mean", "missing_rate", "ref_missing_rate", "invalid_share", "new_share"):
            if k in keep:
                keep[k] = float(f"{keep[k]:.6g}")
        for k in ("ref_shares", "cur_shares"):
            keep[k] = [round(v, 5) for v in keep[k]]
        cols[c] = keep
    return {"status": result["status"], "alerts": result["alerts"],
            "stats": {"n_rows": result["stats"]["n_rows"], "extra_columns": result["stats"]["extra_columns"], "columns": cols}}


def summary(path):
    with open(path) as fh:
        d = json.load(fh)
    return {k: d[k] for k in ("n_batches", "n_clean", "n_drifted", "detection_rate", "detection_ci95", "detected",
                              "false_alarm_rate", "false_alarm_ci95", "false_alarms", "by_kind")}


def main():
    prof = fit_reference(read_csv(os.path.join(ROOT, "data", "reference.csv")), data.SCHEMA)
    examples = []
    for sid, title, desc, col in EXAMPLES:
        r = monitor(prof, read_csv(os.path.join(ROOT, "data", "samples", sid + ".csv")))
        examples.append({"id": sid, "title": title, "desc": desc, "planted": col, "result": slim(r)})
    for sid, title, desc, col, t in extra_examples():
        r = monitor(prof, t)
        examples.append({"id": sid, "title": title, "desc": desc, "planted": col, "result": slim(r)})
    site = {"thresholds": THRESHOLDS, "examples": examples,
            "dev": summary(os.path.join(HERE, "dev_results.json")),
            "holdout": summary(os.path.join(HERE, "holdout_first_run.json"))}
    with open(os.path.join(ROOT, "docs", "site_data.js"), "w") as fh:
        fh.write("window.SITE_DATA = " + json.dumps(site, separators=(",", ":")) + ";\n")
    for e in examples:
        print(e["id"], e["result"]["status"], e["result"]["alerts"])


if __name__ == "__main__":
    main()
