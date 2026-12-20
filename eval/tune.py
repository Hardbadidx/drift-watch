"""Choose thresholds on the DEV batches only.

Selection rule (fixed before running):
  1. keep settings with a dev false-alarm rate <= 5% on clean batches;
  2. among them, take the highest detection rate (alert on the planted column);
  3. ties: lower false-alarm rate, then fewer alerts on wrong columns, then the
     most conservative setting (higher PSI/range/missing/new-category
     thresholds, lower KS alpha), so the monitor is not tuned to the edge.
Writes eval/tuning_results.json. The winner is copied into driftwatch/config.py by hand.
"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import score  # noqa: E402
from run_dev import dev_stats  # noqa: E402

GRID = {
    "numeric_rule": ["psi", "ks", "both"],
    "psi_numeric": [0.05, 0.10, 0.15, 0.20, 0.25],
    "ks_alpha": [0.001, 0.01, 0.05],
    "psi_categorical": [0.02, 0.05, 0.10, 0.15, 0.20],
    "missing_abs": [0.01, 0.02, 0.03, 0.05],
    "range_share": [0.001, 0.005, 0.01],
    "new_category_share": [0.001, 0.005, 0.01],
}


def main():
    labels, stats = dev_stats()
    keys = list(GRID)
    results = []
    for combo in itertools.product(*(GRID[k] for k in keys)):
        th = dict(zip(keys, combo))
        if th["numeric_rule"] == "psi" and th["ks_alpha"] != 0.01:
            continue  # alpha unused
        if th["numeric_rule"] == "ks" and th["psi_numeric"] != 0.10:
            continue  # numeric PSI unused
        s = score(labels, stats, th)
        results.append({"thresholds": th, "detection_rate": s["detection_rate"],
                        "false_alarm_rate": s["false_alarm_rate"],
                        "extra": s["extra_column_alerts_per_drifted_batch"]})
    ok = [r for r in results if r["false_alarm_rate"] <= 0.05]

    def key(r):
        t = r["thresholds"]
        return (-r["detection_rate"], r["false_alarm_rate"], r["extra"],
                -t["psi_numeric"], t["ks_alpha"], -t["psi_categorical"], -t["missing_abs"],
                -t["range_share"], -t["new_category_share"], ["both", "ks", "psi"].index(t["numeric_rule"]))
    ok.sort(key=key)
    best = ok[0]
    # best per numeric rule, for the README comparison
    per_rule = {}
    for rule in GRID["numeric_rule"]:
        cand = [r for r in ok if r["thresholds"]["numeric_rule"] == rule]
        per_rule[rule] = cand[0] if cand else None
    # what happens with the textbook PSI 0.25 cut-off alone
    textbook = [r for r in results if r["thresholds"]["numeric_rule"] == "psi" and r["thresholds"]["psi_numeric"] == 0.25
                and r["thresholds"]["psi_categorical"] == 0.20 and r["thresholds"]["missing_abs"] == best["thresholds"]["missing_abs"]
                and r["thresholds"]["range_share"] == best["thresholds"]["range_share"]
                and r["thresholds"]["new_category_share"] == best["thresholds"]["new_category_share"]]
    out = {"rule": __doc__.strip(), "n_settings": len(results), "n_within_false_alarm_budget": len(ok),
           "chosen": best, "best_per_numeric_rule": per_rule, "psi_only_0.25_textbook": textbook[0] if textbook else None,
           "all": results}
    with open(os.path.join(HERE, "tuning_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("n_settings", "n_within_false_alarm_budget", "chosen", "best_per_numeric_rule", "psi_only_0.25_textbook")}, indent=1))


if __name__ == "__main__":
    main()
