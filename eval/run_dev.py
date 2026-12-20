"""Run the monitor on the dev batches with the current (frozen) thresholds."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import score  # noqa: E402
from driftwatch import data  # noqa: E402
from driftwatch.config import THRESHOLDS  # noqa: E402
from driftwatch.monitor import check_batch, fit_reference  # noqa: E402


def dev_profile():
    return fit_reference(data.reference(), data.SCHEMA)


def dev_stats():
    prof = dev_profile()
    labels, stats = [], []
    for lab, t in data.dev_batches():
        labels.append(lab)
        stats.append(check_batch(prof, t))
    return labels, stats


def main():
    labels, stats = dev_stats()
    s = score(labels, stats, THRESHOLDS, keep_rows=True)
    s["thresholds"] = THRESHOLDS
    with open(os.path.join(HERE, "dev_results.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
