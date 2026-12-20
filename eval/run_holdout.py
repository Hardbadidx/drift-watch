"""Run the frozen monitor ONCE on the held-out batches.

    python eval/run_holdout.py            first and only run -> eval/holdout_first_run.json
    python eval/run_holdout.py --verify   recompute and check it equals the recorded run
"""
import json
import os
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import score  # noqa: E402
from freeze import FROZEN, digest, read_frozen  # noqa: E402
from holdout_data import holdout_batches, reference  # noqa: E402

from driftwatch import data  # noqa: E402
from driftwatch.config import THRESHOLDS  # noqa: E402
from driftwatch.monitor import check_batch, fit_reference  # noqa: E402

OUT = os.path.join(HERE, "holdout_first_run.json")


def compute():
    frozen = read_frozen()
    for rel in FROZEN:
        if frozen.get(rel) != digest(rel):
            raise SystemExit(f"{rel} changed after freezing; the held-out result would not be honest.")
    prof = fit_reference(reference(), data.SCHEMA)
    labels, stats = [], []
    for lab, t in holdout_batches():
        labels.append(lab)
        stats.append(check_batch(prof, t))
    s = score(labels, stats, THRESHOLDS, keep_rows=True)
    s["thresholds"] = THRESHOLDS
    return s


def main():
    verify = "--verify" in sys.argv
    if not verify and os.path.exists(OUT):
        raise SystemExit("holdout_first_run.json exists: the held-out set has already been run once. Use --verify.")
    s = compute()
    if verify:
        with open(OUT) as fh:
            rec = json.load(fh)
        rec.pop("run_at_utc", None)
        same = json.loads(json.dumps(s)) == rec
        print("held-out run reproduced exactly" if same else "MISMATCH with recorded held-out run")
        sys.exit(0 if same else 1)
    s["run_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(OUT, "w") as fh:
        json.dump(s, fh, indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
