"""Command line:

  python -m driftwatch profile reference.csv -o profile.json
  python -m driftwatch check profile.json batch.csv [--html report.html] [--json report.json]
  python -m driftwatch check reference.csv batch.csv ...   (builds the profile on the fly)

Exit code: 0 when no column alerts, 1 when at least one does, 2 on bad input.
"""

from __future__ import annotations

import argparse
import json
import sys

from .data import read_csv
from .monitor import check_batch
from .profile import build_profile
from .report import render_html


def _load_profile(path):
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return build_profile(read_csv(path))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="driftwatch", description="Data-drift and data-quality monitor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("profile", help="summarise a reference CSV into a JSON profile")
    p1.add_argument("reference")
    p1.add_argument("-o", "--out", default="profile.json")
    p2 = sub.add_parser("check", help="check a batch CSV against a profile or reference CSV")
    p2.add_argument("profile", help="profile .json or reference .csv")
    p2.add_argument("batch")
    p2.add_argument("--html", help="write an HTML report here")
    p2.add_argument("--json", help="write the full JSON report here")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "profile":
            prof = build_profile(read_csv(args.reference))
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(prof, f)
            print(f"profile of {prof['n_rows']} rows and {len(prof['columns'])} columns written to {args.out}")
            return 0
        prof = _load_profile(args.profile)
        numeric = [c for c, s in prof["columns"].items() if s["type"] == "numeric"]
        batch = read_csv(args.batch, numeric=numeric)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    rep = check_batch(prof, batch)
    print(f"{args.batch}: {rep['n_rows']} rows, status {rep['status'].upper()}")
    for col, c in rep["columns"].items():
        mark = {"alert": "ALERT", "warn": "warn ", "ok": "ok   "}[c["status"]]
        why = "; ".join(c["reasons"])
        print(f"  {mark} {col:18s} {why}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    if args.html:
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(render_html(rep, prof, batch_name=args.batch))
        print(f"HTML report: {args.html}")
    return 1 if rep["status"] == "alert" else 0


if __name__ == "__main__":
    sys.exit(main())
