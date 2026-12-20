"""Command line: python -m driftwatch reference.csv batch.csv [options]"""
from __future__ import annotations

import argparse
import json
import sys

from .monitor import fit_reference, monitor, read_csv
from .report import REASON_TEXT, render_html


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="driftwatch", description="Check a new data batch against a reference for drift and data-quality problems.")
    ap.add_argument("reference", help="reference CSV (what normal data looks like)")
    ap.add_argument("batch", help="new batch CSV to check")
    ap.add_argument("--schema", help="optional JSON: {column: {type, min, max}}")
    ap.add_argument("--html", help="write an HTML report here")
    ap.add_argument("--json", help="write the full result as JSON here")
    ap.add_argument("--fail-on-alert", action="store_true", help="exit with code 1 when any alert is raised (for pipelines)")
    a = ap.parse_args(argv)

    schema = None
    if a.schema:
        with open(a.schema, encoding="utf-8") as fh:
            schema = json.load(fh)
    profile = fit_reference(read_csv(a.reference), schema)
    result = monitor(profile, read_csv(a.batch))

    print(f"Status: {result['status']}  ({len(result['alerts'])} of {len(result['stats']['columns'])} columns with alerts, {result['stats']['n_rows']} rows)")
    for col, reasons in result["alerts"].items():
        s = result["stats"]["columns"][col]
        extra = "" if s.get("column_missing") else f"  PSI={s['psi']:.3f}"
        print(f"  - {col}: {', '.join(REASON_TEXT.get(r, r) for r in reasons)}{extra}")
    if a.html:
        with open(a.html, "w", encoding="utf-8") as fh:
            fh.write(render_html(result, reference_name=a.reference, batch_name=a.batch))
        print(f"HTML report: {a.html}")
    if a.json:
        slim = {"status": result["status"], "alerts": result["alerts"],
                "columns": {c: {k: v for k, v in s.items() if k not in ("ref_shares", "cur_shares", "edges")}
                            for c, s in result["stats"]["columns"].items()}}
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(slim, fh, indent=1)
    return 1 if (a.fail_on_alert and result["status"] == "ALERT") else 0


if __name__ == "__main__":
    sys.exit(main())
