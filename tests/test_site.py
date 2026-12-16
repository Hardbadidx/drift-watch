"""The browser demo gives the same answers as the Python package, and the
numbers shown in the demo and README match the recorded results."""

import json
import os
import re
import shutil
import subprocess

import pytest

from common import ROOT


def _site():
    with open(os.path.join(ROOT, "docs", "site_data.js"), encoding="utf-8") as f:
        s = f.read()
    return json.loads(s[s.index("SITE_DATA = ") + 12:s.rindex(";\nif")])


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_matches_python():
    out = subprocess.run(["node", os.path.join(ROOT, "tests", "js_check.js")],
                         capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    for ex in _site()["examples"]:
        py, j = ex["expected"], js[ex["key"]]
        assert py["status"] == j["status"], ex["key"]
        assert py["alert_columns"] == j["alert_columns"], ex["key"]
        for col, st in py["stats"].items():
            for k, v in st.items():
                w = j["stats"][col][k]
                if v is None:
                    assert w is None
                elif k == "ks_p":
                    assert abs(v - w) <= 1e-5 * max(abs(v), 1e-12) + 1e-300, (ex["key"], col, k)
                else:
                    assert abs(v - w) < 1e-5, (ex["key"], col, k, v, w)


def test_site_results_match_eval():
    site = _site()["results"]
    with open(os.path.join(ROOT, "eval", "holdout_first_run.json"), encoding="utf-8") as f:
        hold = json.load(f)["results"]
    with open(os.path.join(ROOT, "eval", "dev_results.json"), encoding="utf-8") as f:
        dev = json.load(f)
    for key in ("batch_false_alarm", "localised_detection", "alert_precision"):
        assert site["holdout"][key] == hold[key]
        assert site["dev"][key] == dev[key]


def test_demo_examples_behave_as_described():
    ex = {e["key"]: e["expected"] for e in _site()["examples"]}
    assert ex["clean_weekend"]["status"] == "ok"
    assert ex["older_customers"]["alert_columns"] == ["customer_age"]
    assert ex["km_in_metres"]["alert_columns"] == ["delivery_km"]
    assert ex["correlation_break"]["status"] == "ok"  # a known miss, shown on purpose


def test_readme_numbers_match_results():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    with open(os.path.join(ROOT, "eval", "holdout_first_run.json"), encoding="utf-8") as f:
        hold = json.load(f)["results"]
    with open(os.path.join(ROOT, "eval", "dev_results.json"), encoding="utf-8") as f:
        dev = json.load(f)
    for res in (dev, hold):
        for key in ("localised_detection", "batch_false_alarm", "alert_precision"):
            r = res[key]
            assert f"{r['k']}/{r['n']}" in readme, (key, r)
    assert re.search(r"\b\d+ tests\b", readme)
