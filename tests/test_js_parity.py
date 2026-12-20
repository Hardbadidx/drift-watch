"""The browser version (docs/driftwatch.js) must agree with the Python package."""
import json
import os
import shutil
import subprocess

import pytest

from driftwatch.monitor import fit_reference, monitor, read_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")
SAMPLES = ["clean", "mean_shift_income", "missing_spike_credit_score", "new_category_country", "out_of_range_age", "category_mix_device"]


@pytest.mark.skipif(NODE is None, reason="node not installed")
@pytest.mark.parametrize("name", SAMPLES)
def test_js_matches_python(name):
    ref = os.path.join(ROOT, "data", "reference.csv")
    bat = os.path.join(ROOT, "data", "samples", name + ".csv")
    out = subprocess.run([NODE, os.path.join(ROOT, "tests", "js_parity.js"), ref, bat], capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    py = monitor(fit_reference(read_csv(ref)), read_csv(bat))  # no schema, like the browser
    assert js["status"] == py["status"]
    assert js["alerts"] == py["alerts"]
    for col, s in py["stats"]["columns"].items():
        j = js["columns"][col]
        assert j["type"] == s["type"]
        assert j["psi"] == pytest.approx(s["psi"], abs=1e-9)
        assert j["missing_rate"] == pytest.approx(s["missing_rate"])
        if s["type"] == "numeric":
            assert j["ks_p"] == pytest.approx(s["ks_p"], rel=1e-6, abs=1e-12)
            assert j["invalid_share"] == pytest.approx(s["invalid_share"])
        else:
            assert j["new_share"] == pytest.approx(s["new_share"])
