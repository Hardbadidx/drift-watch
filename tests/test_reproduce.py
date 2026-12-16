"""The recorded numbers can be reproduced from the code."""

import hashlib
import json
import os

import run_holdout
from common import ROOT, reference_profile, run_batches, score
from dev_data import dev_batches


def _load(name):
    with open(os.path.join(ROOT, "eval", name), encoding="utf-8") as f:
        return json.load(f)


def test_frozen_files_unchanged():
    with open(os.path.join(ROOT, "eval", "FROZEN.txt"), encoding="utf-8") as f:
        lines = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    assert len(lines) == 7
    for h, p in lines:
        with open(os.path.join(ROOT, p), "rb") as g:
            assert hashlib.sha256(g.read().replace(b"\r\n", b"\n")).hexdigest() == h, p


def test_dev_results_reproduce():
    res = score(run_batches(reference_profile(), dev_batches()))
    assert json.dumps(res, sort_keys=True) == json.dumps(_load("dev_results.json"), sort_keys=True)


def test_holdout_first_run_reproduces():
    _, res = run_holdout.compute()
    assert json.dumps(res, sort_keys=True) == json.dumps(_load("holdout_first_run.json")["results"], sort_keys=True)


def test_holdout_is_not_rerun(capsys):
    assert run_holdout.main() == 1  # refuses to overwrite the first run


def test_holdout_differs_from_dev():
    hold = _load("holdout_first_run.json")["results"]
    assert hold["n_batches"] == 250 and hold["n_clean"] == 100
    assert {"segment_mix", "correlation_break", "rounding", "stuck_default", "category_rename"} <= set(hold["by_kind"])
    dev = _load("dev_results.json")
    assert dev["n_batches"] == 180 and "rounding" not in dev["by_kind"]
