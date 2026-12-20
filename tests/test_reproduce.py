"""Every number in the README comes from these recorded runs."""
import json
import os
import subprocess
import sys

from common import score
from freeze import FROZEN, digest, read_frozen
from run_dev import dev_stats

from driftwatch.config import THRESHOLDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_frozen_files_unchanged():
    frozen = read_frozen()
    for rel in FROZEN:
        assert frozen[rel] == digest(rel), f"{rel} changed after the rules were frozen"


def test_thresholds_are_the_tuned_ones():
    with open(os.path.join(ROOT, "eval", "tuning_results.json")) as fh:
        assert json.load(fh)["chosen"]["thresholds"] == THRESHOLDS


def test_dev_results_reproduce():
    labels, stats = dev_stats()
    s = json.loads(json.dumps(score(labels, stats, THRESHOLDS, keep_rows=True)))
    with open(os.path.join(ROOT, "eval", "dev_results.json")) as fh:
        rec = json.load(fh)
    rec.pop("thresholds")
    assert s == rec
    assert s["detected"] == 118 and s["n_drifted"] == 120 and s["false_alarms"] == 0


def test_holdout_first_run_reproduces():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "eval", "run_holdout.py"), "--verify"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    with open(os.path.join(ROOT, "eval", "holdout_first_run.json")) as fh:
        h = json.load(fh)
    assert h["detected"] == 70 and h["n_drifted"] == 90 and h["false_alarms"] == 1 and h["n_clean"] == 70
