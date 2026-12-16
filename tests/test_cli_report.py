import json

import numpy as np

from driftwatch.__main__ import main
from driftwatch.data import COLUMNS, apply_drift, generate_clean_batch, write_csv
from driftwatch.monitor import check_batch
from driftwatch.report import render_html


def _write_batches(tmp_path, reference):
    ref = tmp_path / "ref.csv"
    write_csv(reference, ref, COLUMNS)
    ok = tmp_path / "ok.csv"
    write_csv(generate_clean_batch(np.random.default_rng(1), 1500, "weekday"), ok, COLUMNS)
    bad = tmp_path / "bad.csv"
    b = generate_clean_batch(np.random.default_rng(2), 1500, "weekday")
    write_csv(apply_drift(b, "unit_error", "delivery_km", 0.05, np.random.default_rng(0)), bad, COLUMNS)
    return ref, ok, bad


def test_cli_profile_and_check(tmp_path, reference, capsys):
    ref, ok, bad = _write_batches(tmp_path, reference)
    prof = tmp_path / "profile.json"
    assert main(["profile", str(ref), "-o", str(prof)]) == 0
    assert json.loads(prof.read_text())["n_rows"] == 10000
    assert main(["check", str(prof), str(ok)]) == 0
    html = tmp_path / "r.html"
    out = tmp_path / "r.json"
    assert main(["check", str(prof), str(bad), "--html", str(html), "--json", str(out)]) == 1
    assert "delivery_km" in json.loads(out.read_text())["alert_columns"]
    page = html.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>") and "need attention" in page and "<svg" in page
    assert "ALERT" in capsys.readouterr().out


def test_cli_accepts_reference_csv_directly(tmp_path, reference):
    ref, ok, _ = _write_batches(tmp_path, reference)
    assert main(["check", str(ref), str(ok)]) == 0


def test_cli_bad_input(tmp_path):
    assert main(["check", str(tmp_path / "nope.json"), str(tmp_path / "nope.csv")]) == 2


def test_report_escapes_html(profile):
    b = generate_clean_batch(np.random.default_rng(3), 500, "weekday")
    b["region"][:50] = "<script>alert(1)</script>"
    page = render_html(check_batch(profile, b), profile)
    assert "<script>alert(1)" not in page and "&lt;script&gt;" in page


def test_sample_data_files(capsys):
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(root, "data")
    assert main(["check", os.path.join(d, "reference.csv"), os.path.join(d, "batch_clean.csv")]) == 0
    assert main(["check", os.path.join(d, "reference.csv"), os.path.join(d, "batch_drifted.csv")]) == 1
    out = capsys.readouterr().out
    assert "31 value(s) outside the valid range" in out and "unseen values (3.7%): 'crypto'" in out
