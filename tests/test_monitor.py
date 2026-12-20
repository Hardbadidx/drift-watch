import os

import pytest

from driftwatch import data
from driftwatch.monitor import check_batch, decide, fit_reference, monitor, read_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def profile():
    return fit_reference(read_csv(os.path.join(ROOT, "data", "reference.csv")), data.SCHEMA)


def load(name):
    return read_csv(os.path.join(ROOT, "data", "samples", name + ".csv"))


def test_types_inferred_without_schema():
    p = fit_reference(read_csv(os.path.join(ROOT, "data", "samples", "clean.csv")))
    assert p["columns"]["income"]["type"] == "numeric"
    assert p["columns"]["country"]["type"] == "categorical"


def test_clean_sample_is_ok(profile):
    assert monitor(profile, load("clean"))["status"] == "OK"


@pytest.mark.parametrize("name,col,reason", [
    ("mean_shift_income", "income", "drift"),
    ("missing_spike_credit_score", "credit_score", "missing"),
    ("new_category_country", "country", "new_category"),
    ("out_of_range_age", "age", "range"),
    ("category_mix_device", "device", "drift"),
])
def test_samples_alert_on_planted_column(profile, name, col, reason):
    r = monitor(profile, load(name))
    assert r["status"] == "ALERT"
    assert set(r["alerts"]) == {col}
    assert reason in r["alerts"][col]


def test_missing_column_alerts(profile):
    t = load("clean")
    del t["channel"]
    r = monitor(profile, t)
    assert r["alerts"]["channel"] == ["column_missing"]


def test_extra_column_is_reported_not_alerted(profile):
    t = load("clean")
    t["coupon"] = ["x"] * len(t["age"])
    r = monitor(profile, t)
    assert r["stats"]["extra_columns"] == ["coupon"] and r["status"] == "OK"


def test_unparseable_numbers_count_as_invalid(profile):
    t = load("clean")
    t["credit_score"] = ["n/a" if i % 2 else "abc" for i in range(100)] + t["credit_score"][100:]
    s = check_batch(profile, t)["columns"]["credit_score"]
    assert s["n_unparseable"] == 50
    assert "range" in decide(check_batch(profile, t))["alerts"]["credit_score"]


def test_missing_tokens_are_missing_not_categories(profile):
    t = load("clean")
    t["device"] = ["NA"] * 10 + t["device"][10:]
    s = check_batch(profile, t)["columns"]["device"]
    assert s["new_share"] == 0


def test_threshold_override_changes_decision(profile):
    t = load("clean")
    st = check_batch(profile, t)
    assert decide(st)["status"] == "OK"
    loose = decide(st, {"numeric_rule": "psi", "psi_numeric": 0.0001})
    assert loose["status"] == "ALERT"


def test_case_change_is_a_new_category(profile):
    t = load("clean")
    t["country"] = [c.lower() for c in t["country"]]
    r = monitor(profile, t)
    assert "new_category" in r["alerts"]["country"]


def test_undeclared_range_learned_from_reference():
    ref = {"x": [str(v) for v in range(100)]}
    p = fit_reference(ref)
    lo, hi = p["columns"]["x"]["range"]
    assert lo == pytest.approx(-9.9) and hi == pytest.approx(108.9)
