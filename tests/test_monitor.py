import json

import numpy as np
import pytest

from driftwatch.config import THRESHOLDS
from driftwatch.data import apply_drift, generate_clean_batch
from driftwatch.monitor import check_batch


def clean(seed=11, n=2000, day="weekday"):
    return generate_clean_batch(np.random.default_rng(seed), n, day)


def test_clean_batches_pass(profile):
    for seed in range(5):
        rep = check_batch(profile, clean(seed))
        assert rep["status"] == "ok", rep["alert_columns"]


@pytest.mark.parametrize("kind,col,mag,reason", [
    ("mean_shift", "customer_age", 0.5, "distribution shift"),
    ("scale_change", "order_value", 0.6, "distribution shift"),
    ("missing_spike", "delivery_km", 0.25, "missing values up"),
    ("unit_error", "delivery_km", 0.02, "valid range"),
    ("unit_error", "order_value", 0.10, "usual range"),
    ("category_shift", "region", 0.20, "category mix changed"),
    ("new_category", "payment_method", 0.03, "unseen values"),
])
def test_large_drifts_are_caught_on_the_right_column(profile, kind, col, mag, reason):
    b = apply_drift(clean(), kind, col, mag, np.random.default_rng(0))
    rep = check_batch(profile, b)
    assert rep["alert_columns"] == [col]
    assert any(reason in r for r in rep["columns"][col]["reasons"])


def test_missing_and_extra_columns(profile):
    b = clean()
    del b["hour"]
    b["coupon_code"] = np.array(["x"] * len(b["items"]), dtype=object)
    rep = check_batch(profile, b)
    assert rep["missing_columns"] == ["hour"] and rep["extra_columns"] == ["coupon_code"]
    assert rep["columns"]["hour"]["status"] == "alert"


def test_empty_batch_is_an_alert(profile):
    b = {k: v[:0] for k, v in clean().items()}
    rep = check_batch(profile, b)
    assert rep["status"] == "alert" and rep["problems"] == ["batch has no rows"]


def test_numbers_sent_as_text_are_converted(profile):
    b = clean()
    b["items"] = np.array([str(int(v)) for v in b["items"]], dtype=object)
    assert check_batch(profile, b)["columns"]["items"]["status"] == "ok"


def test_threshold_override(profile):
    b = apply_drift(clean(), "mean_shift", "customer_age", 0.25, np.random.default_rng(0))
    assert "customer_age" in check_batch(profile, b)["alert_columns"]
    off = {"psi_alert": 99, "ks_alpha": 0.0}
    assert "customer_age" not in check_batch(profile, b, off)["alert_columns"]


def test_profile_is_json_and_round_trips(profile):
    again = json.loads(json.dumps(profile))
    b = apply_drift(clean(), "new_category", "region", 0.05, np.random.default_rng(0))
    assert check_batch(again, b) == check_batch(profile, b)


def test_profile_contents(profile):
    s = profile["columns"]["order_value"]
    assert s["type"] == "numeric" and len(s["ks_sample"]) == 5000
    assert len(s["ref_shares"]) == len(s["edges"]) + 1
    assert sum(s["ref_shares"]) == pytest.approx(1, abs=1e-5)
    c = profile["columns"]["payment_method"]
    assert c["categories"][0] == "card" and sum(c["ref_shares"]) == pytest.approx(1, abs=1e-5)


def test_thresholds_match_tuning_result():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "eval", "tuning_grid.json"), encoding="utf-8") as f:
        chosen = json.load(f)["chosen"]["thresholds"]
    for k, v in chosen.items():
        assert THRESHOLDS[k] == v
