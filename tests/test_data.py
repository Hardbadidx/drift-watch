import numpy as np
import pytest

from driftwatch.data import (CATEGORICAL, COLUMNS, NUMERIC, SCHEMA_BOUNDS, apply_drift,
                             generate_clean_batch, generate_reference, read_csv, write_csv)


def test_reference_is_deterministic(reference):
    again = generate_reference()
    for c in COLUMNS:
        if c in NUMERIC:
            assert np.array_equal(reference[c], again[c], equal_nan=True)
        else:
            assert list(reference[c]) == list(again[c])


def test_reference_shape_and_types(reference):
    assert set(reference) == set(COLUMNS)
    assert all(len(v) == 10000 for v in reference.values())
    for c in NUMERIC:
        assert reference[c].dtype.kind == "f"
    for c in CATEGORICAL:
        assert reference[c].dtype == object


def test_reference_respects_schema(reference):
    for c, (lo, hi) in SCHEMA_BOUNDS.items():
        v = reference[c][~np.isnan(reference[c])]
        assert v.min() >= lo and v.max() <= hi


def test_base_missing_rates(reference):
    assert 0.005 < np.isnan(reference["customer_age"]).mean() < 0.015
    assert np.isnan(reference["order_value"]).mean() == 0


def test_order_value_follows_items(reference):
    r = np.corrcoef(reference["items"], np.log(reference["order_value"]))[0, 1]
    assert r > 0.2


def test_weekend_batches_differ_a_little():
    rng = np.random.default_rng(3)
    wd = generate_clean_batch(rng, 20000, "weekday")
    we = generate_clean_batch(rng, 20000, "weekend")
    assert np.median(we["order_value"]) > np.median(wd["order_value"])
    assert (we["device"] == "mobile").mean() > (wd["device"] == "mobile").mean()


@pytest.fixture
def batch():
    return generate_clean_batch(np.random.default_rng(5), 4000, "weekday")


def test_mean_shift(batch):
    out = apply_drift(batch, "mean_shift", "customer_age", 0.5, np.random.default_rng(0))
    sd = np.nanstd(batch["customer_age"])
    assert np.nanmean(out["customer_age"]) - np.nanmean(batch["customer_age"]) == pytest.approx(0.5 * sd, abs=0.5)


def test_scale_change(batch):
    out = apply_drift(batch, "scale_change", "delivery_km", 0.6, np.random.default_rng(0))
    assert np.nanstd(out["delivery_km"]) > 1.4 * np.nanstd(batch["delivery_km"])


def test_missing_spike(batch):
    out = apply_drift(batch, "missing_spike", "region", 0.25, np.random.default_rng(0))
    assert (out["region"] == "").mean() == pytest.approx(0.25, abs=0.03)


def test_unit_error(batch):
    out = apply_drift(batch, "unit_error", "delivery_km", 0.10, np.random.default_rng(0))
    assert (out["delivery_km"] > 500).mean() == pytest.approx(0.10, abs=0.02)


def test_category_drifts(batch):
    out = apply_drift(batch, "new_category", "payment_method", 0.10, np.random.default_rng(0))
    assert (out["payment_method"] == "crypto").mean() == pytest.approx(0.10, abs=0.02)
    out = apply_drift(batch, "category_shift", "device", 0.20, np.random.default_rng(0))
    assert (out["device"] == "tablet").mean() > (batch["device"] == "tablet").mean() + 0.15


def test_apply_drift_does_not_change_input(batch):
    before = batch["order_value"].copy()
    apply_drift(batch, "unit_error", "order_value", 0.5, np.random.default_rng(0))
    assert np.array_equal(before, batch["order_value"])


def test_unknown_drift_kind(batch):
    with pytest.raises(ValueError):
        apply_drift(batch, "nope", "items", 1, np.random.default_rng(0))


def test_csv_round_trip(tmp_path, batch):
    p = tmp_path / "b.csv"
    write_csv(batch, p, COLUMNS)
    back = read_csv(p)
    for c in NUMERIC:
        assert np.allclose(back[c], batch[c], equal_nan=True)
    for c in CATEGORICAL:
        assert list(back[c]) == list(batch[c])


def test_read_csv_non_number_counts_as_missing(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n1,x\nabc,y\n3,\n", encoding="utf-8")
    t = read_csv(p, numeric=["a"])
    assert np.isnan(t["a"][1]) and t["b"][2] == ""
    t2 = read_csv(p)  # inferred: 'abc' makes column a categorical
    assert t2["a"].dtype == object
