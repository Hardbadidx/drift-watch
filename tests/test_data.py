import numpy as np

from driftwatch import data


def test_reference_is_deterministic():
    a, b = data.reference(n=500), data.reference(n=500)
    assert a == b


def test_columns_and_valid_ranges():
    t = data.sample(np.random.default_rng(1), 3000)
    assert list(t) == data.COLUMNS
    for c, spec in data.SCHEMA.items():
        if spec["type"] == "numeric":
            x = t[c][~np.isnan(t[c])]
            assert x.min() >= spec.get("min", -np.inf) and x.max() <= spec.get("max", np.inf)


def test_dev_set_composition():
    labels = [lab for lab, _ in data.dev_batches(n_rows=50)]
    assert len(labels) == 200
    assert sum(lab["kind"] == "clean" for lab in labels) == 80
    for lab in labels:
        if lab["kind"] != "clean":
            assert lab["column"] in data.columns_for(lab["kind"])


def test_apply_drift_mean_shift_moves_mean():
    rng = np.random.default_rng(3)
    t = data.sample(rng, 4000)
    before = np.nanmean(t["credit_score"])
    data.apply_drift(rng, t, "mean_shift", "credit_score", 1.0)
    assert np.nanmean(t["credit_score"]) - before > 50


def test_apply_drift_new_category_share():
    rng = np.random.default_rng(4)
    t = data.sample(rng, 2000)
    data.apply_drift(rng, t, "new_category", "device", 0.05)
    assert (t["device"] == "smart_tv").sum() == 100
