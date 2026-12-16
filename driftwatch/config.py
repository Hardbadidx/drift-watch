"""Alert thresholds. The tuned values were chosen on the dev set only by
eval/tune.py (rule fixed in advance: catch the most planted drifts while
keeping the false-alarm rate on clean dev batches at or below 5%), then frozen
before the held-out set was written. See eval/tuning_grid.json."""

THRESHOLDS = {
    # numeric distribution drift: alert when PSI >= psi_alert, or when the KS
    # test is significant (p < ks_alpha) AND the gap is large enough (D >= ks_dmin)
    "psi_alert": 0.25,
    "ks_alpha": 0.001,
    "ks_dmin": 0.08,
    "psi_warn": 0.1,
    # categorical drift
    "cat_psi_alert": 0.05,
    "new_cat_share": 0.005,
    # data quality
    "missing_min_increase": 0.01,
    "missing_z": 4.0,
    "range_share": 0.01,
    "range_min_count": 3,
}
