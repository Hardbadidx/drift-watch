"""Settings for Drift Watch.

THRESHOLDS were chosen on the dev batches only (see eval/tune.py and
eval/tuning_results.json) and then frozen: their SHA-256 hash is in
eval/FROZEN.txt and a test fails if this file changes.
"""

# Fixed design constants (not tuned)
N_BINS = 10              # quantile bins for numeric PSI
PSI_EPS = 1e-4           # floor for empty bins so log() stays finite
RANGE_MARGIN = 0.10      # undeclared limits: reference min/max widened by 10% of the span
MISSING_Z = 3.0          # missing-rate rise must also exceed 3 binomial standard errors
MISSING_TOKENS = ("", "na", "nan", "null", "none", "n/a")

# Tuned on dev, then frozen
THRESHOLDS = {
    "numeric_rule": "both",   # "psi", "ks" or "both" (PSI and KS must agree)
    "psi_numeric": 0.15,
    "ks_alpha": 0.001,        # family-wise; divided by the number of numeric columns
    "psi_categorical": 0.05,
    "missing_abs": 0.05,      # absolute rise in missing share
    "range_share": 0.01,      # share of values outside the valid range (or unparseable)
    "new_category_share": 0.01,
}
