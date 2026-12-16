import math

import numpy as np
import pytest

from driftwatch.checks import kolmogorov_p, ks_2samp, missing_z, psi, wilson


def test_psi_zero_when_identical():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0.0


def test_psi_hand_computed():
    expected = (0.3 - 0.5) * math.log(0.3 / 0.5) + (0.7 - 0.5) * math.log(0.7 / 0.5)
    assert psi([0.5, 0.5], [0.3, 0.7]) == pytest.approx(expected)


def test_psi_handles_empty_bins_with_floor():
    v = psi([0.5, 0.5, 0.0], [0.4, 0.4, 0.2])
    assert math.isfinite(v) and v > 0.5  # a brand-new bin dominates


def test_ks_statistic_known_case():
    d, p = ks_2samp(np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0, 6.0]))
    assert d == pytest.approx(0.5)
    assert 0 < p <= 1


def test_ks_identical_samples():
    a = np.sort(np.random.default_rng(0).normal(size=500))
    d, p = ks_2samp(a, a.copy())
    assert d == 0.0 and p == 1.0


def test_kolmogorov_p_critical_value():
    # for large samples, D = 1.358 * sqrt((n+m)/(n m)) is the 5% critical value
    n = m = 100000
    d = 1.358 / math.sqrt(n * m / (n + m))
    assert kolmogorov_p(d, n, m) == pytest.approx(0.05, abs=0.002)


def test_kolmogorov_p_decreases_with_d():
    ps = [kolmogorov_p(d, 1000, 1000) for d in (0.01, 0.03, 0.06, 0.1)]
    assert ps == sorted(ps, reverse=True)


def test_ks_detects_shift_not_noise():
    rng = np.random.default_rng(1)
    ref = np.sort(rng.normal(size=5000))
    _, p_same = ks_2samp(ref, rng.normal(size=1000))
    _, p_shift = ks_2samp(ref, rng.normal(0.3, 1, size=1000))
    assert p_same > 0.01 and p_shift < 1e-6


def test_missing_z():
    assert missing_z(0.01, 0.01, 1000) == 0.0
    assert missing_z(0.0, 0.05, 1000) > 4


def test_wilson_interval():
    lo, hi = wilson(0, 72)
    assert lo == 0.0 and hi == pytest.approx(0.0507, abs=1e-4)
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi
