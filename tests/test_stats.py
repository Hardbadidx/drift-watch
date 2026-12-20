import numpy as np
import pytest

from driftwatch.stats import kolmogorov_sf, ks_2samp, psi, wilson


def test_psi_identical_is_zero():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)


def test_psi_hand_computed():
    r, c = [0.5, 0.5], [0.6, 0.4]
    expected = (0.6 - 0.5) * np.log(0.6 / 0.5) + (0.4 - 0.5) * np.log(0.4 / 0.5)
    assert psi(r, c) == pytest.approx(expected)


def test_psi_empty_bin_is_finite():
    assert np.isfinite(psi([0.5, 0.5, 0.0], [0.4, 0.4, 0.2]))


def test_ks_identical_samples():
    x = np.arange(100.0)
    d, p = ks_2samp(x, x)
    assert d == 0 and p == 1.0


def test_ks_matches_scipy_asymptotic():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    a, b = np.sort(rng.normal(0, 1, 3000)), rng.normal(0.1, 1, 800)
    d, p = ks_2samp(a, b)
    ref = stats.ks_2samp(a, b, method="asymp")
    assert d == pytest.approx(ref.statistic)
    assert p == pytest.approx(ref.pvalue, rel=0.25, abs=1e-3)


def test_kolmogorov_known_value():
    # P(K > 1.36) is about 0.05 (the classic 5% critical value)
    assert kolmogorov_sf(1.36) == pytest.approx(0.049, abs=0.002)


def test_wilson_interval():
    lo, hi = wilson(0, 80)
    assert lo == 0 and 0.04 < hi < 0.05
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
