"""Contract for the variance-stabilizing 'stab' AN operator (asinh knee)."""

import numpy as np

import pytspredit as ts


def _win(rows):
    return np.asarray(rows, dtype=float)


def test_stab_roundtrip():
    w = _win([np.arange(1.0, 11.0), np.linspace(5.0, 50.0, 10), np.arange(-3.0, 7.0)])
    for kw in ({"operation": "stab"},
               {"operation": "stab", "stab_pi": 1.0},
               {"operation": "stab", "stab_pi": 0.0}):
        n = ts.TsNormAn(outliers=None, nw=7, **kw).fit(w)
        tr = n.transform(w)
        back = np.asarray(n.inverse_transform(tr), dtype=float)
        np.testing.assert_allclose(back, w, atol=1e-7, err_msg=str(kw))


def test_stab_subtract_limit_at_pi_zero():
    # pi=0 -> knee a=R0 (large) -> forward ~ (z - center): the subtract limit.
    w = _win([np.arange(1.0, 11.0)])
    n = ts.TsNormAn(outliers=None, nw=7, operation="stab", stab_pi=0.0).fit(w)
    center, scale = n._reference(w)
    forward = n._forward(w, center, scale)
    np.testing.assert_allclose(forward, w - center[:, None], rtol=1e-3, atol=1e-3)


def test_stab_finite_and_reversible_near_zero():
    # A window near/through zero makes classic `divide` explode; stab stays finite.
    w = _win([[0.0, 1e-9, -1e-9, 2e-9, 0.0, 1e-9, -2e-9]])
    n = ts.TsNormAn(outliers=None, nw=7, operation="stab", stab_pi=1.0).fit(w)
    tr = np.asarray(n.transform(w), dtype=float)
    assert np.isfinite(tr).all()
    back = np.asarray(n.inverse_transform(tr), dtype=float)
    np.testing.assert_allclose(back, w, atol=1e-7)


def test_stab_estimates_variance_exponent():
    # Multiplicative windows (sd grows with level) -> estimated pi in (0, 1].
    rng = np.random.default_rng(0)
    levels = np.linspace(10.0, 500.0, 60)
    windows = np.array([lvl + 0.1 * lvl * rng.standard_normal(7) for lvl in levels])
    n = ts.TsNormAn(outliers=None, nw=7, operation="stab").fit(windows)
    assert 0.0 < n.pi_ <= 1.0
