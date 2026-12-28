"""Contract for the AN-shift gearbox (TsAn) and its parts."""
from __future__ import annotations

import numpy as np
import pytest

import pytspredit as ts


def _windows(series, sw=10):
    return ts.ts_data(np.asarray(series, dtype=float), sw)


# -- gear selection -------------------------------------------------------
def test_choose_gear_rules():
    # long horizon always the last-value gear
    assert ts.choose_gear(6, pi_hat=2.0, se=0.1, admissible=True) == "L"
    assert ts.choose_gear(2, pi_hat=2.0, se=0.1, admissible=True) == "L"
    # short horizon, confidently multiplicative + admissible -> divide
    assert ts.choose_gear(1, pi_hat=2.0, se=0.1, admissible=True) == "D"
    # short horizon but not confident -> subtract
    assert ts.choose_gear(1, pi_hat=1.2, se=0.5, admissible=True) == "S"
    # short horizon, confident but inadmissible -> subtract
    assert ts.choose_gear(1, pi_hat=2.0, se=0.1, admissible=False) == "S"


def test_variance_exponent_multiplicative():
    rng = np.random.default_rng(0)
    level = np.exp(np.linspace(np.log(10.0), np.log(400.0), 300))
    series = level + level * 0.1 * rng.standard_normal(level.size)
    pi_hat, se = ts.variance_exponent(series, m=7)
    assert pi_hat > 0.5  # dispersion clearly grows with the level
    assert np.isfinite(se)


def test_variance_exponent_short_series_is_unreachable():
    pi_hat, se = ts.variance_exponent(np.arange(10.0), m=7)
    assert (pi_hat, se) == (0.0, 9.9)  # makes the "D" gear unreachable


def test_admissible():
    assert ts.an_admissible(np.linspace(1.0, 5.0, 50)) is True
    assert ts.an_admissible(np.array([1.0, -2.0, 3.0])) is False  # crosses zero
    near_zero = np.r_[np.full(40, 10.0), 1e-4]  # a point hugging zero
    assert ts.an_admissible(near_zero) is False


# -- successor-margin calibration ----------------------------------------
def test_margin_maps_successors_inside_band():
    rng = np.random.default_rng(1)
    series = np.cumsum(rng.standard_normal(200)) + 50.0
    w = _windows(series)
    wa = np.asarray(w, dtype=float)
    known_next = wa[:, -1]  # aligned successors (stand-in)
    prep = ts.TsNormAnMargin(known_next, margin=0.1, outliers=None,
                             operation="subtract", scale="sd")
    prep.fit(w)
    center, scale = prep._reference(wa)
    successor = prep._forward(known_next, center, scale)
    pos = (successor - prep.gmin) / prep.grange
    assert pos.min() >= 0.1 - 1e-9
    assert pos.max() <= 0.9 + 1e-9


def test_margin_alignment_check():
    w = _windows(np.arange(60.0))
    with pytest.raises(ValueError):
        ts.TsNormAnMargin(np.zeros(3), outliers=None).fit(w)


# -- the gearbox ----------------------------------------------------------
@pytest.mark.parametrize("gear", ["S", "L", "D"])
def test_gear_roundtrip(gear):
    rng = np.random.default_rng(2)
    series = np.cumsum(rng.standard_normal(200)) + 100.0
    w = _windows(series)
    shift = ts.TsAn(horizon=1, gear=gear)
    shift.fit(w)
    tr = shift.transform(w)
    back = np.asarray(shift.inverse_transform(tr), dtype=float)
    np.testing.assert_allclose(back, np.asarray(w, dtype=float), atol=1e-6)
    assert shift.gear == gear


def test_gear_selected_from_series():
    rng = np.random.default_rng(3)
    level = np.linspace(20.0, 200.0, 300)
    series = level + level * 0.05 * rng.standard_normal(level.size)
    assert ts.TsAn(horizon=1, series=series).gear in ("S", "D")
    assert ts.TsAn(horizon=12, series=series).gear == "L"


def test_gearbox_requires_a_selector():
    with pytest.raises(ValueError):
        ts.TsAn(horizon=1)  # no gear, no series, no diagnostics


def test_clamp_uses_causal_envelope():
    series = np.cumsum(np.ones(40)) + np.sin(np.arange(40))  # drifting
    history = series[:30]
    shift = ts.TsAn(horizon=3, gear="S")
    lo, hi = shift.envelope_bounds(history)
    assert lo <= hi
    assert shift.clamp(1e6, history) == pytest.approx(hi)
    assert shift.clamp(-1e6, history) == pytest.approx(lo)
    assert lo <= shift.clamp(history[-1], history) <= hi


# -- automatic lag detection ---------------------------------------------
def test_detect_lags_finds_lag_one_and_respects_window_ceiling():
    rng = np.random.default_rng(5)
    ar1 = np.zeros(400)
    for t in range(1, ar1.size):
        ar1[t] = 0.8 * ar1[t - 1] + rng.standard_normal()
    lags = ts.detect_lags(ar1, max_lag=7)
    assert 1 in lags
    assert max(lags) <= 7  # ceiling is the window, not a fixed number


def test_detect_lags_fallback_when_unresolvable():
    assert ts.detect_lags(np.arange(4.0), max_lag=7) == (1,)


def test_automatic_lag_detection_default_on_and_bounded_by_window():
    rng = np.random.default_rng(6)
    series = np.cumsum(rng.standard_normal(300)) + 10.0
    shift = ts.TsAn(horizon=1, series=series, gear="S", m=7)
    assert shift.automatic_lag_detection is True
    assert shift.lags is not None and max(shift.lags) <= 7


def test_automatic_lag_detection_can_be_disabled():
    rng = np.random.default_rng(7)
    series = np.cumsum(rng.standard_normal(300)) + 10.0
    shift = ts.TsAn(horizon=1, series=series, gear="S",
                    automatic_lag_detection=False)
    assert shift.lags is None


def test_known_next_gear_is_margin_calibrated():
    rng = np.random.default_rng(4)
    series = np.cumsum(rng.standard_normal(200)) + 80.0
    w = _windows(series)
    shift = ts.TsAn(horizon=1, gear="S", known_next=np.asarray(w, dtype=float)[:, -1])
    shift.fit(w)
    assert isinstance(shift.prep, ts.TsNormAnMargin)
    back = np.asarray(shift.inverse_transform(shift.transform(w)), dtype=float)
    np.testing.assert_allclose(back, np.asarray(w, dtype=float), atol=1e-6)
