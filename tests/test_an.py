"""Contract for the AN-shift gearbox (TsAn) and Experiment Line integration."""
from __future__ import annotations

import numpy as np
import pytest

import pytspredit as ts


def _windows(series, sw=10):
    return ts.ts_data(np.asarray(series, dtype=float), sw)


# -- gear selection -------------------------------------------------------
def test_choose_gear_rules():
    assert ts.choose_gear(6, pi_hat=2.0, se=0.1, admissible=True) == "L"
    assert ts.choose_gear(2, pi_hat=2.0, se=0.1, admissible=True) == "L"
    assert ts.choose_gear(1, pi_hat=2.0, se=0.1, admissible=True) == "D"
    assert ts.choose_gear(1, pi_hat=1.2, se=0.5, admissible=True) == "S"
    assert ts.choose_gear(1, pi_hat=2.0, se=0.1, admissible=False) == "S"


def test_variance_exponent_multiplicative():
    rng = np.random.default_rng(0)
    level = np.exp(np.linspace(np.log(10.0), np.log(400.0), 300))
    series = level + level * 0.1 * rng.standard_normal(level.size)
    pi_hat, se = ts.variance_exponent(series, m=7)
    assert pi_hat > 0.5
    assert np.isfinite(se)


def test_variance_exponent_short_series_is_unreachable():
    pi_hat, se = ts.variance_exponent(np.arange(10.0), m=7)
    assert (pi_hat, se) == (0.0, 9.9)


def test_admissible():
    assert ts.an_admissible(np.linspace(1.0, 5.0, 50)) is True
    assert ts.an_admissible(np.array([1.0, -2.0, 3.0])) is False
    near_zero = np.r_[np.full(40, 10.0), 1e-4]
    assert ts.an_admissible(near_zero) is False


# -- shared TsAbstractAn margin & causal envelope -------------------------
def test_margin_maps_one_step_successors_inside_band():
    rng = np.random.default_rng(1)
    series = np.cumsum(rng.standard_normal(200)) + 50.0
    w = _windows(series)
    wa = np.asarray(w, dtype=float)
    prep = ts.TsNormAn(outliers=None, operation="subtract", scale="sd", margin=0.1)
    prep.fit(w)
    center, scale = prep._reference(wa)
    successor = prep._forward(wa[1:, -1], center[:-1], scale[:-1])
    pos = (successor - prep.gmin) / prep.grange
    assert pos.min() >= 0.1 - 1e-9
    assert pos.max() <= 0.9 + 1e-9


def test_envelope_clamps_inverted_forecasts_automatically():
    series = np.cumsum(np.ones(40)) + np.sin(np.arange(40))
    w = _windows(series, sw=8)
    prep = ts.TsNormAn(outliers=None, operation="subtract", margin=0.1, envelope=True).fit(w)
    tr = prep.transform(w)
    assert "an_origin" in tr.attrs
    extreme_hi = np.full(len(tr), 1e6)
    extreme_lo = np.full(len(tr), -1e6)
    out_hi = prep.inverse_transform(tr, extreme_hi)
    out_lo = prep.inverse_transform(tr, extreme_lo)
    origins = np.asarray(w, dtype=float)[:, -1]
    np.testing.assert_allclose(out_hi, origins + prep.max_change_, atol=1e-9)
    np.testing.assert_allclose(out_lo, origins + prep.min_change_, atol=1e-9)


# -- TsAn gearbox (Experiment Line compliant) -----------------------------
@pytest.mark.parametrize("gear", ["S", "L", "D"])
def test_gear_roundtrip(gear):
    rng = np.random.default_rng(2)
    series = np.cumsum(rng.standard_normal(200)) + 100.0
    w = _windows(series)
    shift = ts.TsAn(horizon=1, gear=gear).fit(w)
    tr = shift.transform(w)
    back = np.asarray(shift.inverse_transform(tr), dtype=float)
    np.testing.assert_allclose(back, np.asarray(w, dtype=float), atol=1e-6)
    assert shift.gear == gear


def test_gear_selected_causally_in_fit():
    rng = np.random.default_rng(3)
    level = np.linspace(20.0, 200.0, 300)
    series = level + level * 0.05 * rng.standard_normal(level.size)
    w = _windows(series, sw=10)
    short = ts.TsAn().fit(w)
    long_ = ts.TsAn(horizon=12).fit(w)
    assert short.gear in ("S", "D")
    assert long_.gear == "L"
    assert short.margin == 0.1
    assert short.envelope is True


def test_tsan_default_constructor_requires_no_data():
    shift = ts.TsAn()
    assert shift.horizon == 1
    assert shift.margin == 0.1
    assert shift.envelope is True
    assert shift.gear is None


def test_clamp_uses_causal_envelope():
    series = np.cumsum(np.ones(40)) + np.sin(np.arange(40))
    history = series[:30]
    shift = ts.TsAn(horizon=3, gear="S")
    lo, hi = shift.envelope_bounds(history)
    assert lo <= hi
    assert shift.clamp(1e6, history) == pytest.approx(hi)
    assert shift.clamp(-1e6, history) == pytest.approx(lo)
    assert lo <= shift.clamp(history[-1], history) <= hi


# -- Experiment Line integration: TsRegSW & TsIntegtune -------------------
def test_tsan_inside_tsregsw_one_step_and_feedback():
    y = ts.datasets.tsd()["y"].to_numpy()
    w = ts.ts_data(y, 10)
    samp = ts.ts_sample(w, test_size=5)
    io_tr = ts.ts_projection(samp.train)
    io_te = ts.ts_projection(samp.test)

    model = ts.TsKnn(
        preprocess=ts.TsAn(),
        input_map=ts.TsLagmap(method="pacf_sig"),
    ).fit(io_tr.input, io_tr.output)

    pred1 = model.predict(io_te.input, steps_ahead=1)
    assert pred1.shape == (5,)
    assert np.isfinite(pred1).all()

    pred5 = model.predict(io_te.input.iloc[[0]], steps_ahead=5)
    assert pred5.shape == (5,)
    assert np.isfinite(pred5).all()


def test_tsan_inside_tsintegtune():
    y = ts.datasets.tsd()["y"].to_numpy()
    w = ts.ts_data(y, 10)
    io = ts.ts_projection(w)

    tune = ts.TsIntegtune(
        input_size=[3, 5],
        base_model=ts.TsKnn(),
        folds=3,
        ranges={"k": [1, 3]},
        preprocess=[ts.TsNormGminmax(), ts.TsNormAn(), ts.TsAn()],
    )
    best = tune.fit(io.input, io.output)
    pred = best.predict(io.input.iloc[[0]], steps_ahead=3)
    assert pred.shape == (3,)
    assert np.isfinite(pred).all()
