"""R-vs-Python parity guard for TsAn, causal envelope, and PACF-sig lag detection.

Deterministic outputs (gear transforms, envelope bounds/clamping, admissibility,
gear selection, point estimate ``pi_hat``, and ``detect_lags`` / ``pacf_sig``)
are checked VALUE-WISE against the R ``tspredit`` reference (tol <= 1e-9).
The bootstrap standard error ``se`` of :func:`variance_exponent` is stochastic
(different RNGs across R and NumPy) and is checked under an agreeing-regime
bound. Reference ``develop/parity/an_ref.json`` is produced by
``develop/parity/an.R``. See ``develop/parity.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pytspredit as ts

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "an_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/an.R")
@pytest.mark.parametrize("gear", ["S", "L", "D"])
def test_tsan_gears_and_envelope_match_r(gear):
    ref = _load()
    w = ts.ts_data(np.asarray(ref["y_pos"], float), int(ref["sw"]))
    obj = ts.TsAn(horizon=1, gear=gear, margin=0.1, envelope=True).fit(w)
    tr = obj.transform(w)
    np.testing.assert_allclose(
        np.asarray(tr, float),
        np.asarray(ref["gear_tr"][gear], float),
        atol=1e-9,
        rtol=0,
        err_msg=f"TsAn gear={gear} transformed matrix differs from R",
    )
    clamped = obj.inverse_transform(tr, np.full(len(tr), 1000.0))
    np.testing.assert_allclose(
        np.asarray(clamped, float),
        np.asarray(ref["gear_clamped"][gear], float),
        atol=1e-9,
        rtol=0,
        err_msg=f"TsAn gear={gear} envelope-clamped forecast differs from R",
    )


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/an.R")
def test_tsan_auto_selection_and_diagnostics_match_r():
    ref = _load()
    y_pos = np.asarray(ref["y_pos"], float)
    y_tsd = np.asarray(ref["y_tsd"], float)
    w_pos = ts.ts_data(y_pos, int(ref["sw"]))

    assert ts.an_admissible(y_pos) is bool(ref["admissible_pos"])
    assert ts.an_admissible(y_tsd) is bool(ref["admissible_tsd"])

    pi_hat, se = ts.variance_exponent(y_pos, m=7)
    assert pi_hat == pytest.approx(float(ref["ve_pos_pi_hat"]), abs=1e-9)
    assert np.isfinite(se) and abs(se - float(ref["ve_pos_se"])) < 0.25

    assert ts.TsAn(horizon=1).fit(w_pos).gear == ref["auto_short_gear"]
    assert ts.TsAn(horizon=12).fit(w_pos).gear == ref["auto_long_gear"]


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/an.R")
def test_causal_envelope_functions_match_r():
    ref = _load()
    hist = np.asarray(ref["y_tsd"], float)[:30]
    lo, hi = ts.an_envelope_bounds(hist, horizon=3)
    np.testing.assert_allclose([lo, hi], np.asarray(ref["env_bounds"], float), atol=1e-9)
    clipped = ts.apply_an_envelope([-10.0, 0.2, 10.0], hist, horizon=3)
    np.testing.assert_allclose(clipped, np.asarray(ref["env_clipped"], float), atol=1e-9)


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/an.R")
def test_detect_lags_and_pacf_sig_match_r():
    ref = _load()
    y_tsd = np.asarray(ref["y_tsd"], float)
    expected_lags = ref["detect_lags_tsd"]
    if isinstance(expected_lags, int):
        expected_lags = [expected_lags]
    assert list(ts.detect_lags(y_tsd, max_lag=7)) == [int(v) for v in expected_lags]

    io = ts.ts_projection(ts.ts_data(y_tsd, int(ref["sw"])))
    lm = ts.TsLagmap(method="pacf_sig").fit(io.input, io.output)
    expected_sig = ref["pacf_sig_lags"]
    if isinstance(expected_sig, int):
        expected_sig = [expected_sig]
    assert [int(v) for v in lm.lags] == [int(v) for v in expected_sig]
