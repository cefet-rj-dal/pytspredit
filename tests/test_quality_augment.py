"""R-vs-Python parity guard for the TsAug* family (hardening pass).

Deterministic augmenters (``none``, ``flip``, ``stretch``, ``shrink``,
``wormhole``) are compared VALUE-WISE against R ``tspredit`` (tol <= 1e-9).
Stochastic augmenters (``jitter``, ``awareness``, ``awaresmooth``) are
evidenced under an agreeing regime (exact output shape, exact learned jitter
noise scale ``sd``, target preservation, and finiteness).
Reference ``develop/parity/augment_ref.json`` is produced by
``develop/parity/augment.R``. See ``develop/parity.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pytspredit as ts

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "augment_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


_DET_BUILDERS = {
    "none": lambda: ts.TsAugNone(),
    "flip": lambda: ts.TsAugFlip(),
    "stretch": lambda: ts.TsAugStretch(),
    "shrink": lambda: ts.TsAugShrink(),
    "wormhole": lambda: ts.TsAugWormhole(),
}


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/augment.R")
@pytest.mark.parametrize("name", _load()["det_names"] if _REF.exists() else [])
def test_deterministic_augmenters_match_r(name):
    ref = _load()
    w = ts.ts_data(np.asarray(ref["input"], float), int(ref["sw"]))
    got = np.asarray(_DET_BUILDERS[name]().fit(w).transform(w), float)
    expected = np.asarray(ref["det"][name], float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0)


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/augment.R")
def test_stochastic_augmenters_agreeing_regime_matches_r():
    ref = _load()
    w = ts.ts_data(np.asarray(ref["input"], float), int(ref["sw"]))
    orig = np.asarray(w, float)

    jit = ts.TsAugJitter(random_state=1).fit(w)
    jit_tr = np.asarray(jit.transform(w), float)
    assert jit_tr.shape == (int(ref["jitter"]["nrow"]), int(ref["jitter"]["ncol"]))
    assert jit.sd == pytest.approx(float(ref["jitter"]["sd"]), abs=1e-9)
    np.testing.assert_allclose(jit_tr[: len(orig)], orig, atol=1e-9)
    np.testing.assert_allclose(jit_tr[len(orig):, -1], orig[:, -1], atol=1e-9)

    aw = ts.TsAugAwareness(factor=1, random_state=1).fit(w)
    aw_tr = np.asarray(aw.transform(w), float)
    assert aw_tr.shape == (int(ref["awareness"]["nrow"]), int(ref["awareness"]["ncol"]))
    assert np.isfinite(aw_tr).all()
    np.testing.assert_allclose(aw_tr[: len(orig)], orig, atol=1e-9)

    aws = ts.TsAugAwaresmooth(factor=1, random_state=1).fit(w)
    aws_tr = np.asarray(aws.transform(w), float)
    assert aws_tr.shape == (int(ref["awaresmooth"]["nrow"]), int(ref["awaresmooth"]["ncol"]))
    assert np.isfinite(aws_tr).all()
    np.testing.assert_allclose(aws_tr[: len(orig)], orig, atol=1e-9)
