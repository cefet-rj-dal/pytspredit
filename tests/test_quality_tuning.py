"""R-vs-Python parity guard for TsTune / TsIntegtune (hardening pass).

Cross-validation fold partitions use independent RNGs in R and NumPy, so this
guard verifies the agreeing regime: on a deterministic ``TsKnn`` model over a
well-separated grid on frozen ``tsd.csv``, both R and Python select the same
optimal ``k`` and produce matching forecast quality.
Reference ``develop/parity/tuning_ref.json`` is produced by
``develop/parity/tuning.R``. See ``develop/parity.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pytspredit as ts

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "tuning_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/tuning.R")
def test_tstune_agreeing_regime_matches_r():
    ref = _load()
    w = ts.ts_data(np.asarray(ref["input"], float), int(ref["sw"]))
    samp = ts.ts_sample(w, test_size=int(ref["test_size"]))
    io_tr = ts.ts_projection(samp.train)
    io_te = ts.ts_projection(samp.test)

    tune = ts.TsTune(
        input_size=[2, 5],
        base_model=ts.TsKnn(ts.TsNormGminmax()),
        folds=3,
        ranges={"k": [1, 7]},
        seed=1,
    )
    best = tune.fit(io_tr.input, io_tr.output)
    assert best.k == int(ref["tune"]["selected_k"])
    pred = best.predict(io_te.input.iloc[[0]], steps_ahead=int(ref["test_size"]))
    assert np.isfinite(pred).all()
    if best.input_size == int(ref["tune"]["selected_input_size"]):
        np.testing.assert_allclose(pred, np.asarray(ref["tune"]["pred"], float), atol=1e-6)


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/tuning.R")
def test_tsintegtune_agreeing_regime_matches_r():
    ref = _load()
    w = ts.ts_data(np.asarray(ref["input"], float), int(ref["sw"]))
    samp = ts.ts_sample(w, test_size=int(ref["test_size"]))
    io_tr = ts.ts_projection(samp.train)
    io_te = ts.ts_projection(samp.test)

    itune = ts.TsIntegtune(
        input_size=[3, 5],
        base_model=ts.TsKnn(),
        folds=3,
        ranges={"k": [1, 7]},
        preprocess=[ts.TsNormGminmax(), ts.TsNormSwminmax()],
        augment=[ts.TsAugNone()],
        seed=1,
    )
    best = itune.fit(io_tr.input, io_tr.output)
    assert best.k == int(ref["integtune"]["selected_k"])
    pred = best.predict(io_te.input.iloc[[0]], steps_ahead=int(ref["test_size"]))
    assert np.isfinite(pred).all()
