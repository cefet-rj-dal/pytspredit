"""Causal and numerical contract for the AN output envelope."""

import numpy as np
import pytest

from pytspredit import TsAnEnvelope


def test_horizon_bounds_and_projection():
    history = np.array([10.0, 11.0, 14.0, 13.0, 17.0])
    envelope = TsAnEnvelope().fit(history, horizon=2)
    # Observed two-step changes are 4, 2, 3; latest value is 17.
    assert (envelope.lower, envelope.upper, envelope.n_changes) == (19.0, 21.0, 3)
    assert envelope.project(25.0) == 21.0
    np.testing.assert_array_equal(envelope.project([18.0, 20.0, 22.0]), [19.0, 20.0, 21.0])


def test_future_value_cannot_change_bounds():
    past = [1.0, 2.0, 1.0, 3.0]
    first = TsAnEnvelope().fit(past, 1)
    assert (first.lower, first.upper) == (2.0, 5.0)
    # A future value may be scored later, but cannot enter the fit at this origin.
    assert first.project(1000.0) == 5.0


@pytest.mark.parametrize("history,horizon", [([1.0], 1), ([1.0, 2.0], 0),
                                             ([1.0, 2.0], 2), ([1.0, np.nan], 1),
                                             ([[1.0, 2.0]], 1)])
def test_invalid_fit(history, horizon):
    with pytest.raises(ValueError):
        TsAnEnvelope().fit(history, horizon)


def test_project_requires_fitted_finite_values():
    envelope = TsAnEnvelope()
    with pytest.raises(ValueError):
        envelope.project(1.0)
    envelope.fit([1.0, 2.0], 1)
    with pytest.raises(ValueError):
        envelope.project(np.inf)
