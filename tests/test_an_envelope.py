"""Causal and numerical contract for the AN output envelope."""

import numpy as np
import pytest

from pytspredit import an_envelope_bounds, apply_an_envelope


def test_horizon_bounds_and_projection():
    history = np.array([10.0, 11.0, 14.0, 13.0, 17.0])
    lower, upper = an_envelope_bounds(history, horizon=2)
    # Observed two-step changes are 4, 2, 3; latest value is 17.
    assert (lower, upper) == (19.0, 21.0)
    assert apply_an_envelope(25.0, history, 2) == 21.0
    np.testing.assert_array_equal(
        apply_an_envelope([18.0, 20.0, 22.0], history, 2), [19.0, 20.0, 21.0]
    )


def test_future_value_cannot_change_bounds():
    past = [1.0, 2.0, 1.0, 3.0]
    assert an_envelope_bounds(past, 1) == (2.0, 5.0)
    # A future value may be scored later, but cannot enter the bounds here.
    assert apply_an_envelope(1000.0, past, 1) == 5.0


@pytest.mark.parametrize("history,horizon", [([1.0], 1), ([1.0, 2.0], 0),
                                             ([1.0, 2.0], 2), ([1.0, np.nan], 1),
                                             ([[1.0, 2.0]], 1)])
def test_invalid_bounds(history, horizon):
    with pytest.raises((ValueError, TypeError)):
        an_envelope_bounds(history, horizon)


def test_project_requires_finite_prediction():
    with pytest.raises(ValueError):
        apply_an_envelope(np.inf, [1.0, 2.0], 1)
