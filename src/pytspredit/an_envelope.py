"""Causal output envelope for adaptive normalization forecasts.

Theory:
    At a forecast origin ``t`` and horizon ``h``, the admissible output is
    ``y[t] + [min(d), max(d)]`` where ``d = y[s+h] - y[s]`` ranges over the
    observed historical ``h``-step changes (``s + h <= t``). Projecting a
    forecast onto this interval bounds post-inversion extrapolation using only
    observed information. It does not fit a forecasting model and does not claim
    nominal prediction-interval coverage. Apply it after inverse normalization,
    in the original units of the series, recomputing it at each origin.

References:
    - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
      (2010). Adaptive Normalization: A novel data normalization approach for
      non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

Porting:
    Mirrors ``ts_an_envelope.R``. Fidelity: exact.
"""

from __future__ import annotations

import numpy as np

__all__ = ["an_envelope_bounds", "apply_an_envelope"]


def an_envelope_bounds(history, horizon: int) -> tuple[float, float]:
    """Return ``(lower, upper)`` admissible bounds from observed values only.

    ``horizon`` is in steps and must be a positive integer smaller than the
    length of ``history``. Uses only ``history`` (causal); a future value may be
    scored later but cannot enter the bounds at this origin.

    Parameters:
        history: One-dimensional finite numeric series up to the forecast origin.
        horizon (int): Forecast horizon in steps (``1 <= horizon < len(history)``).

    Returns:
        tuple[float, float]: ``(lower, upper)`` empirical causal bounds.

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

    Porting:
        Mirrors ``ts_an_envelope.R``. Fidelity: exact.
    """
    values = np.asarray(history, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("history must be a finite one-dimensional series")
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool):
        raise TypeError("horizon must be an integer smaller than history")
    if not 1 <= horizon < len(values):
        raise ValueError("horizon must be an integer smaller than history")
    changes = values[horizon:] - values[:-horizon]
    lower = float(values[-1] + changes.min())
    upper = float(values[-1] + changes.max())
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError("invalid historical envelope")
    return lower, upper


def apply_an_envelope(prediction, history, horizon: int):
    """Clip scalar or array forecasts onto the causal envelope, keeping shape.

    Parameters:
        prediction: Scalar or array of inverted forecasts in original units.
        history: One-dimensional finite numeric series up to the forecast origin.
        horizon (int): Forecast horizon in steps.

    Returns:
        float | numpy.ndarray: Clipped forecast with the same shape as ``prediction``.

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

    Porting:
        Mirrors ``ts_an_envelope.R``. Fidelity: exact.
    """
    lower, upper = an_envelope_bounds(history, horizon)
    values = np.asarray(prediction, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("prediction must be finite")
    clipped = np.clip(values, lower, upper)
    return float(clipped) if clipped.ndim == 0 else clipped
