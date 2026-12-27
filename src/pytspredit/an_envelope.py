"""Causal output envelope for adaptive normalization forecasts."""

from __future__ import annotations

import numpy as np

__all__ = ["TsAnEnvelope"]


class TsAnEnvelope:
    """Project forecasts onto observed historical changes at a chosen horizon.

    At origin ``t``, the admissible output is ``y[t] + [min(d), max(d)]``, where
    ``d = y[s+h] - y[s]`` and both observations are already in ``history``.
    The projection does not fit a forecasting model and does not claim nominal
    prediction-interval coverage. Apply it after inverse normalization, in the
    original units of the series. Fit anew at each forecast origin.

    Parameters:
        None. Call :meth:`fit` with the available history and horizon.

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL,
          Mattoso M (2010). Adaptive Normalization: A novel data normalization
          approach for non-stationary time series. IJCNN.
          doi:10.1109/IJCNN.2010.5596746

    Porting:
        No R counterpart yet. Fidelity: adapted from the causal horizon
        envelope evaluated in the IJCNN adaptive-normalization study.
    """

    def __init__(self) -> None:
        self.lower: float | None = None
        self.upper: float | None = None
        self.n_changes: int = 0
        self.horizon: int | None = None

    def fit(self, history, horizon: int) -> TsAnEnvelope:
        """Estimate bounds from observed values only; ``horizon`` is in steps."""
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
        self.lower = lower
        self.upper = upper
        self.n_changes = len(changes)
        self.horizon = int(horizon)
        return self

    def project(self, prediction):
        """Clip scalar or array forecasts, preserving their original shape."""
        if self.lower is None or self.upper is None:
            raise ValueError("fit must be called before project")
        values = np.asarray(prediction, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("prediction must be finite")
        clipped = np.clip(values, self.lower, self.upper)
        return float(clipped) if clipped.ndim == 0 else clipped
