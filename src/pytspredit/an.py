"""AN-shift: a causal, horizon-aware gearbox over the adaptive operators.

Theory:
    AN-shift ("câmbio") treats the choice of adaptive operator as a discrete
    gear selected causally during :meth:`~TsAn.fit`, instead of a continuous
    blend. Three corner gears cover the regimes the adaptive family spans:

    - ``"S"`` (subtract): recenter by the windowed mean, no scale division; the
      safe additive gear for short horizons and homoscedastic series.
    - ``"L"`` (lastvalue): center on the last observation and scale by the MAD
      of recent first differences (``softdivide``/``diff_mad``, ``lambda=0``);
      the long-horizon gear, where the last value is the best causal anchor.
    - ``"D"`` (soft divide): the variance-stabilizing ``stab`` operator forced
      to its multiplicative corner (``stab_pi=1``), i.e. a saturating divide
      that stays finite near zero; engaged only where division earns its keep.

    During ``fit(data)``, the causal 1-D training series is reconstructed from
    the sliding-window matrix ``data`` and the gear is chosen causally
    (:func:`choose_gear`) from ``horizon``, the admissibility of the series
    (:func:`an_admissible`), and the confidence of the variance exponent
    (:func:`variance_exponent`): ``"D"`` only at short horizon when the series
    is admissible and confidently multiplicative, otherwise ``"S"`` at short
    horizon and ``"L"`` at long horizon.

    Each gear inherits the shared adaptive-normalization contract from
    :class:`~pytspredit.norm.TsAbstractAn`: successor-margin min-max
    (``margin=0.1`` by default, using the causal one-step successors inside
    ``data``) and the causal one-step output envelope (``envelope=True`` by
    default, clamping inverted forecasts at each iterative feedback step).

References:
    - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
      (2010). Adaptive Normalization: A novel data normalization approach for
      non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746
    - Taylor LR (1961). Aggregation, variance and the mean. Nature, 189,
      732-735. doi:10.1038/189732a0
    - Efron B, Tibshirani RJ (1993). An Introduction to the Bootstrap.
      Chapman & Hall/CRC.

Porting:
    Mirrors ``ts_an.R``. Fidelity: exact for deterministic gears and helpers;
    bootstrap standard error in :func:`variance_exponent` is stochastic
    (agreeing regime).
"""

from __future__ import annotations

import numpy as np

from .an_envelope import an_envelope_bounds, apply_an_envelope
from .norm import TsAbstractAn, TsNormAn, _reconstruct_series, _values

__all__ = [
    "TsAn",
    "an_admissible",
    "choose_gear",
    "variance_exponent",
]


def variance_exponent(
    series,
    m: int = 7,
    n_boot: int = 200,
    holdout: int = 0,
    random_state: int = 1,
) -> tuple[float, float]:
    """Causal variance exponent ``p`` and its bootstrap standard error.

    Estimates the slope of ``log(residual^2)`` on ``log(mean^2)`` over a rolling
    window of width ``m`` (one-step residuals around the trailing mean), scaled
    by two so ``p ~ 2`` marks a multiplicative (``Var ∝ level^2``) regime and
    ``p ~ 0`` a homoscedastic one. ``holdout`` trims that many points from the
    tail first, so the estimate stays causal with respect to an evaluation
    window. Returns ``(p_hat, se)``; ``(0.0, 9.9)`` when the prefix is too short
    (fewer than 8 usable points), which makes the ``"D"`` gear unreachable.

    Parameters:
        series: One-dimensional numeric series.
        m (int): Trailing window width (default ``7``).
        n_boot (int): Number of bootstrap replicates for ``se`` (default ``200``).
        holdout (int): Tail length trimmed before estimation (default ``0``).
        random_state (int): Seed for bootstrap resampling (default ``1``).

    Returns:
        tuple[float, float]: ``(p_hat, se)``.

    References:
        - Taylor LR (1961). Aggregation, variance and the mean. Nature, 189,
          732-735. doi:10.1038/189732a0
        - Efron B, Tibshirani RJ (1993). An Introduction to the Bootstrap.
          Chapman & Hall/CRC.

    Porting:
        Mirrors ``ts_an.R``. Fidelity: exact for ``p_hat``; ``se`` is
        bootstrap-stochastic (agreeing regime).
    """
    s = np.asarray(series, dtype=float)
    prefix = s[:-holdout] if holdout and len(s) > holdout else s
    means, residuals = [], []
    for start in range(m - 1, len(prefix) - 1):
        mu = prefix[max(0, start - m + 1):start + 1].mean()
        means.append(mu)
        residuals.append(prefix[start + 1] - mu)
    means = np.asarray(means)
    residuals = np.asarray(residuals)
    n = len(means)
    if n < 8:
        return 0.0, 9.9
    x = np.log(means ** 2 + 1e-12)
    y = np.log(residuals ** 2 + 1e-12)
    rng = np.random.default_rng(random_state)

    def slope(idx: np.ndarray) -> float:
        design = np.vstack([np.ones(len(idx)), x[idx]]).T
        return float(np.linalg.lstsq(design, y[idx], rcond=None)[0][1])

    p_hat = 2.0 * slope(np.arange(n))
    se = 2.0 * float(np.nanstd([slope(rng.integers(0, n, n)) for _ in range(n_boot)]))
    return float(p_hat), se


def an_admissible(series, holdout: int = 0, rel_floor: float = 0.05) -> bool:
    """Whether a series admits divisive normalization (``"D"`` gear).

    True when the causal prefix is strictly positive and every point stays at
    least ``rel_floor`` times the median magnitude away from zero, so the
    divisive corner has no near-zero level to blow up on. ``holdout`` trims the
    tail first, keeping the test causal.

    Parameters:
        series: One-dimensional numeric series.
        holdout (int): Tail length trimmed before testing (default ``0``).
        rel_floor (float): Minimum ratio to median absolute level (default ``0.05``).

    Returns:
        bool: ``True`` if strictly positive and bounded away from zero.

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

    Porting:
        Mirrors ``ts_an.R``. Fidelity: exact for ``p_hat``; ``se`` is
        bootstrap-stochastic (agreeing regime).
    """
    s = np.asarray(series, dtype=float)
    prefix = s[:-holdout] if holdout and len(s) > holdout else s
    med = float(np.median(np.abs(prefix))) + 1e-12
    return bool((prefix > 0).all() and (np.abs(prefix) >= rel_floor * med).all())


def choose_gear(
    horizon: int,
    pi_hat: float,
    se: float,
    admissible: bool,
    confidence: float = 1.0,
    divide_max_horizon: int = 1,
) -> str:
    """Select the gear ``"S"``/``"L"``/``"D"`` causally (see module theory).

    Engages ``"D"`` only at or below ``divide_max_horizon`` when the series is
    admissible and confidently multiplicative (``pi_hat - se > confidence``);
    otherwise ``"S"`` at short horizon and ``"L"`` beyond it.

    Parameters:
        horizon (int): Forecast horizon regime in steps.
        pi_hat (float): Estimated variance exponent.
        se (float): Bootstrap standard error of ``pi_hat``.
        admissible (bool): Whether the series admits divisive normalization.
        confidence (float): Lower-bound threshold on ``pi_hat - se`` for ``"D"``
            (default ``1.0``).
        divide_max_horizon (int): Largest horizon that may engage ``"D"``
            (default ``1``).

    Returns:
        str: Selected gear (``"S"``, ``"L"``, or ``"D"``).

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

    Porting:
        Mirrors ``ts_an.R``. Fidelity: exact for ``p_hat``; ``se`` is
        bootstrap-stochastic (agreeing regime).
    """
    if horizon <= divide_max_horizon:
        if admissible and (pi_hat - se) > confidence:
            return "D"
        return "S"
    return "L"


def _gear_kwargs(gear: str, m: int) -> dict:
    if gear == "S":
        return {"nw": m, "average": "mean", "operation": "subtract",
                "scale": "sd", "lambda_": 1.0}
    if gear == "L":
        return {"nw": 1, "average": "last", "operation": "softdivide",
                "scale": "diff_mad", "lambda_": 0.0}
    if gear == "D":
        return {"nw": m, "average": "mean", "operation": "stab", "stab_pi": 1.0,
                "scale": "sd", "lambda_": 1.0}
    raise ValueError("gear must be 'S', 'L', or 'D'.")


class TsAn(TsAbstractAn):
    """Adaptive normalization: the causal, horizon-aware gearbox.

    Experiment-line entry point for adaptive normalization. Receives only
    hyperparameters at construction and learns the gear, global min-max range
    with successor margin (``margin=0.1``), and causal one-step output envelope
    (``envelope=True``) inside :meth:`fit`, directly from the sliding-window
    matrix ``data``. Drops seamlessly into :class:`~pytspredit.TsRegSW` and
    :class:`~pytspredit.TsIntegtune`.

    Parameters:
        horizon (int): Target forecast horizon regime in steps (default ``1``).
            Controls whether the gearbox targets short-horizon (``"S"``/``"D"``)
            or long-horizon (``"L"``) dynamics while preserving the one-step
            sliding-window feedback contract.
        m (int): Trailing window width for the gear and the variance-exponent
            estimator (default ``7``).
        margin (float): Successor margin fraction in ``[0, 0.5)``
            (default ``0.1`` -> ``[0.1, 0.9]``).
        envelope (bool): When ``True`` (default), clamp inverted forecasts
            (``x``-path of :meth:`inverse_transform`) onto the causal one-step
            historical change envelope learned at ``fit`` time.
        gear (str | None): Force ``"S"``/``"L"``/``"D"`` and skip automatic
            selection during ``fit`` (default ``None``).
        confidence (float): Variance-exponent threshold for ``"D"``
            (default ``1.0``).
        divide_max_horizon (int): Largest horizon that may engage ``"D"``
            (default ``1``).
        outliers: Outlier mitigator for the gear (default ``None``).
        epsilon (float): Numerical floor (default ``1e-8``).
        random_state (int): Seed for the variance-exponent bootstrap
            (default ``1``).

    Attributes:
        gear (str | None): The resolved gear after :meth:`fit` (or forced gear).
        pi_hat (float | None): Estimated variance exponent (when auto-selected).
        se (float | None): Bootstrap standard error of ``pi_hat``.
        admissible (bool | None): Divisive admissibility (when auto-selected).
        prep (TsNormAn | None): Fitted underlying operator instance.

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746
        - Taylor LR (1961). Aggregation, variance and the mean. Nature, 189,
          732-735. doi:10.1038/189732a0
        - Efron B, Tibshirani RJ (1993). An Introduction to the Bootstrap.
          Chapman & Hall/CRC.

    Porting:
        Mirrors ``ts_an.R``. Fidelity: exact for ``p_hat``; ``se`` is
        bootstrap-stochastic (agreeing regime).
    """

    def __init__(
        self,
        horizon: int = 1,
        m: int = 7,
        margin: float = 0.1,
        envelope: bool = True,
        gear: str | None = None,
        confidence: float = 1.0,
        divide_max_horizon: int = 1,
        outliers=None,
        epsilon: float = 1e-8,
        random_state: int = 1,
    ) -> None:
        if gear is not None and gear not in ("S", "L", "D"):
            raise ValueError("gear must be 'S', 'L', or 'D'.")
        super().__init__(margin=margin, envelope=envelope, epsilon=epsilon)
        self.horizon = int(horizon)
        self.m = int(m)
        self._fixed_gear = gear
        self.gear: str | None = gear
        self.confidence = float(confidence)
        self.divide_max_horizon = int(divide_max_horizon)
        self.outliers = outliers
        self.random_state = int(random_state)
        self.pi_hat: float | None = None
        self.se: float | None = None
        self.admissible: bool | None = None
        self.prep: TsNormAn | None = None

    # -- DalTransform API -----------------------------------------------------
    def fit(self, data, **kwargs) -> TsAn:
        values = _values(data)
        if self._fixed_gear is None:
            series = _reconstruct_series(values)
            self.pi_hat, self.se = variance_exponent(
                series, m=self.m, random_state=self.random_state
            )
            self.admissible = an_admissible(series)
            self.gear = choose_gear(
                self.horizon,
                self.pi_hat,
                self.se,
                self.admissible,
                confidence=self.confidence,
                divide_max_horizon=self.divide_max_horizon,
            )
        else:
            self.gear = self._fixed_gear
            self.pi_hat = None
            self.se = None
            self.admissible = None

        self.prep = TsNormAn(
            outliers=self.outliers,
            margin=self.margin,
            envelope=self.envelope,
            epsilon=self.epsilon,
            **_gear_kwargs(self.gear, self.m),
        )
        self.prep.fit(data, **kwargs)
        self.gmin = self.prep.gmin
        self.gmax = self.prep.gmax
        self.grange = self.prep.grange
        self.min_change_ = self.prep.min_change_
        self.max_change_ = self.prep.max_change_
        return self

    def transform(self, data, x=None, **kwargs):
        if self.prep is None:
            raise RuntimeError("TsAn must be fitted before calling transform().")
        return self.prep.transform(data, x=x, **kwargs)

    def inverse_transform(self, data, x=None, **kwargs):
        if self.prep is None:
            raise RuntimeError("TsAn must be fitted before calling inverse_transform().")
        return self.prep.inverse_transform(data, x=x, **kwargs)

    # -- explicit causal horizon envelope helpers -----------------------------
    def envelope_bounds(self, history) -> tuple[float, float]:
        """``(lower, upper)`` causal bounds for this horizon (original units)."""
        return an_envelope_bounds(history, self.horizon)

    def clamp(self, prediction, history):
        """Clip an inverted forecast onto this horizon's causal envelope."""
        return apply_an_envelope(prediction, history, self.horizon)
