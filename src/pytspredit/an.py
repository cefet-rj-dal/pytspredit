"""AN-shift: a causal, horizon-aware gearbox over the adaptive operators.

Theory:
    AN-shift ("câmbio") treats the choice of adaptive operator as a discrete
    gear selected once per series and horizon, instead of a continuous blend.
    Three corner gears cover the regimes the adaptive family spans:

    - ``"S"`` (subtract): recenter by the windowed mean, no scale division; the
      safe additive gear for short horizons and homoscedastic series.
    - ``"L"`` (lastvalue): center on the last observation and scale by the MAD
      of recent first differences (``softdivide``/``diff_mad``, ``lambda=0``);
      the long-horizon gear, where the last value is the best causal anchor.
    - ``"D"`` (soft divide): the variance-stabilizing ``stab`` operator forced
      to its multiplicative corner (``stab_pi=1``), i.e. a saturating divide
      that stays finite near zero; engaged only where division earns its keep.

    The gear is chosen causally (:func:`choose_gear`) from the forecast horizon,
    the admissibility of the series (:func:`an_admissible`), and the confidence
    of the variance exponent (:func:`variance_exponent`): ``"D"`` only at short
    horizon when the series is admissible and confidently multiplicative,
    otherwise ``"S"`` at short horizon and ``"L"`` at long horizon. The knob
    values that bound the gears are the same ones the single ``stab`` operator
    interpolates, so the gearbox is the discrete counterpart of that continuous
    knee.

    The horizon->gear rule is EXPLORATORY: it was informed by a 55-series
    cohort and its boundaries (``divide_max_horizon``, ``confidence``) are
    parameters so a confirmatory out-of-sample run can freeze or revise it.

    Each gear is calibrated with the successor-margin min-max
    (:class:`TsNormAnMargin`) so known training successors land inside
    ``[margin, 1 - margin]``, and forecasts are clamped to the causal horizon
    envelope (:func:`~pytspredit.an_envelope.an_envelope_bounds`) after
    inversion. Both are applied in the original units at each origin.

References:
    - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
      (2010). Adaptive Normalization: A novel data normalization approach for
      non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

Porting:
    No R counterpart yet. Fidelity: adapted from the causal AN-shift gearbox
    evaluated in the IJCNN adaptive-normalization study; Python-led.
"""

from __future__ import annotations

import numpy as np
from statsmodels.tsa.stattools import pacf

from .an_envelope import an_envelope_bounds, apply_an_envelope
from .norm import TsAbstractAn, TsNormAn, _values

__all__ = [
    "TsAn",
    "TsNormAnMargin",
    "an_admissible",
    "choose_gear",
    "detect_lags",
    "variance_exponent",
]


def detect_lags(series, max_lag: int) -> tuple[int, ...]:
    """Significant causal PACF lags of ``series``, up to ``max_lag`` (the window).

    Returns the lags whose partial autocorrelation (Yule-Walker ``"ywm"``)
    exceeds the ``1.96 / sqrt(n)`` significance band, searched only as far as
    the window ``max_lag`` allows and as the sample permits
    (``len(series) // 2 - 1``, a statsmodels requirement). Falls back to
    ``(1,)`` when none is significant or the PACF cannot be computed. This is
    the automatic lag detection used in the IJCNN runs; the search ceiling is
    the window size, not a fixed number.
    """
    values = np.asarray(series, dtype=float)
    if max_lag < 1:
        raise ValueError("max_lag (the window size) must be positive")
    limit = min(max_lag, len(values) // 2 - 1)
    if limit < 1:
        return (1,)
    threshold = 1.96 / np.sqrt(len(values))
    try:
        scores = pacf(values, nlags=limit, method="ywm")[1:]
        lags = np.flatnonzero(np.isfinite(scores) & (np.abs(scores) > threshold)) + 1
    except Exception:  # noqa: BLE001 - PACF has a documented lag-one fallback
        lags = np.array([], dtype=int)
    return tuple(int(v) for v in lags) if len(lags) else (1,)


class TsNormAnMargin(TsNormAn):
    """Adaptive normalization whose global min-max also covers known successors.

    Extends :class:`~pytspredit.norm.TsNormAn` by folding the transformed
    training successors (the aligned next targets ``known_next``) into the
    global min-max learned at fit time, then padding the range so inputs and
    successors occupy ``[margin, 1 - margin]``. This keeps the supervised target
    inside the trained range, which matters for bounded-output learners.

    ``known_next`` must be aligned one-to-one with the training windows passed
    to :meth:`fit` (same length, in order), e.g. the ``y`` of a direct
    ``(X, y)`` forecasting split.

    Parameters:
        known_next: Known training successors aligned with the fit windows.
        margin (float): Fraction reserved on each side of the range
            (default ``0.1`` -> successors map into ``[0.1, 0.9]``).
        **kwargs: Forwarded to :class:`~pytspredit.norm.TsNormAn`.

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

    Porting:
        No R counterpart yet. Fidelity: adapted (Python-led).
    """

    def __init__(self, known_next, margin: float = 0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.known_next = np.asarray(known_next, dtype=float)
        self.margin = margin

    def fit(self, data, **kwargs) -> TsNormAnMargin:
        super().fit(data, **kwargs)
        values = _values(data)
        if self.known_next.shape[0] != values.shape[0]:
            raise ValueError(
                "known_next must be aligned one-to-one with the fit windows "
                f"({self.known_next.shape[0]} successors vs {values.shape[0]} windows)."
            )
        center, scale = self._reference(values)
        successor = self._forward(self.known_next, center, scale)
        if not np.isfinite(successor).all():
            raise ValueError("Non-finite transformed successor")
        raw_min = min(self.gmin, float(successor.min()))
        raw_max = max(self.gmax, float(successor.max()))
        width = raw_max - raw_min
        if width < self.epsilon:
            width = 1.0
            raw_min -= 0.5
            raw_max += 0.5
        padding = self.margin * width / (1.0 - 2.0 * self.margin)
        self.gmin = raw_min - padding
        self.gmax = raw_max + padding
        self.grange = self.gmax - self.gmin
        return self


def variance_exponent(series, m: int = 7, n_boot: int = 200, holdout: int = 0,
                      random_state: int = 1) -> tuple[float, float]:
    """Causal variance exponent ``p`` and its bootstrap standard error.

    Estimates the slope of ``log(residual^2)`` on ``log(mean^2)`` over a rolling
    window of width ``m`` (one-step residuals around the trailing mean), scaled
    by two so ``p ~ 2`` marks a multiplicative (``Var ∝ level^2``) regime and
    ``p ~ 0`` a homoscedastic one. ``holdout`` trims that many points from the
    tail first, so the estimate stays causal with respect to an evaluation
    window. Returns ``(p_hat, se)``; ``(0.0, 9.9)`` when the prefix is too short
    (fewer than 8 usable points), which makes the ``"D"`` gear unreachable.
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
    """
    s = np.asarray(series, dtype=float)
    prefix = s[:-holdout] if holdout and len(s) > holdout else s
    med = float(np.median(np.abs(prefix))) + 1e-12
    return bool((prefix > 0).all() and (np.abs(prefix) >= rel_floor * med).all())


def choose_gear(horizon: int, pi_hat: float, se: float, admissible: bool,
                confidence: float = 1.0, divide_max_horizon: int = 1) -> str:
    """Select the gear ``"S"``/``"L"``/``"D"`` causally (see module theory).

    Engages ``"D"`` only at or below ``divide_max_horizon`` when the series is
    admissible and confidently multiplicative (``pi_hat - se > confidence``);
    otherwise ``"S"`` at short horizon and ``"L"`` beyond it. The defaults
    reproduce the exploratory rule tested on the 55-series cohort
    (short horizon = 1; confidence threshold on the variance exponent = 1).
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
    """Adaptive normalization: the horizon-aware gearbox (see module theory).

    This is the adaptive normalization to reach for in a forecasting pipeline.

    Selects one gear for the given ``horizon`` and exposes the standard
    ``fit``/``transform``/``inverse_transform`` API by delegating to the gear's
    normalizer, so it drops into a forecasting pipeline wherever a
    :class:`~pytspredit.norm.TsNormAn` fits. Clamp the inverted forecast with
    :meth:`clamp` to keep it inside the causal horizon envelope.

    The gear is resolved at construction. Supply it directly via ``gear``, or
    let it be chosen from ``series`` (the causal training prefix, from which the
    variance exponent and admissibility are estimated), or from precomputed
    ``pi_hat``/``se``/``admissible``.

    Parameters:
        horizon (int): Forecast horizon in steps.
        series: Causal training prefix used to estimate the gear diagnostics
            when ``gear`` and the precomputed diagnostics are not given.
        known_next: Training successors aligned with the fit windows; when
            given, the gear uses the successor-margin calibration
            (:class:`TsNormAnMargin`), otherwise a plain
            :class:`~pytspredit.norm.TsNormAn`.
        m (int): Window width -- the gear's trailing window, the
            variance-exponent estimator's window, and the ceiling for automatic
            lag detection (default ``7``).
        automatic_lag_detection (bool): When ``True`` (default) and ``series``
            is given, detect the significant causal PACF lags up to the window
            ``m`` (:func:`detect_lags`) and store them in :attr:`lags`; when
            ``False``, leave :attr:`lags` unset and use ``m`` as given.
        margin (float): Successor margin (default ``0.1``).
        gear (str | None): Force ``"S"``/``"L"``/``"D"`` and skip selection.
        pi_hat, se (float | None): Precomputed variance exponent and its SE.
        admissible (bool | None): Precomputed admissibility.
        confidence (float): Variance-exponent threshold for ``"D"``
            (default ``1.0``).
        divide_max_horizon (int): Largest horizon that may engage ``"D"``
            (default ``1``).
        holdout (int): Tail length trimmed before estimating the diagnostics
            from ``series`` (default ``0``).
        outliers: Outlier mitigator for the gear (default ``None``).
        epsilon (float): Numerical floor (default ``1e-8``).
        random_state (int): Seed for the variance-exponent bootstrap.

    Attributes:
        gear (str): The resolved gear.
        lags (tuple[int, ...] | None): Detected significant lags when automatic
            lag detection ran, else ``None``.
        pi_hat, se (float | None): The diagnostics used (if estimated/given).
        admissible (bool | None): The admissibility used (if estimated/given).

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746

    Porting:
        No R counterpart yet. Fidelity: adapted (Python-led, exploratory rule).
    """

    def __init__(self, horizon: int, series=None, known_next=None, m: int = 7,
                 automatic_lag_detection: bool = True, margin: float = 0.1,
                 gear: str | None = None,
                 pi_hat: float | None = None, se: float | None = None,
                 admissible: bool | None = None, confidence: float = 1.0,
                 divide_max_horizon: int = 1, holdout: int = 0,
                 outliers=None, epsilon: float = 1e-8,
                 random_state: int = 1) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.m = int(m)
        self.automatic_lag_detection = automatic_lag_detection
        self.lags: tuple[int, ...] | None = None
        if automatic_lag_detection and series is not None:
            self.lags = detect_lags(series, max_lag=self.m)
        if gear is None:
            if pi_hat is None or se is None or admissible is None:
                if series is None:
                    raise ValueError(
                        "Provide gear, or series, or pi_hat/se/admissible to select a gear."
                    )
                s = np.asarray(series, dtype=float)
                if pi_hat is None or se is None:
                    pi_hat, se = variance_exponent(
                        s, m=self.m, holdout=holdout, random_state=random_state)
                if admissible is None:
                    admissible = an_admissible(s, holdout=holdout)
            gear = choose_gear(self.horizon, pi_hat, se, admissible,
                               confidence=confidence,
                               divide_max_horizon=divide_max_horizon)
        if gear not in ("S", "L", "D"):
            raise ValueError("gear must be 'S', 'L', or 'D'.")
        self.gear = gear
        self.pi_hat = pi_hat
        self.se = se
        self.admissible = admissible
        kwargs = _gear_kwargs(gear, self.m)
        if known_next is None:
            self.prep = TsNormAn(outliers=outliers, epsilon=epsilon, **kwargs)
        else:
            self.prep = TsNormAnMargin(known_next, margin=margin,
                                       outliers=outliers, epsilon=epsilon, **kwargs)

    # -- DalTransform API (delegated to the selected gear) -------------------
    def fit(self, data, **kwargs) -> TsAn:
        self.prep.fit(data, **kwargs)
        return self

    def transform(self, data, x=None, **kwargs):
        return self.prep.transform(data, x=x, **kwargs)

    def inverse_transform(self, data, x=None, **kwargs):
        return self.prep.inverse_transform(data, x=x, **kwargs)

    # -- causal horizon envelope ---------------------------------------------
    def envelope_bounds(self, history) -> tuple[float, float]:
        """``(lower, upper)`` causal bounds for this horizon (original units)."""
        return an_envelope_bounds(history, self.horizon)

    def clamp(self, prediction, history):
        """Clip an inverted forecast onto this horizon's causal envelope."""
        return apply_an_envelope(prediction, history, self.horizon)
