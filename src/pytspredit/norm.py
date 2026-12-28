"""Time series normalizations.

Python counterpart of ``ts_norm_none.R``, ``ts_norm_gminmax.R``,
``ts_norm_swminmax.R``, ``ts_norm_diff.R`` and ``ts_norm_an.R`` (with
``tsanutils.R``).

Each normalizer is a :class:`pydaltoolbox.DalTransform` with ``fit`` /
``transform`` / ``inverse_transform``. Following the R contract, ``transform``
and ``inverse_transform`` take an optional ``x`` argument: when ``x`` is ``None``
the *window matrix* ``data`` is (de)normalized; when ``x`` is given, it is the
aligned target/forecast vector, (de)normalized with the statistics computed for
the corresponding windows.

For the per-window normalizers (``TsNormSwminmax``, ``TsNormAn``) the R code
stores the per-row statistics as attributes on the returned matrix. Here we keep
them as instance state set during the ``x is None`` call and reused by the
immediately following ``x``-path / inverse call, which matches how the
sliding-window pipeline invokes them sequentially.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from pydaltoolbox import DalTransform, OutliersBoxplot

__all__ = [
    "TsNormAn",
    "TsNormDiff",
    "TsNormGminmax",
    "TsNormNone",
    "TsNormSwminmax",
]


def _values(data) -> np.ndarray:
    """Return ``data`` as a 2-D float ndarray."""
    if isinstance(data, pd.DataFrame):
        return data.to_numpy(dtype=float)
    arr = np.asarray(data, dtype=float)
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr


def _frame(values: np.ndarray, like) -> pd.DataFrame:
    """Wrap ``values`` as a DataFrame, reusing ``like``'s columns when shapes match."""
    values = np.asarray(values, dtype=float)
    cols = None
    if isinstance(like, pd.DataFrame) and like.shape[1] == values.shape[1]:
        cols = like.columns
    else:
        cols = [f"t{k}" for k in range(values.shape[1] - 1, -1, -1)]
    return pd.DataFrame(values, columns=cols)


class TsNormNone(DalTransform):
    """Identity normalization (``ts_norm_none``).

    Leaves data unchanged but honours the pre/post-processing interface.

    Parameters:
        None.

    Porting:
        Mirrors ``ts_norm_none.R``. Fidelity: adapted.
        - The ``x``-path returns ``x`` unchanged (R returned the window matrix, a
          latent bug for the sliding-window pipeline); an identity
          ``inverse_transform`` is provided. Matches the fix merged into
          ``tspredit`` main (``transform.ts_norm_none`` now honours ``x=``).
    """

    def fit(self, data=None, **kwargs) -> TsNormNone:
        return self

    def transform(self, data, x=None, **kwargs):
        return data if x is None else x

    def inverse_transform(self, data, x=None, **kwargs):
        return data if x is None else x


class _OutliersMixin:
    """Shared optional outlier mitigation before range estimation (as in R)."""

    def _apply_outliers(self, values: np.ndarray) -> np.ndarray:
        if self.outliers is None:
            return values
        frame = pd.DataFrame(values)
        out = self.outliers.fit(frame).transform(frame)
        return _values(out)


class TsNormGminmax(_OutliersMixin, DalTransform):
    """Global min-max normalization (``ts_norm_gminmax``).

    Maps the global training minimum to 0 and maximum to 1; the same scaling is
    inverted on predictions.

    Parameters:
        outliers: Optional outlier mitigator applied before estimating min/max
            (default ``"default"`` uses :class:`~pydaltoolbox.OutliersBoxplot`; pass
            ``None`` to disable).

    References:
        - Ogasawara E, Murta L, Zimbrão G, Mattoso M (2009). Neural networks
          cartridges for data mining on time series. IJCNN.
          doi:10.1109/IJCNN.2009.5178615

    Porting:
        Mirrors ``ts_norm_gminmax.R``. Fidelity: exact.
        - Optional outlier mitigation (``OutliersBoxplot``) runs on the
          transformed data before estimating gmin/gmax, as in R.
    """

    def __init__(self, outliers="default") -> None:
        self.outliers = OutliersBoxplot() if outliers == "default" else outliers
        self.gmin: float | None = None
        self.gmax: float | None = None

    def fit(self, data, **kwargs) -> TsNormGminmax:
        values = self._apply_outliers(_values(data))
        self.gmin = float(np.nanmin(values))
        self.gmax = float(np.nanmax(values))
        return self

    def _range(self) -> float:
        return self.gmax - self.gmin

    def transform(self, data, x=None, **kwargs):
        if x is not None:
            return (np.asarray(x, dtype=float) - self.gmin) / self._range()
        return _frame((_values(data) - self.gmin) / self._range(), data)

    def inverse_transform(self, data, x=None, **kwargs):
        if x is not None:
            return np.asarray(x, dtype=float) * self._range() + self.gmin
        return _frame(_values(data) * self._range() + self.gmin, data)


class TsNormSwminmax(_OutliersMixin, DalTransform):
    """Sliding-window (per-row) min-max normalization (``ts_norm_swminmax``).

    Parameters:
        outliers: Optional outlier mitigator (default ``"default"`` uses
            :class:`~pydaltoolbox.OutliersBoxplot`; pass ``None`` to disable).

    References:
        - Ogasawara E, Murta L, Zimbrão G, Mattoso M (2009). Neural networks
          cartridges for data mining on time series. IJCNN.
          doi:10.1109/IJCNN.2009.5178615

    Porting:
        Mirrors ``ts_norm_swminmax.R``. Fidelity: exact.
    """

    def __init__(self, outliers="default") -> None:
        self.outliers = OutliersBoxplot() if outliers == "default" else outliers
        self.i_min: np.ndarray | None = None
        self.i_max: np.ndarray | None = None

    def fit(self, data, **kwargs) -> TsNormSwminmax:
        # R applies the outlier step here but stores nothing; keep it faithful.
        self._apply_outliers(_values(data))
        return self

    def transform(self, data, x=None, **kwargs):
        if x is not None:
            rng = self.i_max - self.i_min
            return (np.asarray(x, dtype=float) - self.i_min) / rng
        values = _values(data)
        self.i_min = values.min(axis=1)
        self.i_max = values.max(axis=1)
        rng = (self.i_max - self.i_min)[:, None]
        return _frame((values - self.i_min[:, None]) / rng, data)

    def inverse_transform(self, data, x=None, **kwargs):
        rng = self.i_max - self.i_min
        if x is not None:
            return np.asarray(x, dtype=float) * rng + self.i_min
        return _frame(_values(data) * rng[:, None] + self.i_min[:, None], data)


class TsNormDiff(_OutliersMixin, DalTransform):
    """First-difference normalization + global min-max (``ts_norm_diff``).

    Reduces the window width by one (``t9..t0`` -> consecutive differences), then
    scales the differenced windows with global min-max. The target is expressed
    as the difference from the most recent input lag.

    Parameters:
        outliers: Optional outlier mitigator applied before estimating min/max
            (default ``"default"`` uses :class:`~pydaltoolbox.OutliersBoxplot`; pass
            ``None`` to disable).

    References:
        - Salles R, Assis L, Guedes G, Bezerra E, Porto F, Ogasawara E (2017).
          A framework for benchmarking machine learning methods using linear
          models for univariate time series prediction. IJCNN.
          doi:10.1109/IJCNN.2017.7966139

    Porting:
        Mirrors ``ts_norm_diff.R``. Fidelity: exact.
    """

    def __init__(self, outliers="default") -> None:
        self.outliers = OutliersBoxplot() if outliers == "default" else outliers
        self.gmin: float | None = None
        self.gmax: float | None = None
        self._ref: np.ndarray | None = None

    @staticmethod
    def _diff(values: np.ndarray) -> np.ndarray:
        # columns 2..n minus columns 1..n-1 -> n-1 difference columns
        return values[:, 1:] - values[:, :-1]

    def _range(self) -> float:
        return self.gmax - self.gmin

    def fit(self, data, **kwargs) -> TsNormDiff:
        diff = self._apply_outliers(self._diff(_values(data)))
        self.gmin = float(np.nanmin(diff))
        self.gmax = float(np.nanmax(diff))
        return self

    def transform(self, data, x=None, **kwargs):
        if x is not None:
            x = np.asarray(x, dtype=float) - self._ref
            return (x - self.gmin) / self._range()
        values = _values(data)
        self._ref = values[:, -1].copy()  # most recent input lag (reference)
        diff = self._diff(values)
        return _frame((diff - self.gmin) / self._range(), None)

    def inverse_transform(self, data, x=None, **kwargs):
        if x is not None:
            x = np.asarray(x, dtype=float) * self._range() + self.gmin
            return x + self._ref
        # reconstruct the series from consecutive differences and the reference
        diff = _values(data) * self._range() + self.gmin
        ref = self._ref[:, None]
        cols = np.concatenate([diff, ref], axis=1)
        for j in range(cols.shape[1] - 2, -1, -1):
            cols[:, j] = cols[:, j + 1] - cols[:, j]
        return _frame(cols, None)


def _row_apply(values: np.ndarray, fun) -> np.ndarray:
    """Apply ``fun`` per row with non-finite results replaced by 0 (R contract)."""
    out = np.array([fun(row[np.isfinite(row)]) for row in values], dtype=float)
    out[~np.isfinite(out)] = 0.0
    return out


def _ema(row: np.ndarray) -> float:
    n = len(row)
    if n == 0:
        return 0.0
    alpha = 1 - 2.0 / (n + 1)
    # weight for position k (k=0 oldest .. n-1 newest) is alpha^(n-1-k): newest -> 1
    weights = alpha ** np.arange(n - 1, -1, -1)
    return float(np.sum(weights * row) / np.sum(weights))


def _mad(row: np.ndarray) -> float:
    if len(row) == 0:
        return 0.0
    med = np.median(row)
    return float(1.4826 * np.median(np.abs(row - med)))


def _sd(row: np.ndarray) -> float:
    return float(np.std(row, ddof=1)) if len(row) > 1 else 0.0


def _zero(row: np.ndarray) -> float:
    return 0.0


class TsAbstractAn(DalTransform, ABC):
    """Abstract base for the adaptive-normalization family.

    An adaptive normalization learns a per-window reference (an adaptive level
    and an optional local scale) and maps each window onto a common range,
    exposing the daltoolbox ``fit`` / ``transform`` / ``inverse_transform``
    contract. Concrete members are the operator container :class:`TsNormAn`
    (and its successor-margin variant
    :class:`~pytspredit.an.TsNormAnMargin`) and the horizon-aware gearbox
    :class:`~pytspredit.an.TsAn`, which is the adaptive normalization to reach
    for in a forecasting pipeline.

    Porting:
        Interface only; no R counterpart.
    """

    @abstractmethod
    def fit(self, data, **kwargs):
        """Learn the adaptive references and the global range."""

    @abstractmethod
    def transform(self, data, x=None, **kwargs):
        """Map windows (or an aligned target ``x``) onto the common range."""

    @abstractmethod
    def inverse_transform(self, data, x=None, **kwargs):
        """Invert :meth:`transform` back to the original units."""


class TsNormAn(TsAbstractAn):
    """Adaptive normalization operator container (``ts_norm_an``).

    This is the low-level building block that applies a single adaptive
    operator; in a forecasting pipeline prefer the gearbox
    :class:`~pytspredit.an.TsAn`, which selects and configures one of these per
    horizon.

    Normalizes each window relative to an adaptive reference level (mean, EMA,
    or last value) and an optional local scale, via one of four operators
    (``divide``, ``subtract``, ``softdivide``, ``stab``), followed by global
    min-max.

    Parameters:
        outliers: Optional outlier mitigator applied after adaptive transform
            (default ``"default"`` uses :class:`~pydaltoolbox.OutliersBoxplot`).
        nw (int): Number of most-recent lags used for reference estimation (``0`` = all).
        average (str): Center estimator: ``"mean"``, ``"ema"``, or ``"last"``
            (default ``"mean"``).
        operation (str): Adaptive operator: ``"divide"``, ``"subtract"``,
            ``"softdivide"``, or ``"stab"`` (default ``"divide"``).
            ``"stab"`` is a variance-stabilizing asinh with a level-tied knee
            ``a = max(R0^(1-pi)*|c|^pi, kappa*S_floor)``: linear near the center
            (``subtract`` limit, ``pi->0``) and logarithmic for large moves
            (divisive limit, ``pi->1``), with no singularity when the level is
            near zero. ``pi`` is estimated causally from the training windows
            unless ``stab_pi`` is given.
        scale (str): Local scale estimator: ``"sd"``, ``"mad"``, ``"diff_mad"``
            (MAD of recent first differences), or ``"none"`` (default ``"sd"``).
        lambda_ (float): Level-to-scale blending weight (default ``1.0``).
        kappa (float): Relative scale floor for ``"stab"`` as a fraction of the
            median local scale (default ``0.1``); guards the near-zero regime.
        stab_pi (float | None): Fixed variance exponent for ``"stab"`` in
            ``[0, 1]``; ``None`` estimates it causally (default ``None``).
        epsilon (float): Numerical floor preventing division by zero (default ``1e-8``).

    References:
        - Ogasawara E, Martinez LC, De Oliveira D, Zimbrão G, Pappa GL, Mattoso M
          (2010). Adaptive Normalization: A novel data normalization approach for
          non-stationary time series. IJCNN. doi:10.1109/IJCNN.2010.5596746
        - Huber PJ (1964). Robust Estimation of a Location Parameter. Annals of
          Mathematical Statistics, 35(1), 73-101. doi:10.1214/aoms/1177703732
        - Burbidge JB, Magee L, Robb AL (1988). Alternative Transformations to
          Handle Extreme Values of the Dependent Variable. JASA, 83(401), 123-127.
        - Bellemare MF, Wichman CJ (2020). Elasticities and the Inverse
          Hyperbolic Sine Transformation. Oxford Bulletin of Economics and
          Statistics, 82(1), 50-61. doi:10.1111/obes.12325

    Porting:
        Mirrors ``ts_norm_an.R`` + ``tsanutils.R``. Fidelity: exact for
        the adaptive transformation and its inverse.
        - All four operators are verified against R; the default
          ``outliers_boxplot`` is applied to the transformed data (decisive for
          the ``divide`` case).
        - ``"stab"`` (variance-stabilizing asinh) is mirrored in
          ``ts_norm_an.R`` + ``tsanutils.R``; the causal ``pi`` estimator and
          the level-tied knee are shared across both languages.
    """

    def __init__(
        self,
        outliers="default",
        nw: int = 0,
        average: str = "mean",
        operation: str = "divide",
        scale: str = "sd",
        lambda_: float = 1.0,
        kappa: float = 0.1,
        stab_pi: float | None = None,
        epsilon: float = 1e-8,
    ) -> None:
        if average not in ("mean", "ema", "last"):
            raise ValueError("average must be 'mean', 'ema', or 'last'.")
        if operation not in ("divide", "subtract", "softdivide", "stab"):
            raise ValueError("operation must be divide/subtract/softdivide/stab.")
        if scale not in ("sd", "mad", "diff_mad", "none"):
            raise ValueError("scale must be sd/mad/diff_mad/none.")
        self.outliers = OutliersBoxplot() if outliers == "default" else outliers
        self.nw = nw
        self.average = average
        self.operation = operation
        self.scale = scale
        self.lambda_ = lambda_
        self.kappa = kappa
        self.stab_pi = stab_pi
        self.epsilon = epsilon
        self.R0_: float | None = None
        self.pi_: float | None = None
        self.sfloor_: float | None = None
        self.gmin: float | None = None
        self.gmax: float | None = None
        self.grange: float | None = None
        self._center: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    # -- reference estimation -------------------------------------------------
    def _subset_recent(self, values: np.ndarray) -> np.ndarray:
        if self.nw <= 0 or self.nw >= values.shape[1]:
            return values
        return values[:, -self.nw:]

    def _reference(self, values: np.ndarray):
        window = self._subset_recent(values)
        center_fun = {"mean": np.mean, "ema": _ema,
                      "last": lambda row: float(row[-1])}[self.average]
        def diff_mad(row: np.ndarray) -> float:
            changes = np.diff(row)
            if changes.size == 0:
                return 1.0
            local_scale = _mad(changes)
            if not np.isfinite(local_scale) or local_scale < self.epsilon:
                local_scale = float(np.sqrt(np.mean(changes ** 2)))
            return 1.0 if not np.isfinite(local_scale) or local_scale < self.epsilon else local_scale

        scale_fun = {"sd": _sd, "mad": _mad,
                     "diff_mad": diff_mad, "none": _zero}[self.scale]
        center = _row_apply(window, center_fun)
        scale_value = _row_apply(window, scale_fun)
        return center, scale_value

    # -- operators (per-row broadcast) ---------------------------------------
    def _stabilize(self, center: np.ndarray) -> np.ndarray:
        sign = np.sign(center)
        sign[sign == 0] = 1
        return sign * np.maximum(np.abs(center), self.epsilon)

    def _ref_scale(self, center: np.ndarray, scale_value: np.ndarray) -> np.ndarray:
        return np.sqrt(scale_value ** 2 + (self.lambda_ * center) ** 2 + self.epsilon ** 2)

    def _stab_knee(self, center: np.ndarray) -> np.ndarray:
        """Level-tied asinh knee ``a = max(R0^(1-pi)*|c|^pi, kappa*S_floor)``."""
        pi = self.stab_pi if self.stab_pi is not None else (self.pi_ or 0.0)
        r0 = self.R0_ if self.R0_ is not None else 1.0
        sfloor = self.sfloor_ if self.sfloor_ is not None else self.epsilon
        floor = max(self.kappa * sfloor, self.epsilon)
        a = np.exp((1.0 - pi) * np.log(r0) + pi * np.log(np.abs(center) + self.epsilon))
        return np.maximum(a, floor)

    def _fit_stab_params(self, values: np.ndarray) -> None:
        """Estimate causal R0, scale floor, and variance exponent pi from windows."""
        window = self._subset_recent(values)
        mean_m = window.mean(axis=1)
        sd = (np.std(window, axis=1, ddof=1) if window.shape[1] > 1
              else np.zeros(len(window)))
        pos = sd[sd > 0]
        self.R0_ = max(10.0 * float(np.max(np.abs(values))), self.epsilon)
        self.sfloor_ = float(np.median(pos)) if pos.size else self.epsilon
        self.pi_ = 0.0
        if (self.stab_pi is None and len(values) >= 30
                and (np.all(mean_m > 0) or np.all(mean_m < 0))):
            floor = max(float(np.median(pos)) * 0.01, self.epsilon) if pos.size else self.epsilon
            x = np.log(np.abs(mean_m) + floor)
            y = np.log(sd + floor)
            var = float(np.var(x))
            if var > 1e-10:
                raw = float(np.clip(np.cov(x, y, bias=True)[0, 1] / var, 0.0, 1.0))
                span_x = float(np.quantile(x, 0.9) - np.quantile(x, 0.1))
                span_y = float(np.quantile(y, 0.9) - np.quantile(y, 0.1))
                support = float(min(1.0, span_x / max(span_y, self.epsilon)))
                self.pi_ = raw * support

    def _forward(self, data: np.ndarray, center: np.ndarray, scale_value: np.ndarray) -> np.ndarray:
        c = center[:, None] if data.ndim == 2 else center
        s = scale_value[:, None] if data.ndim == 2 else scale_value
        if self.operation == "divide":
            return data / (self._stabilize(center)[:, None] if data.ndim == 2 else self._stabilize(center))
        if self.operation == "subtract":
            return data - c
        if self.operation == "softdivide":
            return (data - c) / self._ref_scale(c, s)
        a = self._stab_knee(center)  # stab
        a = a[:, None] if data.ndim == 2 else a
        return a * np.arcsinh((data - c) / a)

    def _inverse(self, data: np.ndarray, center: np.ndarray, scale_value: np.ndarray) -> np.ndarray:
        c = center[:, None] if data.ndim == 2 else center
        s = scale_value[:, None] if data.ndim == 2 else scale_value
        if self.operation == "divide":
            stab = self._stabilize(center)
            return data * (stab[:, None] if data.ndim == 2 else stab)
        if self.operation == "subtract":
            return data + c
        if self.operation == "softdivide":
            return c + data * self._ref_scale(c, s)
        a = self._stab_knee(center)  # stab
        a = a[:, None] if data.ndim == 2 else a
        return c + a * np.sinh(np.clip(data / a, -50.0, 50.0))

    # -- DalTransform API -----------------------------------------------------
    def fit(self, data, **kwargs) -> TsNormAn:
        values = _values(data)
        if self.operation == "stab":
            self._fit_stab_params(values)
        center, scale_value = self._reference(values)
        transformed = self._forward(values, center, scale_value)
        if self.outliers is not None:
            frame = pd.DataFrame(transformed)
            transformed = _values(self.outliers.fit(frame).transform(frame))
        self.gmin = float(np.nanmin(transformed))
        self.gmax = float(np.nanmax(transformed))
        self.grange = 1.0 if abs(self.gmax - self.gmin) < self.epsilon else self.gmax - self.gmin
        return self

    def transform(self, data, x=None, **kwargs):
        if x is not None:
            x = self._forward(np.asarray(x, dtype=float), self._center, self._scale)
            return (x - self.gmin) / self.grange
        values = _values(data)
        center, scale_value = self._reference(values)
        transformed = self._forward(values, center, scale_value)
        transformed = (transformed - self.gmin) / self.grange
        self._center, self._scale = center, scale_value
        return _frame(transformed, data)

    def inverse_transform(self, data, x=None, **kwargs):
        if x is not None:
            x = np.asarray(x, dtype=float) * self.grange + self.gmin
            return self._inverse(x, self._center, self._scale)
        values = _values(data) * self.grange + self.gmin
        return _frame(self._inverse(values, self._center, self._scale), data)
