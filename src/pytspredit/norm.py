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
    "TsAbstractAn",
    "TsNormAn",
    "TsNormDiff",
    "TsNormGminmax",
    "TsNormNone",
    "TsNormSwminmax",
]


def _reconstruct_series(values: np.ndarray) -> np.ndarray:
    """Reconstruct the causal 1-D series from consecutive sliding windows."""
    if values.shape[0] == 0:
        return np.array([], dtype=float)
    if values.shape[0] == 1:
        return values[0, :].copy()
    return np.concatenate([values[0, :], values[1:, -1]])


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

    Centralizes the shared contract of adaptive normalizers:

    - Stores and reads per-window adaptive references (``an_center``,
      ``an_scale``, and the window origin ``an_origin``) on ``DataFrame.attrs``
      (mirroring R's ``attr(data, ...)``), with instance-state fallback for
      plain arrays.
    - Optional successor-margin range calibration (``margin``): folds the
      causal one-step training successors already present inside the sliding
      windows into ``[gmin, gmax]`` and pads the range so known inputs and
      one-step successors occupy ``[margin, 1 - margin]``.
    - Optional causal one-step output envelope (``envelope``): learns the
      observed historical one-step change bounds ``[min_change_, max_change_]``
      at ``fit`` time and clamps inverted one-step forecasts onto
      ``an_origin + [min_change_, max_change_]`` during ``inverse_transform``,
      preventing post-inversion extrapolation bursts across iterative
      multi-step feedback.

    Concrete members are :class:`TsNormAn` (explicit adaptive operator) and
    :class:`~pytspredit.an.TsAn` (horizon-aware gearbox selecting the operator
    in ``fit``).

    Parameters:
        margin (float): Fraction reserved on each side of the normalized range
            in ``[0, 0.5)`` (default ``0.1`` -> ``[0.1, 0.9]``). Set ``0.0`` to
            disable successor-margin padding.
        envelope (bool): When ``True`` (default), clamp inverted forecasts
            (``x``-path of :meth:`inverse_transform`) onto the causal one-step
            historical change envelope learned at ``fit`` time.
        epsilon (float): Numerical floor preventing division by zero
            (default ``1e-8``).

    Porting:
        Interface base for the adaptive-normalization family.
    """

    def __init__(
        self,
        margin: float = 0.1,
        envelope: bool = True,
        epsilon: float = 1e-8,
    ) -> None:
        if not (0.0 <= margin < 0.5):
            raise ValueError("margin must be in [0, 0.5).")
        self.margin = float(margin)
        self.envelope = bool(envelope)
        self.epsilon = float(epsilon)
        self.gmin: float | None = None
        self.gmax: float | None = None
        self.grange: float | None = None
        self.min_change_: float | None = None
        self.max_change_: float | None = None
        self._center: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._origin: np.ndarray | None = None

    def _fit_envelope(self, values: np.ndarray) -> None:
        """Learn causal one-step historical change bounds from training windows."""
        if not self.envelope:
            self.min_change_ = None
            self.max_change_ = None
            return
        series = _reconstruct_series(values)
        if series.size >= 2 and np.isfinite(series).all():
            changes = np.diff(series)
            self.min_change_ = float(np.min(changes))
            self.max_change_ = float(np.max(changes))
        else:
            self.min_change_ = None
            self.max_change_ = None

    def _apply_margin(
        self,
        values: np.ndarray,
        center: np.ndarray,
        scale_value: np.ndarray,
        forward_fn,
    ) -> None:
        """Expand global range with causal one-step successors and reserve margin."""
        if self.margin <= 0.0:
            return
        raw_min = self.gmin
        raw_max = self.gmax
        if values.shape[0] > 1:
            successors = values[1:, -1]
            transformed_succ = forward_fn(successors, center[:-1], scale_value[:-1])
            finite = transformed_succ[np.isfinite(transformed_succ)]
            if finite.size:
                raw_min = min(raw_min, float(finite.min()))
                raw_max = max(raw_max, float(finite.max()))
        width = raw_max - raw_min
        if width < self.epsilon:
            width = 1.0
            raw_min -= 0.5
            raw_max += 0.5
        padding = self.margin * width / (1.0 - 2.0 * self.margin)
        self.gmin = raw_min - padding
        self.gmax = raw_max + padding
        self.grange = self.gmax - self.gmin

    def _store_attrs(
        self,
        frame: pd.DataFrame,
        center: np.ndarray,
        scale_value: np.ndarray,
        origin: np.ndarray,
    ) -> pd.DataFrame:
        frame.attrs["an_center"] = center
        frame.attrs["an_scale"] = scale_value
        frame.attrs["an_origin"] = origin
        self._center = center
        self._scale = scale_value
        self._origin = origin
        return frame

    def _read_attrs(self, data) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if isinstance(data, pd.DataFrame) and "an_center" in data.attrs:
            return (
                data.attrs["an_center"],
                data.attrs["an_scale"],
                data.attrs.get("an_origin"),
            )
        return self._center, self._scale, self._origin

    def _apply_envelope_vec(
        self, inverted: np.ndarray, origin: np.ndarray | None
    ) -> np.ndarray:
        if (
            self.envelope
            and self.min_change_ is not None
            and self.max_change_ is not None
            and origin is not None
        ):
            lower = origin + self.min_change_
            upper = origin + self.max_change_
            return np.clip(inverted, lower, upper)
        return inverted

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

    Normalizes each window relative to an adaptive reference level (mean, EMA,
    or last value) and an optional local scale, via one of four operators
    (``divide``, ``subtract``, ``softdivide``, ``stab``), followed by global
    min-max, optional successor-margin padding (``margin``), and optional
    causal one-step output clamping (``envelope``).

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
        margin (float): Fraction reserved on each side of the global range
            after folding causal one-step training successors (default ``0.1``).
            Pass ``0.0`` for unpadded ``[0, 1]`` scaling.
        envelope (bool): When ``True`` (default), clamp inverted forecasts
            (``x``-path) onto the causal one-step historical change envelope.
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
        margin: float = 0.1,
        envelope: bool = True,
        epsilon: float = 1e-8,
    ) -> None:
        if average not in ("mean", "ema", "last"):
            raise ValueError("average must be 'mean', 'ema', or 'last'.")
        if operation not in ("divide", "subtract", "softdivide", "stab"):
            raise ValueError("operation must be divide/subtract/softdivide/stab.")
        if scale not in ("sd", "mad", "diff_mad", "none"):
            raise ValueError("scale must be sd/mad/diff_mad/none.")
        super().__init__(margin=margin, envelope=envelope, epsilon=epsilon)
        self.outliers = OutliersBoxplot() if outliers == "default" else outliers
        self.nw = nw
        self.average = average
        self.operation = operation
        self.scale = scale
        self.lambda_ = lambda_
        self.kappa = kappa
        self.stab_pi = stab_pi
        self.R0_: float | None = None
        self.pi_: float | None = None
        self.sfloor_: float | None = None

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
        self._apply_margin(values, center, scale_value, self._forward)
        self._fit_envelope(values)
        return self

    def transform(self, data, x=None, **kwargs):
        if x is not None:
            center, scale_value, _ = self._read_attrs(data)
            x = self._forward(np.asarray(x, dtype=float), center, scale_value)
            return (x - self.gmin) / self.grange
        values = _values(data)
        center, scale_value = self._reference(values)
        origin = values[:, -1].copy()
        transformed = self._forward(values, center, scale_value)
        transformed = (transformed - self.gmin) / self.grange
        return self._store_attrs(_frame(transformed, data), center, scale_value, origin)

    def inverse_transform(self, data, x=None, **kwargs):
        center, scale_value, origin = self._read_attrs(data)
        if x is not None:
            x = np.asarray(x, dtype=float) * self.grange + self.gmin
            inverted = self._inverse(x, center, scale_value)
            return self._apply_envelope_vec(inverted, origin)
        values = _values(data) * self.grange + self.gmin
        frame = _frame(self._inverse(values, center, scale_value), data)
        return self._store_attrs(frame, center, scale_value, origin)
