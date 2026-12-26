"""R-free parity guard for the ARIMA++ CV selection metric (``metric="mase"``).

Locks the deterministic metric arithmetic ported from ``ts_arima.R``
(``arima_mase`` / ``arima_smape``). The reference values below are the exact
output of the R helpers on the same fixed vectors (verified via
``develop/parity`` smoke test: R ``tspredit:::arima_mase`` / ``arima_smape``):

    a = c(10, 12, 11, 13); p = c(9, 13, 10, 15); train = c(1,3,2,5,4,7,6,9)
    arima_mase(a, p, train)  -> 0.625
    arima_smape(a, p)        -> 0.1058395989...

The ARIMA++ order *selection* under ``auto="cv"`` is backend-approximate
(``statsmodels`` vs ``stats::arima`` MLE), so only the metric arithmetic and the
metric being selectable are locked here -- not a bit-identical selected order.
"""
import numpy as np

from pytspredit import arima as A

_A = [10, 12, 11, 13]
_P = [9, 13, 10, 15]
_TRAIN = [1, 3, 2, 5, 4, 7, 6, 9]


def test_mase_helper_matches_r_exactly():
    # MAE = mean(|[1,-1,1,-2]|) = 1.25 ; naive scale = mean(|diff(train)|) = 2.0
    assert abs(A._mase(_A, _P, _TRAIN) - 0.625) <= 1e-12


def test_smape_helper_matches_r():
    assert abs(A._smape(_A, _P) - 0.10583959899318417) <= 1e-9


def test_mase_undefined_scale_is_nan():
    # flat training prefix -> naive one-step scale 0 -> undefined MASE (NaN)
    assert np.isnan(A._mase(_A, _P, [3.0, 3.0, 3.0, 3.0]))


def test_metric_is_selectable_and_default_is_smape():
    # default stays smape (backward compatible); mase is accepted end to end
    assert A.TsArima(auto="cv").metric == "smape"
    assert A.TsArima(auto="cv", metric="mase").metric == "mase"
