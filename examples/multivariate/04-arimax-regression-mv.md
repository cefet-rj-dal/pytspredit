# ARIMA with external regressors (`TsArimax`)

**About the technique**

* `TsArimax` is the singular-multivariate counterpart of `TsArima`: ARIMA on the target
  with the auxiliaries as `xreg`.
* Every multivariate `predict` returns the target `y` forecast (the full system is available too).

**Didactic goal:** forecast the target with ARIMA plus exogenous regressors.


```python
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pytspredit as ts

# Unified daily EUNITE multivariate dataset: target = load_max,
# auxiliaries = load_mean and temperature.
df = ts.datasets.eunite()[["load_max", "load_mean", "temperature"]]
mv = ts.ts_data_mv(df, y="load_max")
samp = ts.ts_sample(mv, test_size=5)
```


```python
ax = ts.TsArimax(p=2, d=0, q=0).fit(samp.train)
np.asarray(ax.predict(samp.test, steps_ahead=5)).round(4)
```




    array([715.9315, 802.7501, 826.3107, 798.4815, 795.8911])



Plot the multivariate forecast for the target variable:


```python
pred = ax.predict(samp.test, steps_ahead=5)
ts.plot_ts_pred_mv(samp.train, samp.test, pred, variable="load_max")
```





![png](fig/04-arimax-regression-mv/output_4_0.png)






![png](fig/04-arimax-regression-mv/output_4_1.png)



> **What to observe.** Explicit `(p,d,q)` keeps the example fast; auxiliaries enter through `xreg`.

**References:** Box, Jenkins, Reinsel & Ljung (2015), *Time Series Analysis*, Wiley; Salles et al. (2023), *TSPredIT*, LNCS 14160.
