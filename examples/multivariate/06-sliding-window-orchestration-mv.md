# Sliding-window orchestration (`TsRegswMv`, `ts_mv_spec`)

**About the technique**

* `TsRegswMv` coordinates one univariate sliding-window learner per variable
  (`ts_mv_spec`) over a shared `window_size`, forecasting the target recursively.
* Every multivariate `predict` returns the target `y` forecast (the full system is available too).

**Didactic goal:** combine per-variable sliding-window models into a target-centered multivariate forecaster.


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
orch = ts.TsRegswMv(
    model_y=ts.ts_mv_spec(ts.TsKnn(ts.TsNormGminmax(), k=3), variables=["load_max", "load_mean", "temperature"]),
    models_x={"load_mean": ts.ts_mv_spec(ts.TsPeriodic(7)),
              "temperature": ts.ts_mv_spec(ts.TsPeriodic(7))},
    window_size=5).fit(samp.train)
orch.predict(steps_ahead=5).system
```




         load_max   load_mean  temperature
    0  754.666667  669.270833         -3.5
    1  807.000000  744.979167         -1.9
    2  805.000000  718.958333          0.5
    3  794.666667  724.958333         -1.4
    4  808.666667  742.729167         -2.1



Plot the multivariate forecast for the target variable:


```python
pred = orch.predict(steps_ahead=5)
ts.plot_ts_pred_mv(samp.train, samp.test, pred, variable="load_max")
```





![png](fig/06-sliding-window-orchestration-mv/output_4_0.png)






![png](fig/06-sliding-window-orchestration-mv/output_4_1.png)



> **What to observe.** `ts_mv_spec` wires each variable to its own model; `predict().system` holds the full multivariate forecast.

**References:** Salles et al. (2023), *TSPredIT*, LNCS 14160.
