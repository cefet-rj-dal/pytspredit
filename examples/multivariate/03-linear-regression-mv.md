# Multivariate linear regression (`TsLmMv`)

**About the technique**

* `TsLmMv` regresses the target on the synchronized auxiliaries. With a formula it uses
  known future auxiliaries; with `models_x` it forecasts the auxiliaries first.
* Every multivariate `predict` returns the target `y` forecast (the full system is available too).

**Didactic goal:** forecast the target from aligned covariates with a linear model.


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
lm = ts.TsLmMv(formula="load_max ~ load_mean + temperature").fit(samp.train)
np.asarray(lm.predict(samp.test, steps_ahead=5)).round(4)
```




    array([715.4648, 802.8416, 826.011 , 798.6132, 796.042 ])



Plot the multivariate forecast for the target variable:


```python
pred = lm.predict(samp.test, steps_ahead=5)
ts.plot_ts_pred_mv(samp.train, samp.test, pred, variable="load_max")
```





![png](fig/03-linear-regression-mv/output_4_0.png)






![png](fig/03-linear-regression-mv/output_4_1.png)



> **What to observe.** With known future auxiliaries the fit reproduces R's `lm` (exact); otherwise auxiliaries are modeled.

**References:** Montgomery, Peck & Vining (2012), *Introduction to Linear Regression Analysis*, Wiley; Salles et al. (2023), *TSPredIT*, LNCS 14160.
