# Vector autoregression (`TsVar`)

**About the technique**

* `TsVar` learns the whole multivariate system jointly by OLS over lagged observations,
  choosing the lag order by AICc.
* Every multivariate `predict` returns the target `y` forecast (the full system is available too).

**Didactic goal:** model all variables as one system and forecast them together.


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
var = ts.TsVar(p_max=3).fit(samp.train)
np.asarray(var.predict(steps_ahead=5)).round(4)
```




    array([750.75  , 770.3966, 780.717 , 781.8251, 779.0059])



Plot the multivariate forecast for the target variable:


```python
pred = var.predict(steps_ahead=5)
ts.plot_ts_pred_mv(samp.train, samp.test, pred, variable="load_max")
```





![png](fig/05-vector-autoregression-mv/output_4_0.png)






![png](fig/05-vector-autoregression-mv/output_4_1.png)



> **What to observe.** `TsVar` forecasts the full system; by default `predict` returns the target `y`.

**References:** Lütkepohl, H. (2005), *New Introduction to Multiple Time Series Analysis*, Springer; Salles et al. (2023), *TSPredIT*, LNCS 14160.
