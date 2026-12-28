# EUNITE daily multivariate load dataset (`datasets.eunite`)

**About the dataset**

* `EUNITE` consolidates the EUNITE 2001 electrical load forecasting competition into a
  single daily multivariate table with 6 columns: `load_max` (official daily peak target),
  `load_mean` (daily mean across the 48 half-hourly intervals), `temperature` (daily
  average temperature), `weekday` (1..7), `holiday` (0/1), and `split` (`train`/`test`).


```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts

df = ts.datasets.eunite()
print("shape:", df.shape)
print("url:", ts.datasets.dataset_url("EUNITE"))
df.head()
```

    shape: (30, 6)
    url: https://raw.githubusercontent.com/cefet-rj-dal/tspredbench/refs/heads/main/tspredit/EUNITE.RData





       load_max   load_mean  temperature  weekday  holiday  split
    0       797  681.562500         -7.6        4        1  train
    1       777  714.437500         -6.3        5        0  train
    2       797  729.541667         -3.0        6        0  train
    3       757  687.583333          0.7        7        0  train
    4       707  648.520833         -1.9        1        0  train



Visualize the daily peak load (`load_max`) in the miniature:


```python
ts.plot_ts(y=df["load_max"].to_numpy())
```





![png](fig/02-eunite/output_3_0.png)






![png](fig/02-eunite/output_3_1.png)



**References:** Chen, B.-J., Chang, M.-W., & Lin, C.-J. (2004). *Load forecasting using
support vector machines: a study on EUNITE competition 2001*. IEEE Transactions on Power
Systems, 19(4), 1821-1830.
