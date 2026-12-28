# ETTh1 hourly multivariate benchmark (`datasets.etth1`)

**About the dataset**

* `ETTh1` (Electricity Transformer Temperature — hourly) is a standard multivariate
  benchmark with 7 continuous features (`HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`,
  and oil temperature target `OT`) plus `date`.


```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts

df = ts.datasets.etth1()
print("shape:", df.shape)
print("url:", ts.datasets.dataset_url("ETTh1"))
df.head()
```

    shape: (30, 8)
    url: https://raw.githubusercontent.com/cefet-rj-dal/tspredbench/refs/heads/main/tspredit/ETTh1.RData





                      date   HUFL   HULL   MUFL   MULL   LUFL   LULL         OT
    0  2016-07-01 00:00:00  5.827  2.009  1.599  0.462  4.203  1.340  30.531000
    1  2016-07-01 01:00:00  5.693  2.076  1.492  0.426  4.142  1.371  27.787001
    2  2016-07-01 02:00:00  5.157  1.741  1.279  0.355  3.777  1.218  27.787001
    3  2016-07-01 03:00:00  5.090  1.942  1.279  0.391  3.807  1.279  25.044001
    4  2016-07-01 04:00:00  5.358  1.942  1.492  0.462  3.868  1.279  21.948000



Visualize the oil temperature target (`OT`) in the miniature:


```python
ts.plot_ts(y=df["OT"].to_numpy())
```





![png](fig/22-etth1/output_3_0.png)






![png](fig/22-etth1/output_3_1.png)



**References:** Zhou, H., et al. (2021). *Informer: Beyond Efficient Transformer for Long
Sequence Time-Series Forecasting*. AAAI, 35(12), 11106-11115.
