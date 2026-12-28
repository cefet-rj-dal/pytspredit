---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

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

Visualize the oil temperature target (`OT`) in the miniature:

```python
ts.plot_ts(y=df["OT"].to_numpy())
```

**References:** Zhou, H., et al. (2021). *Informer: Beyond Efficient Transformer for Long
Sequence Time-Series Forecasting*. AAAI, 35(12), 11106-11115.
