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

Visualize the daily peak load (`load_max`) in the miniature:

```python
ts.plot_ts(y=df["load_max"].to_numpy())
```

**References:** Chen, B.-J., Chang, M.-W., & Lin, C.-J. (2004). *Load forecasting using
support vector machines: a study on EUNITE competition 2001*. IEEE Transactions on Power
Systems, 19(4), 1821-1830.
