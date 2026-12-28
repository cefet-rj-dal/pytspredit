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

# Build multivariate `ts_data` (`ts_data_mv`)

**About the technique**

* `ts_data_mv()` builds the multivariate representation: a target `y` plus aligned
  auxiliary variables, carrying the metadata (target/auxiliaries/representation).
* Every multivariate `predict` returns the target `y` forecast (the full system is available too).

**Didactic goal:** understand the multivariate container the MV models consume.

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
ts.ts_head(mv, 3)
print("target:", mv.mv_y, "| auxiliaries:", mv.mv_x)
```

> **What to observe.** The container carries its metadata through sampling (`ts_sample`).

**References:** Salles et al. (2023), *TSPredIT*, LNCS 14160.
