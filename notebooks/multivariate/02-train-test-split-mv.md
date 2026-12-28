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

# Train/test split of multivariate data

**About the technique**

* `ts_sample()` splits the multivariate data in time order, preserving the MV metadata
  on both train and test parts.
* Every multivariate `predict` returns the target `y` forecast (the full system is available too).

**Didactic goal:** produce a temporally ordered multivariate holdout.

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
print("train:", samp.train.shape, "| test:", samp.test.shape)
samp.train.mv_representation
```

> **What to observe.** The split is chronological and the metadata propagates to the parts.

**References:** Salles et al. (2023), *TSPredIT*, LNCS 14160.
