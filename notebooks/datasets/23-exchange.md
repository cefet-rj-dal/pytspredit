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

# Exchange Rate daily multivariate benchmark (`datasets.exchange`)

**About the dataset**

* `Exchange` contains daily exchange rates of 8 foreign currencies against the US dollar
  (`AUD`, `GBP`, `CAD`, `CHF`, `CNY`, `JPY`, `NZD`, `SGD`) from 1990 to 2016.

```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts

df = ts.datasets.exchange()
print("shape:", df.shape)
print("url:", ts.datasets.dataset_url("Exchange"))
df.head()
```

Visualize the `AUD` rate in the miniature:

```python
ts.plot_ts(y=df["AUD"].to_numpy())
```

**References:** Lai, G., Chang, W.-C., Yang, Y., & Liu, H. (2018). *Modeling Long- and
Short-Term Temporal Patterns with Deep Neural Networks*. SIGIR, 95-104.
