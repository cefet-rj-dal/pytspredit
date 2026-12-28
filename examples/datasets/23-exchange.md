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

    shape: (30, 8)
    url: https://raw.githubusercontent.com/cefet-rj-dal/tspredbench/refs/heads/main/tspredit/Exchange.RData





          AUD     GBP       CAD       CHF       CNY       JPY     NZD       SGD
    0  0.7855  1.6110  0.861698  0.634196  0.211242  0.006838  0.5930  0.525486
    1  0.7818  1.6100  0.861104  0.633513  0.211242  0.006863  0.5940  0.523972
    2  0.7867  1.6293  0.861030  0.648508  0.211242  0.006975  0.5973  0.526316
    3  0.7860  1.6370  0.862069  0.650618  0.211242  0.006953  0.5970  0.523834
    4  0.7849  1.6530  0.861995  0.656254  0.211242  0.006940  0.5985  0.527426



Visualize the `AUD` rate in the miniature:


```python
ts.plot_ts(y=df["AUD"].to_numpy())
```





![png](fig/23-exchange/output_3_0.png)






![png](fig/23-exchange/output_3_1.png)



**References:** Lai, G., Chang, W.-C., Yang, Y., & Liu, H. (2018). *Modeling Long- and
Short-Term Temporal Patterns with Deep Neural Networks*. SIGIR, 95-104.
