# Filter -- Winsorization (`TsFilWinsor`)

**About the technique**

* `TsFilWinsor` caps extreme values at robust percentiles (limits outliers).
* A filter is a `DalTransform` taking a 1-D series and returning a filtered series of the same length.

**Didactic goal:** see how the filter cleans the raw series before modeling.


```python
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pytspredit as ts

y = ts.datasets.examples_tsd()["noisy_spikes"].to_numpy()
```

Visualize the raw series:


```python
ts.plot_ts(y=y)
```





![png](fig/07-winsor-filter/output_3_0.png)






![png](fig/07-winsor-filter/output_3_1.png)




```python
out = ts.TsFilWinsor().fit(y).transform(y)
print('first values:', np.round(out[:6], 3))
print('length:', len(out))
```

    first values: [-0.092  0.633  0.725  0.999  0.788  0.523]
    length: 120


Compare the original series with the filtered one:


```python
ts.plot_ts_pred(y=y, yadj=out)
```





![png](fig/07-winsor-filter/output_6_0.png)






![png](fig/07-winsor-filter/output_6_1.png)



> **What to observe.** The filtered series has the same length as the input; apply it as a preprocessing step before the sliding-window model.

**References:** Hastings et al. (1947); Tukey, J. W. (1962). The future of data analysis. Annals of Math. Stat.
