# Filter -- LOWESS (`TsFilLowess`)

**About the technique**

* `TsFilLowess` locally weighted regression smoothing (robust local polynomial fit).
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





![png](fig/05-lowess-filter/output_3_0.png)






![png](fig/05-lowess-filter/output_3_1.png)




```python
out = ts.TsFilLowess().fit(y).transform(y)
print('first values:', np.round(out[:6], 3))
print('length:', len(out))
```

    first values: [0.317 0.28  0.248 0.221 0.199 0.182]
    length: 120


Compare the original series with the filtered one:


```python
ts.plot_ts_pred(y=y, yadj=out)
```





![png](fig/05-lowess-filter/output_6_0.png)






![png](fig/05-lowess-filter/output_6_1.png)



> **What to observe.** The filtered series has the same length as the input; apply it as a preprocessing step before the sliding-window model.

**References:** Cleveland, W. S. (1979). Robust locally weighted regression and smoothing scatterplots. JASA, 74(368), 829-836.
