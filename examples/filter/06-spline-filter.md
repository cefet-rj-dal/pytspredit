# Filter -- Smoothing spline (`TsFilSpline`)

**About the technique**

* `TsFilSpline` fits a penalized cubic smoothing spline.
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





![png](fig/06-spline-filter/output_3_0.png)






![png](fig/06-spline-filter/output_3_1.png)




```python
out = ts.TsFilSpline().fit(y).transform(y)
print('first values:', np.round(out[:6], 3))
print('length:', len(out))
```

    first values: [0.105 0.492 0.765 0.865 0.748 0.43 ]
    length: 120


Compare the original series with the filtered one:


```python
ts.plot_ts_pred(y=y, yadj=out)
```





![png](fig/06-spline-filter/output_6_0.png)






![png](fig/06-spline-filter/output_6_1.png)



> **What to observe.** The filtered series has the same length as the input; apply it as a preprocessing step before the sliding-window model.

**References:** Craven, P. & Wahba, G. (1978). Smoothing noisy data with spline functions. Numerische Mathematik, 31, 377-403.
