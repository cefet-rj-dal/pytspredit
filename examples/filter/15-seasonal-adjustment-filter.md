# Filter -- Seasonal adjustment (STL) (`TsFilSeasAdj`)

**About the technique**

* `TsFilSeasAdj` removes the seasonal component via STL decomposition.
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





![png](fig/15-seasonal-adjustment-filter/output_3_0.png)






![png](fig/15-seasonal-adjustment-filter/output_3_1.png)




```python
out = ts.TsFilSeasAdj().fit(y).transform(y)
print('first values:', np.round(out[:6], 3))
print('length:', len(out))
```

    first values: [-0.002  0.054 -0.054  0.024  0.024 -0.004]
    length: 120


Compare the original series with the filtered one:


```python
ts.plot_ts_pred(y=y, yadj=out)
```





![png](fig/15-seasonal-adjustment-filter/output_6_0.png)






![png](fig/15-seasonal-adjustment-filter/output_6_1.png)



> **What to observe.** The filtered series has the same length as the input; apply it as a preprocessing step before the sliding-window model.

**References:** Cleveland, R. B. et al. (1990). STL: a seasonal-trend decomposition based on loess. J. Official Statistics, 6(1), 3-73.
