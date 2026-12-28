# Filter -- Wavelet (MODWT) (`TsFilWavelet`)

**About the technique**

* `TsFilWavelet` denoises via the native MODWT (removes the finest detail). Native numpy, no dependency.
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





![png](fig/10-wavelet-filter/output_3_0.png)






![png](fig/10-wavelet-filter/output_3_1.png)




```python
out = ts.TsFilWavelet("haar").fit(y).transform(y)
print('first values:', np.round(out[:6], 3))
print('length:', len(out))
```

    first values: [-0.011  0.475  0.77   0.878  0.775  0.485]
    length: 120


Compare the original series with the filtered one:


```python
ts.plot_ts_pred(y=y, yadj=out)
```





![png](fig/10-wavelet-filter/output_6_0.png)






![png](fig/10-wavelet-filter/output_6_1.png)



> **What to observe.** The filtered series has the same length as the input; apply it as a preprocessing step before the sliding-window model.

**References:** Mallat, S. (1989), IEEE TPAMI 11(7); Percival & Walden (2000), *Wavelet Methods for Time Series Analysis*, Cambridge.
