# Adaptive normalization -- AN-shift gearbox (`TsAn`)

**About the technique**

* `TsAn` is the experiment-line entry point for adaptive normalization. During `fit(data)`,
  it causally selects one of three gears (`"S"` subtract, `"L"` last-value anchor with
  `diff_mad`, or `"D"` saturating divide via `stab`) from the reconstructed training series,
  calibrates the global range with one-step successor margin (`margin=0.1`), and clamps
  inverted one-step forecasts onto the causal historical change envelope (`envelope=True`).

**Didactic goal:** plug `TsAn()` and automatic PACF lag detection (`TsLagmap("pacf_sig")`)
directly into a sliding-window forecasting pipeline (`TsRegSW`) with iterative multi-step
feedback.


```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts

d = ts.datasets.tsd()
w = ts.ts_data(d["y"], 10)
samp = ts.ts_sample(w, test_size=5)
io_tr = ts.ts_projection(samp.train)
io_te = ts.ts_projection(samp.test)
```

Fit `TsKnn` with `TsAn()` preprocessing and `TsLagmap(method="pacf_sig")`:


```python
model = ts.TsKnn(
    preprocess=ts.TsAn(),
    input_map=ts.TsLagmap(method="pacf_sig"),
).fit(io_tr.input, io_tr.output)

print("Selected gear:", model.preprocess.gear)
print("Selected lags:", model.input_map.lags)
```

    Selected gear: S
    Selected lags: [2 1]


Forecast 5 steps ahead by iterative feedback and evaluate:


```python
pred = model.predict(io_te.input.iloc[[0]], steps_ahead=5)
ev = model.evaluate(io_te.output, pred)
ev["metrics"]
```




            mse     smape        R2
    0  0.000461  0.111518  0.996015



Plot training series, actual test values, and multi-step predictions:


```python
import numpy as np

yadj = model.predict(io_tr.input, steps_ahead=1)
y_all = np.concatenate([io_tr.output.to_numpy(), io_te.output.to_numpy()])
ts.plot_ts_pred(y=y_all, yadj=yadj, ypred=pred)
```





![png](fig/10-adaptive-shift-normalization/output_7_0.png)






![png](fig/10-adaptive-shift-normalization/output_7_1.png)



> **What to observe.** `TsAn()` requires no data at construction time and fits cleanly inside
> `TsRegSW` and `TsIntegtune`. At each feedback step, `inverse_transform` automatically
> enforces the causal one-step change envelope learned during `fit`.

**References:** Ogasawara et al. (2010), *Adaptive Normalization*, IJCNN; Taylor (1961),
*Nature*; Efron & Tibshirani (1993).
