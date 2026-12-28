# Adaptive normalization -- AN-shift gearbox (`TsAn`)

**About the technique**

* `TsAn` is the experiment-line entry point for adaptive normalization. During `fit(data)`,
  it causally selects one of three gears (`"S"` subtract, `"L"` last-value anchor with
  `diff_mad`, or `"D"` saturating divide via `stab`) from the reconstructed training series,
  calibrates the global range with one-step successor margin (`margin=0.1`), and clamps
  inverted one-step forecasts onto the causal historical change envelope (`envelope=True`).

**Didactic goal:** plug `TsAn()` and automatic PACF lag detection (`TsLagmap("pacf_sig")`)
directly into a sliding-window forecasting pipeline (`TsRegSW`) on the multiplicative
synthetic series `examples_tsd["multiplicative"]`, where variance grows proportionally to
the level.


```python
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pytspredit as ts

d = ts.datasets.examples_tsd()
y = d["multiplicative"].to_numpy()
w = ts.ts_data(y, 13)
samp = ts.ts_sample(w, test_size=12)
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
    Selected lags: [9 7 6 5 4 3 2 1]


Forecast 12 steps ahead by iterative feedback and evaluate:


```python
pred = model.predict(io_te.input.iloc[[0]], steps_ahead=12)
ev = model.evaluate(io_te.output, pred)
ev["metrics"]
```




            mse     smape        R2
    0  2.237663  0.045277  0.866204



Plot training series, actual test values, and multi-step predictions:


```python
yadj = model.predict(io_tr.input, steps_ahead=1)
y_all = np.concatenate([io_tr.output.to_numpy(), io_te.output.to_numpy()])
ts.plot_ts_pred(y=y_all, yadj=yadj, ypred=pred)
```





![png](fig/10-adaptive-shift-normalization/output_7_0.png)






![png](fig/10-adaptive-shift-normalization/output_7_1.png)



> **What to observe.** On the multiplicative regime, `TsAn()` automatically engages gear
> `"D"` (saturating divide) during `fit()`, while `TsLagmap("pacf_sig")` selects the
> significant causal lags. At each iterative feedback step, `inverse_transform` enforces
> the causal one-step change envelope learned during `fit()`.

**References:** Ogasawara et al. (2010), *Adaptive Normalization*, IJCNN; Taylor (1961),
*Nature*; Efron & Tibshirani (1993).
