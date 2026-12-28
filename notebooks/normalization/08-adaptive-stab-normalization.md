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

# Adaptive normalization -- variance-stabilizing (`TsNormAn`, `operation="stab"`)

**About the technique**

* The `stab` operator of `TsNormAn` applies a variance-stabilizing inverse hyperbolic sine
  contrast $a \cdot \operatorname{asinh}((x - c) / a)$ with a level-tied knee
  $a = \max(R_0^{1-\pi} |c|^{\pi}, \kappa S_{\text{floor}})$: linear near the local level
  (subtractive limit, $\pi \to 0$) and logarithmic for large moves (divisive limit,
  $\pi \to 1$), with no singularity near zero.

**Didactic goal:** stabilize heteroscedastic or heavy-tailed windows while keeping the
transform invertible and well-behaved near zero.

```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts

y = ts.datasets.tsd()["y"]
w = ts.ts_data(y, 5)
```

Visualize the series used in this example:

```python
_d = ts.datasets.tsd()
ts.plot_ts(x=_d["x"], y=_d["y"])
```


```python
norm = ts.TsNormAn(operation="stab", scale="sd").fit(w)
t = norm.transform(w)
ts.ts_head(t)
```

```python
ts.ts_head(norm.inverse_transform(t))
```

Compare the original and normalized target (`t0`) columns (solid = original, dashed = normalized):

```python
ts.plot_ts_pred(y=w.iloc[:, -1].to_numpy(), yadj=t.iloc[:, -1].to_numpy())
```

> **What to observe.** The variance-stabilizing `stab` operator maps inputs and one-step
> successors into `[0.1, 0.9]` by default (`margin=0.1`) and `inverse_transform` recovers
> the original windows.

**References:** Ogasawara et al. (2010), *Adaptive Normalization*, IJCNN; Burbidge et al.
(1988), JASA; Bellemare & Wichman (2020), OBES.
