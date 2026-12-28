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





![png](fig/08-adaptive-stab-normalization/output_3_0.png)






![png](fig/08-adaptive-stab-normalization/output_3_1.png)




```python
norm = ts.TsNormAn(operation="stab", scale="sd").fit(w)
t = norm.transform(w)
ts.ts_head(t)
```




             t4        t3        t2        t1        t0
    0  0.034381  0.290330  0.530485  0.739777  0.905140
    1  0.093958  0.334030  0.543337  0.708768  0.820020
    2  0.178788  0.388053  0.553495  0.664778  0.714983
    3  0.283611  0.449040  0.560329  0.610541  0.596558
    4  0.401911  0.513198  0.563412  0.549429  0.472117
    5  0.526323  0.576536  0.562553  0.485242  0.349415




```python
ts.ts_head(norm.inverse_transform(t))
```




             t4        t3        t2        t1        t0
    0  0.000000  0.247404  0.479426  0.681639  0.841471
    1  0.247404  0.479426  0.681639  0.841471  0.948985
    2  0.479426  0.681639  0.841471  0.948985  0.997495
    3  0.681639  0.841471  0.948985  0.997495  0.983986
    4  0.841471  0.948985  0.997495  0.983986  0.909297
    5  0.948985  0.997495  0.983986  0.909297  0.778073



Compare the original and normalized target (`t0`) columns (solid = original, dashed = normalized):


```python
ts.plot_ts_pred(y=w.iloc[:, -1].to_numpy(), yadj=t.iloc[:, -1].to_numpy())
```





![png](fig/08-adaptive-stab-normalization/output_7_0.png)






![png](fig/08-adaptive-stab-normalization/output_7_1.png)



> **What to observe.** The variance-stabilizing `stab` operator maps inputs and one-step
> successors into `[0.1, 0.9]` by default (`margin=0.1`) and `inverse_transform` recovers
> the original windows.

**References:** Ogasawara et al. (2010), *Adaptive Normalization*, IJCNN; Burbidge et al.
(1988), JASA; Bellemare & Wichman (2020), OBES.
