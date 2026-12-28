# MLP with augmentation (integrated)

**Didactic goal:** Use integrated tuning to search augmenters alongside the MLP.


```python
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pytspredit as ts

w = ts.ts_data(ts.datasets.tsd()["y"], 6)
samp = ts.ts_sample(w, test_size=5)
tr, te = ts.ts_projection(samp.train), ts.ts_projection(samp.test)
out = te.output.to_numpy().ravel()
```


```python
itune = ts.TsIntegtune(input_size=[4, 5], base_model=ts.TsElm(), folds=5,
    ranges={"nhid": [2, 3, 4], "actfun": ["purelin"]},
    preprocess=[ts.TsNormGminmax()],
    augment=[ts.TsAugNone(), ts.TsAugFlip()], seed=0)
best = itune.fit(tr.input, tr.output)
print("selected:", itune.best_params)
pred = best.predict(te.input.iloc[[0]], steps_ahead=5)
best.evaluate(out, pred)["metrics"]
```

    selected: {'input_size': 4, 'preprocess': 0, 'augment': 0, 'nhid': 3, 'actfun': 'purelin'}





                mse         smape   R2
    0  7.686615e-27  3.038128e-13  1.0



Visualize the selected model's in-sample fit and 5-step forecast:


```python
y_all = np.concatenate([tr.output.to_numpy(), out])
ts.plot_ts_pred(y=y_all, yadj=best.predict(tr.input, steps_ahead=1), ypred=pred)
```





![png](fig/07-mlp-with-augmentation/output_4_0.png)






![png](fig/07-mlp-with-augmentation/output_4_1.png)



> **What to observe.** Augmentation enters the search as another slot to co-optimize.

**References:** Salles et al. (2023), *TSPredIT*, LNCS 14160.
