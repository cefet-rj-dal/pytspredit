# Tourism Forecasting Competition benchmark (`datasets.tourism`)

**About the dataset**

* `Tourism` is a stratified sample of 90 empirical tourism demand time series (30 monthly,
  30 quarterly, 30 yearly in the full artifact) from the Tourism Forecasting Competition
  (Monash Time Series Forecasting Archive).


```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts

obj = ts.datasets.tourism()
print("frequencies in miniature:", list(obj.keys()))
first_freq = next(iter(obj))
first_series = next(iter(obj[first_freq]))
print("url:", ts.datasets.dataset_url("Tourism"))
print(f"{first_freq}/{first_series}: len={len(obj[first_freq][first_series])}")
```

    frequencies in miniature: ['monthly']
    url: https://raw.githubusercontent.com/cefet-rj-dal/tspredbench/refs/heads/main/tspredit/Tourism.RData
    monthly/T1: len=187


Visualize the first series in the miniature:


```python
ts.plot_ts(y=obj[first_freq][first_series].to_numpy())
```





![png](fig/24-tourism/output_3_0.png)






![png](fig/24-tourism/output_3_1.png)



**References:** Athanasopoulos, G., Hyndman, R. J., Song, H., & Wu, D. C. (2011). *The
tourism forecasting competition*. International Journal of Forecasting, 27(3), 822-844;
Godahewa, R., et al. (2021). *Monash Time Series Forecasting Archive*. NeurIPS.
