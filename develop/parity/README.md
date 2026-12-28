# R ↔ Python parity — `tspredit` → `pytspredit`

Reproducible artifacts that verify, family by family, that `pytspredit` reproduces the R
package `tspredit`. Methodology and the authoritative verdict matrix: `../parity_result.md` (standard: `../parity.md`).
Canonical cross-port parity authority: `../../../pydaltoolbox/develop/parity.md` (§11).

**Profile:** R — *reimplementation* (R and Python are independent implementations; tolerance
is tied to the mechanism: exact ≤1e-9 for deterministic code, looser for stochastic/backend).

## How it works

Each family has an R generator `<family>.R` that reads a **frozen input** (`tsd.csv` built in
R; `logistic.csv` for the model zoo), runs the R side, and writes a committed JSON reference
`<family>_ref.json`. The Python guard `tests/test_quality_<family>.py` loads that JSON and
compares the Python output to it. The guards are **R-free at test time** (the JSON is
committed), so the suite runs without R; R is needed only to *regenerate* a reference.

## Families

| Family | Generator | Reference | Guard |
|---|---|---|---|
| Normalization | `normalization.R` | `normalization_ref.json` | `test_quality_normalization.py` |
| AN-shift / Envelope / PACF-sig | `an.R` | `an_ref.json` | `test_quality_an.py` |
| Lag selection | `lagmap.R` | `lagmap_ref.json` | `test_quality_lagmap.py` |
| Regressors | `regressors.R` | `regressors_ref.json` | `test_quality_regressors.py` |
| Model zoo | `modelzoo.R` | `modelzoo_ref.json` | `test_quality_modelzoo.py` |
| Filters | `filters.R` | `filters_ref.json` | `test_quality_filters.py` |
| Filters — EMD | `filters_emd.R` | `filters_emd_ref.json` | `test_quality_emd.py` |
| Filters — wavelet | `filters_wavelet.R` | `filters_wavelet_ref.json` | `test_quality_wavelet.py` |
| Multivariate | `multivariate.R` | `multivariate_ref.json` | `test_quality_multivariate.py` |
| Datasets | `datasets.R` | `datasets_ref.json` | `test_quality_datasets.py` |
| Augmentation | `augment.R` | `augment_ref.json` | `test_quality_augment.py` |
| Tuning | `tuning.R` | `tuning_ref.json` | `test_quality_tuning.py` |

`autoarima_benchmark.py` is the **ARIMA++** gate (run manually, ~15–20 s/series): an
algorithmic improvement held to the "beats the baseline" bar, not a value-wise port — see
`../parity.md §5.3`. It has no committed reference or unit guard.

## Regenerate a reference

Run the generator from the repo root with `tspredit` available (each generator's header
states its exact command). Example:

```sh
/c/R/R-4.5.0/bin/Rscript.exe develop/parity/normalization.R   # writes normalization_ref.json
```

References are generated against the **fixed** `tspredit` main (see `../parity.md §3`).
