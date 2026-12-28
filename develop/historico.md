# Histórico — pytspredit (port Python do tspredit)

Relato cronológico do trabalho concluído. Os próximos passos estão em
`planejamento.md`; a correspondência de classes em `mapeamento.md`; a metodologia de
paridade em `parity.md`. Ao concluir uma atividade, registramos aqui.

Projeto: port Python do pacote R **tspredit** (UFCIRJ, lab DAL) — previsão de séries
temporais com pré-processamento sintonizável —, preservando a **Experiment Line** (API
uniforme `fit`/`action`/`predict`/`transform`/`evaluate`/`set_params`). Depende apenas do
`pydaltoolbox` (já no PyPI). É o passo **antes** do `pyharbinger` (que depende dos dois).
Princípios: embrulhar scikit-learn/numpy/pandas/statsmodels/scipy com adapters finos e
**fiéis ao default do R** (quality-faithful); back-implementar nativamente só o que é
nicho/atípico; docstrings com Teoria + `References:` + `Porting:`; bug em qualquer lado
corrige-se nos dois repositórios; comparar R vs Python a cada passo.

---

## Bloco A / v1 — pipeline de previsão univariado

### 0.1.0 — fundação (publicada no PyPI, 2026-11-18)
Consolidada em milestones (M0→M4), cada uma em branch própria, com paridade R vs Python
verificada antes de pausar para revisão do Eduardo.
- **M0 — Scaffolding:** `pyproject` (deps `pydaltoolbox` + `statsmodels`), layout
  `src/pytspredit/`, pipeline de docs executáveis (`notebooks/**/*.md` → `examples/**/*.md`),
  `develop/` (PROMPT + planejamento + deploy), README.
- **M1 — Núcleo de dados:** `ts_data` (janela deslizante), `ts_projection`, `ts_sample`,
  `adjust_ts_data`, `ts_head`, `datasets.tsd()` (CSV extraído do `.RData`). **Paridade:
  dim/colunas/valores idênticos ao R.** (Descoberta: `tsd` tem 41 linhas, `y=sin(x)`,
  `x=seq(0,10,0.25)` — não 100 como a `data.R` sugere.)
- **M2 — Substrato de modelagem:** `TsReg` + `TsRegSW` (com `steps_ahead`); normalizações
  (`TsNormNone/Gminmax/Swminmax/Diff/An`); `TsLagmap` (**12 estratégias**). **Paridade:**
  7 configs de norm ≤1e-13; **as 12 estratégias de lag idênticas** (MI/mRMR com
  `method='median_unbiased'` = quantile type 8 do R; acf/pacf via statsmodels
  `adjusted=False`/`method='ywm'`); evaluate (MSE/sMAPE/R2) idêntico. Duas tolerâncias
  documentadas: lag sazonal com `seasonality=None` (periodograma vs `forecast::findfrequency`
  — passar `seasonality` explícito p/ paridade exata); `TsNormNone` caminho-x devolve `x`
  inalterado (o R devolvia a matriz de janelas, bug latente no pipeline sliding-window).
- **M3 — Regressores:** `TsKnn/TsElm/TsRf/TsSvm/TsMlp` (wrappers sklearn; ELM próprio) +
  `TsArima` (statsmodels; estende `TsReg`, opera na série `sw=1`). **Paridade end-to-end
  (tsd, 5 passos):** knn `max|Δ|=4.7e-9` e elm `4.8e-9` (exatos — determinísticos; ELM
  purelin+nhid≥nlags == OLS), svm `2.5e-4`, arima `6.0e-4` (quase-exato), rf `3.6e-2` e
  mlp `2.2e-2` (tolerância de RNG do backend). SVM = SVR + StandardScaler em X +
  TransformedTargetRegressor (espelha `e1071` scale=TRUE), gamma='scale'.
- **M4 — Tuning + fecho:** `TsTune` + `TsIntegtune` (sobre `DalTune`; grid CV minimizando
  MSE) + `TsAugNone` (identidade). Build + `twine check` OK; **install em venv limpo OK**
  (pegou um bug real: `row.to_numpy()` read-only no numpy novo → cópia explícita no predict
  multi-step do `TsRegSW`). 60 testes, 28 símbolos públicos.
- **Descoberta R:** `ts_norm_none` do R tem bug real (transform caminho-x devolve a matriz
  de janelas; `ts_mlp`+`ts_norm_none` também quebra). Patch de uma linha proposto e depois
  **merjado no `tspredit` main (2026-11-19, b2b1467)** — paridade futura pode rodar contra
  o main direto.

---

## Ciclo 1 — baixa dependência, um tema por release

- **0.2.0 — Zoo de modelos** *(0 dep nova)* **[PUBLICADO 2026-11-19]**: `TsDeterministic`
  (+`TsPeriodic`/`TsPersist`, nativos) · `TsDarima` (modelo **linear sobre janelas**, não
  ARIMA distribuído) · `TsWarma` (lm + normalização local por passo + `ndiffs` via KPSS do
  statsmodels). Ambos usam um `_RLinear` privado que **reproduz o `lm` do R** em designs
  rank-deficientes (descarta colunas aliased, **não** min-norm lstsq do sklearn).
  **Paridade (vs o branch R corrigido): deterministic exato; darima/warma ≤4.8e-9**
  (inclusive no caso degenerado seno-puro). Lição reusável: `lm` do R vs
  `LinearRegression` do sklearn divergem em designs colineares — portar modelos lineares
  de janela com a abordagem de descarte de colunas do `_RLinear`.
- **0.3.0 — Augmentation** *(0 dep, nativo)* **[PUBLICADO 2026-11-20]**: `TsAugFlip/
  Stretch/Shrink/Wormhole` (determinísticos, paridade exata ≤5e-15; wormhole 0.0) +
  `TsAugJitter/Awareness/Awaresmooth` (RNG: rnorm/rexp/sample → valores diferem do R, mas
  algoritmo + escala de ruído fiéis; jitter sd=0.4395701 bate). Ativa o slot `augment` do
  `TsIntegtune`.
- **0.4.0 — Filtros (baixa dep)** *(+`scipy` core)* **[PUBLICADO 2026-11-20]**: 16 filtros.
  **Paridade:** 9 EXATOS ~5e-9 (`none/ma/ema/winsor/recursive/fft/smooth` + `hp` [solve
  manual] + `gabor` [kernel+conv manual]); `lowess` (statsmodels, `delta=0.01*(n-1)`,
  it=3) e `kalman` (KF local-level, init difusa P0=1e7) também ~5e-9; `ses` quase-exato
  (8e-5). Tolerância de backend documentada: `qes` (HoltWinters-trend ~0.13), `seas_adj`
  (STL R vs statsmodels ~1.2), `spline` (`smooth.spline` vs `make_smoothing_spline` ~0.14).
  (Nota: committado direto na main, sem branch de milestone — ff/limpo mesmo assim.)
- **0.5.0 — Multivariado + plot** *(+`matplotlib` core)* **[PUBLICADO 2026-11-21]**:
  `multivariate.py` = `TsDataMv` (subclasse de DataFrame com metadados) + `ts_data_mv`/
  `adjust_ts_data_mv` + `ts_mv_spec`/`TsMvSpec` + `TsRegswMv` (orquestrador sliding-window)
  + `TsRegMv` + `TsLmMv` (reusa `_RLinear`) + `TsVar` (OLS nativo + AICc) + `TsArimax`
  (statsmodels ARIMA+exog) + `TsMvPrediction`. `plot.py` = `plot_ts_pred` (port matplotlib
  do `grf_ts_pred` do daltoolbox, ausente no pydaltoolbox) + `plot_ts_pred_mv`.
  **Paridade (orquestração exata):** `TsVar` ~1e-6 · `TsLmMv` (futuro conhecido) 4.97e-9 ·
  `TsRegswMv` (KNN + aux periódico) idêntico a 8 casas · `TsArimax` tolerância de backend
  (~1.4e-1) · ELM/RF/MLP MV = tolerância RNG/backend. Lições reusáveis: (1) ELM-purelin ==
  OLS exato só quando `nhid == n_features`; com `nhid>features` a extrapolação multi-step
  depende da projeção aleatória; (2) `stats::filter(y, rep(1/3,3), sides=1)` dá NA nos 2
  primeiros → no Python `rolling(3)` (min_periods=3) + preencher NA com `y`.
- **Varredura de doc (0.5.0):** toda classe pública passou a trazer `References:` (citações
  copiadas do `@references` do R) + `Porting:` (arquivo R + nível exact/approximate/adapted
  + adaptações). Cobertos todos os módulos. Fica o padrão para as próximas releases.
- **0.6.0 — Benchmark (parte leve)** *(0 dep nova)* **[IMPLEMENTADO, branch
  `milestone-0.6.0-benchmark`, aguardando revisão]**: fecha o Ciclo 1. `datasets.py`
  reescrito com loader genérico por `kind` + 20 acessores (+`tsd`) das **miniaturas
  Eidolon** (CSV/JSON + `manifest.json{url,kind,schema}`) + `catalog`/`list_datasets`/
  `dataset_url`. `benchmark.py` = `TsPredBench` (harness datasets×modelos → DataFrame
  tidy `[dataset, model, mse, smape, r2]`; factories ou instâncias; célula que falha →
  `nan`+`error`). **Arquitetura Eidolon** (Calmon et al., 2026, BreSci): miniatura
  compacta + url do completo, preservando o contrato (identidade/schema/url); a
  serialização Python é a instanciação do contrato, não do `.RData`. **Gerador canônico
  no `tspredbench`:** `etl/02-build-minidata.R` estendido para emitir R `.RData` (`data/`,
  inalterado) **e** Python (`data/python/`) do mesmo objeto encolhido → R↔Python idênticos
  por construção; sincronizado para `src/pytspredit/data/` (+`tsd` local). **Paridade
  committada (primeira sob o ritual):** `develop/parity/datasets.R` gera
  `datasets_ref.json`; `tests/test_quality_datasets.py` compara as 20 miniaturas ao R
  elemento-a-elemento (≤1e-9), R-free no teste — **todas batem** (numérico + labels
  `split`/`date`). Achados reusáveis: (1) `rdata` descarta `attr(url)` + puxa `xarray`
  → CSV/JSON+manifest é mais leve/fiel; (2) colunas all-null viram `object` no pandas (vs
  `NA_real_` no R) e rownames viram `_row` → loader corrige (`_coerce_numeric`+`_row`→índice).
  **Decisão:** `TsPredBench` é interface nova (o R `tspredbench.R` é só doc de datasets, sem
  harness) → `Porting: n/a`. 185 testes, ruff limpo, 13 notebooks (novo `benchmark/01`).

## Ciclo 2 — dependências pesadas (extras) + back-implementation/++

- **0.7.0 — Filtros de decomposição (EMD), NATIVO** *(0 dep nova)* **[IMPLEMENTADO, branch
  `milestone-0.7.0-emd`]**: inicia o Ciclo 2, mas com um **pivô** (Eduardo, 2026-11-23). O
  plano era embrulhar PyEMD (extra `[emd]`); após análise, **back-implementamos EMD/EEMD
  nativo** (`emd.py`, numpy+scipy já no núcleo → **0 dep**, cai o extra). `TsFilEmd`/`TsFilRemd`
  em `filters.py` sobre o engine nativo. **Análise que motivou o pivô:** benchmark R `hht`
  vs PyEMD vs nativo — o `hht` é **~60× mais lento** que PyEMD e **~1800×** que um EMD nativo
  (9,3s vs 5ms em n=2048); o nativo tem **reconstrução perfeita** e **denoising ≥ PyEMD**
  (R² 0.971 vs 0.963), com scipy já no núcleo. **++ honesto:** redução de dep + velocidade +
  canonicalização (Python dono; R backporta e **dropa `hht`**), **não** um algoritmo novo —
  **CEEMDAN (candidato da literatura) foi testado e REJEITADO pelo gate §1b** (não melhora o
  denoising dos filtros, só custa 2.7×; protótipo guardado). **Paridade committada:**
  `develop/parity/filters_emd.R` (referência `hht`) + `tests/test_quality_emd.py` com
  invariante de **qualidade** (melhora de R² + remove outlier tão bem ou melhor que `hht`),
  não valor-a-valor (EMD estocástico/backend). PyEMD/`hht` **só dev** (validação). Achado:
  o `tsd` (seno puro) é degenerado p/ EMD (IMF1 = o próprio sinal) → correlação não serve;
  o invariante é o resultado do denoising. 194 testes, ruff limpo, notebook
  `filter/02-emd-filters`.

- **0.8.0 — Wavelet (MODWT), NATIVO** *(0 dep nova)* **[IMPLEMENTADO, branch
  `milestone-0.8.0-wavelet`]**: segundo back-implementation do Ciclo 2, mesmo pivô do EMD
  (Eduardo, 2026-11-23). Em vez de embrulhar PyWavelets (extra `[wavelet]`), **MODWT nativo**
  em `wavelet.py` (**numpy puro — nem scipy → 0 dep**). `TsFilWavelet` (zera D1, `fit`
  seleciona melhor filtro por R²) sobre ele; haar/d4/la8/bl14/c6 (coef. do R `wavelets`
  hardcoded). **Diferença-chave vs EMD:** MODWT é transformada **linear determinística** →
  paridade **valor-a-valor ~5e-6** com o R (não quality-level); mais fiel que `pywt.swt`
  (convenção diferente) — e o PyWavelets nem estava instalado. **Análise do ++:** thresholding
  de Donoho-Johnstone (método canônico de denoising) **avaliado e REJEITADO pelo gate** (soft/
  hard/por-nível → R² 0.23–0.25 vs 0.97 do zero-D1; MODWT redundante exige translation-invariant,
  pesquisa sem ganho garantido). ++ honesto = redução de dep + exatidão + canonicalização
  (R dropa `wavelets`). Achado: c6 reconstrói só a ~1e-6 (coef. coiflet publicados são
  aproximados, igual no R). **Paridade committada valor-a-valor:** `develop/parity/
  filters_wavelet.R` + `tests/test_quality_wavelet.py` (≤1e-5 vs R, R-free). 203 testes, ruff
  limpo, notebook `filter/03-wavelet-filter`.

- **0.9.0 — Datasets completos (`loadfulldata`), 0 DEP** **[IMPLEMENTADO, branch
  `milestone-0.9.0-loadfulldata`]**: terceiro e último back-implementation do Ciclo 2.
  **Pivô (Eduardo):** em vez do extra `[bench]=rdata` planejado, **CSV.gz/JSON.gz
  pandas-nativo, 0 dep**. Decidido por benchmark real de tamanho: CSV puro ~9× o `.RData`
  (grande demais), mas **CSV.gz ≈ `.RData`** (NN5: 157/1422/**352**/693KB p/ RData/CSV/CSV.gz/
  parquet) — **parquet perdeu em tamanho E exige `pyarrow`**; `gzip` é stdlib e
  `pd.read_csv(compression="gzip")` é pandas-núcleo → 0 dep. `datasets.loadfulldata(nome)`
  baixa a `full_url` do manifest (urllib stdlib) → pandas/gzip → mesma estrutura do loader da
  miniatura. **ETL do tspredbench estendido** (`02-build-minidata.R`, branch `full-data-python`):
  publica os completos em `data/python_full/*.csv.gz|.json.gz` + `full_url` no manifest.
  Miniaturas seguem CSV/JSON puro. Paridade: miniatura = `head(30)` do full (exato por
  construção); teste via `file://` (R-free, sem rede). 207 testes, ruff limpo. **Com isso o
  Ciclo 2 fechou SEM nenhuma dep nova** — hht, wavelets e rdata todos eliminados.

- **0.10.0 — ARIMA++ (auto-seleção nativa), 0 DEP** **[IMPLEMENTADO, branch
  `milestone-0.10.0-autoarima`]**: fecha o Ciclo 2 e é o **primeiro ++ ALGORÍTMICO** (os
  outros foram redução-de-dep). `TsArima(auto="cv")` ataca 2 fraquezas do `auto.arima`:
  (1) **candidatos dirigidos por ACF/PACF** (lags significativos entram; sazonal 12 testado)
  em vez do cap fixo 5; (2) **seleção por CV rolling-origin casada ao horizonte** (sMAPE
  out-of-sample) em vez do AICc in-sample. `auto="aicc"` continua default (compat). **Processo
  de validação (iterativo, gate §1b):** 1º teste (seno puro) reprovou — seno é determinístico,
  não-AR; 2º (AR(12) real) ganhou; 3º (NN5 real) **reprovou com CV de 1-passo** (0.1655 vs
  0.1565) → diagnóstico: **a CV tem que casar o horizonte da previsão**; com CV multi-step
  casada **passou: ~14% melhor (0.1352 vs 0.1565, 4/4), recupera o lag 7**. Lição reusável: em
  auto-seleção por CV, o horizonte da CV deve ser o horizonte de previsão. Benchmark committado
  `develop/parity/autoarima_benchmark.py`. Notebook `prediction/04-arima-plus`.

> **Estado ao fim do Ciclo 1 (parcial):** 0.1.0→0.5.0 publicados; `main` é a única branch
> (todas as milestone branches, já merjadas, foram deletadas local+remoto a pedido do
> Eduardo). 140 testes verdes, 68 símbolos públicos, 12 notebooks de exemplo. Falta o
> **0.6.0** (benchmark, parte leve) para fechar o Ciclo 1, depois o Ciclo 2 (deps pesadas).

---

## Maturidade — adoção das práticas do pydaltoolbox (2026-11-23)

Decidido com o Eduardo trazer as quatro passadas de maturidade do pydaltoolbox
(0.21→0.24) para o pytspredit. **Este passo (scaffold):** criados `develop/historico.md`
(este arquivo), `develop/mapeamento.md` (tabela R↔Python) e `develop/parity.md`
(metodologia de paridade); `planejamento.md` atualizado com a §1c e as passadas de
maturidade no roadmap. A partir do **0.6.0** a paridade passa a ser **committada**
(`develop/parity/` + `tests/test_quality_*`). Exemplos 1:1 (um por classe portada) e
auditoria de crédito (Python + R) ficam como passadas finais perto da 1.0.0. Ver
`planejamento.md` §1c e §5.4/Maturidade.

### Publicações 0.6.0→0.10.0 e backports R (2026-11-23)
- **0.6.0→0.10.0 PUBLICADOS no PyPI**; todas as milestone branches do Ciclo 2 ff-merjadas na
  main. O Ciclo 2 inteiro fechou **sem nenhuma dep nova**.
- **Backport R completo (tspredit)**, espelhando os nativos do Python e **removendo 3
  dependências**: EMD/EEMD nativo (base R + `stats::splinefun`) → **dropa `hht`**; MODWT
  nativo (base R) → **dropa `wavelets`**; ARIMA++ + seleção de ordem nativa (`stats::arima`,
  KPSS/ACF/PACF próprios) + `findfrequency` nativo → **dropa `forecast`** (eram 4 usos:
  ts_arima, ts_arimax, ts_warma, tslagutils). DESCRIPTION → **v2.0.737** (numeração Boeing).
  Validado `R CMD INSTALL` limpo sem as 3 libs. Gotcha corrigido: `stats::arima(xreg=NULL)`
  guardava símbolo `xreg` no call → omitir `xreg` quando NULL.

### M1 — organização de docs (espelha pydaltoolbox 0.20) · M2 — exemplos 1:1 (2026-11-23)
- **M1:** regenerar `examples/` sem `hht`/`wavelets`/`forecast`; R já usa notebooks/examples.
- **M2 COMPLETO** (branch `milestone-m2-examples`, dev-only, depois **já ff-merjada na main**):
  **~104 notebooks um-por-classe** em 11 famílias (tsdata/normalization/lagmapping/augment/
  filter/prediction/tuning/multivariate/datasets/custom/tutorial), todos verdes; famílias torch
  fora de escopo. Pacote 1 (núcleo) + Pacote 2 (datasets/custom/tutorial), espelhando o split
  0.21/0.22 do pydaltoolbox. Gotchas: conversor aceita UM argumento; `TsNormDiff` perde 1
  coluna (input_size < sw-1 ao diferenciar); `prediction/10-arima-plus` (auto="cv") é o lento.

### 0.11.0 — `fit_arima` exportado + sentinela (0,0,0) (2026-11-24) **[PUBLICADO no PyPI]**
A auto.arima nativa (sem `forecast`) virou função **pública/exportada** `fit_arima(series,
auto="aicc"|"cv", ...)` nos **dois lados** (Python `pytspredit.fit_arima`; R `fit_arima()` com
`@export`/NAMESPACE/Rd) — o substituto do `forecast::auto.arima`, reusável (ex.: harbinger).
Gatilho de auto-fit **aditivo**: `TsArima(0,0,0)`/`ts_arima(0,0,0)` dispara auto, junto com
`None`/`NULL` (default); só o (0,0,0) cheio é sentinela ((0,1,1) etc. seguem manuais; ARIMA(0,0,0)
puro fica inacessível, documentado). Nome `fit_arima` e não `fit.arima` (o `.` é inválido em
Python e colidiria com o método S3 `fit` da classe `arima` em R). pytspredit **0.11.0 publicado**;
tspredit segue em v2.0.737. ff-merjado nas duas mains.

### M3 — testes pareados R↔Python retroativos (2026-11-24) **[na main, dev-only]**
Backfill do ritual de paridade committada para as famílias **0.1→0.5**: cada uma = um gerador
`develop/parity/<fam>.R` (gera `<fam>_ref.json` do input congelado `tsd.csv`, + `logistic.csv`
congelado p/ o zoo) + um guard R-free `tests/test_quality_<fam>.py`. **6 passadas:**
(1) **normalização** — matriz transformada ≤1e-9 (8 configs, todos operadores do `an`);
(2) **lagmap** — conjunto de lags exato (12 estratégias; comparar LAGS, não posições — R é
1-based, Python 0-based); (3) **regressores** — vetor 5-step: knn/elm(purelin nhid==n_lags=OLS)
≤1e-9, svm 2.5e-4 / arima 5.98e-4 backend, rf/mlp estocásticos via **correlação-com-actual ≥0.8**
(sMAPE inútil — o seno cruza zero); (4) **model zoo** — periodic/persist + darima/warma ≤1e-9
(inclui o caso degenerado rank-3 no tsd); (5) **filtros** — 11 exatos ≤1e-9, ses ~8e-5,
qes/seas_adj/spline backend (tol por-filtro); (6) **multivariado** — var/lm_mv/regsw_mv ≤1e-6,
arimax backend 1.37e-1. (datasets/emd/wavelet já tinham guard desde 0.6–0.8.) Consolidados os 3
testes de paridade hard-coded do `test_multivariate.py` no guard committado. Suíte verde
(~261 testes), ruff limpo. `parity.md` §4/§6 atualizado (tabela + item fechado).
- **🐞 Bug REAL do R achado e corrigido** (objetivo do M3 — "corrigir bugs nos dois lados"):
  o `ts_arimax` estava **quebrado** no predict — `object 'xreg' not found`. O `stats::arima(xreg=)`
  guardava o *símbolo* `xreg` no `$call` e o `predict.Arima` o avaliava fora de escopo (regressão
  da remoção do `forecast` em 2.0.737; o `forecast::Arima` mascarava). Fix em `arima_fit`:
  `fit$call$xreg <- xreg` (embute o valor da matriz). **Python/statsmodels já estava correto** —
  paridade é concordância depois dos dois certos. tspredit **v2.0.737→2.0.747**, ff-merjado na main.
  **O alvo do CRAN passou a ser 2.0.747.**

### M4 — metadados + classificador Beta (2026-11-24) **[branch `milestone-m4-metadata`, dev-only]**
`pyproject.toml`: `maintainers`/`authors` preenchidos com os **contribuidores do port Python**
(papéis na convenção do R: cre=maintainer, aut, ths, ctb; cph=UFCIRJ) e **Development Status
`3 - Alpha` → `4 - Beta`**. **Não é espelho cego do `Authors@R` do R** — o Eduardo corrigiu: o
port Python tem um conjunto distinto e menor (Eduardo + Diego Carvalho, Eduardo Bezerra, Esther
Pacitti, Fabio Porto [ctb]; Fernando Alexandrino, Rebecca Salles [aut; email INRIA]; UFCIRJ
[cph]). Excluídos vs R: Arthur Garcia, Cristiane Gea, Diogo Santos, Luciano Mello, Vitória
Birindiba. **[PUBLICADO no PyPI como 0.11.1, 2026-11-24]** — release interino só de metadados
(a pedido do Eduardo, antecipando o classificador Beta + autores corrigidos ao PyPI; sem
mudança funcional desde 0.11.0). O beta `1.0.0b1` (FECHO) segue depois do M5+M6. Mesclado na
main; branch deletada.

### M5 — `parity.md`: estudos de caso + matriz de paridade completa (2026-11-24) **[branch `milestone-m5-parity-matrix`, dev-only no PyPI]**
Passada de documentação (sem mudança de código, sem release). Atualizado o `parity.md`:
- **§5 — Estudos de caso** (narrativa, espelhando o estilo do `parity.md` do pydaltoolbox):
  (5.1) bug do caminho-x do `ts_norm_none` no R — o "a referência não é a verdade", achado
  por bissecção (o gap `[0.87]`→`[0.41]` do darima era o alvo corrompido, não o `_RLinear`);
  (5.2) bug `object 'xreg' not found` do `ts_arimax` no R (regressão da remoção do `forecast`),
  achado **ao escrever a referência** do M3 — paridade é concordância depois dos dois certos;
  (5.3) ARIMA++ e o gate `++` — a lei reusável "a CV tem que casar o horizonte da previsão"
  (NN5 1-passo reprovou, multi-step passou ~14% melhor); (5.4) EMD no `tsd` degenerado —
  escolher o invariante (resultado do denoising, não correlação); (5.5) linhas read-only do
  numpy — o install em venv limpo é um gate de paridade.
- **§6 — Matriz de paridade completa R↔Py (autoritativa)**: uma linha por família/classe com
  invariante comparado · veredito · evidência numérica · **guard committado + gerador**. Toda
  linha é hoje um guard R-free committado (ritual M3), então caiu a ressalva "ad-hoc" pré-0.6.0.
  Legenda de vereditos (exact/near-exact/backend/stochastic/quality/value-wise/++/✨/🐞).
- **§7 — Itens abertos**: matriz ✓ e estudos de caso ✓ marcados feitos; resta só re-evidenciar
  sob seed os poucos vereditos "benignos" ainda ad-hoc (augmentation RNG, fold RNG do tuning),
  na passada de endurecimento da 1.0.0.
- `mapeamento.md`: nota apontando o `parity.md` §6 como a matriz de paridade autoritativa
  (o `mapeamento.md` fica com a **correspondência** de símbolos; o veredito/evidência vai pro
  `parity.md`).

### M6 — Auditoria de crédito / documentação justa, Python + R (2026-11-24) **[branches `milestone-m6-credit-audit` (pytspredit) + `m6-credit-audit` (tspredit), dev-only]**
Espelha a passada 0.24.0 do pydaltoolbox. Varredura de TODAS as docstrings (Python) + roxygen
(R), aplicando a convenção: Teoria + `References:` (paper original) + `Porting:`; **a remoção de
dependência vai na mensagem de commit, NÃO na doc**.
- **Frases proibidas = ZERO.** Removidas "native implementation"/"dependency-free"/"drops
  hht/forecast/wavelets"/"no dependency" do Python (arima, deterministic, emd, wavelet,
  filters ×3, regressors, multivariate) e do R (ts_arima ×2, ts_fil_emd, ts_fil_remd,
  ts_fil_wavelet, tslagutils). Reescritas para: teoria do método + atribuição canônica +
  o ++ **com evidência** (não o ângulo de dep).
- **`Theory:` adicionado** nas classes de algoritmo-chave (EMD, MODWT/wavelet, ARIMA/ARIMA++,
  ELM, deterministic); as demais classes de algoritmo já tinham `References:`+`Porting:` (da
  varredura do 0.5.0). Classes identidade/framework/privadas (TsNormNone, TsAugNone, TsFilNone,
  `_RLinear`, `_Filter`, TsRegSW, bases MV) legitimamente sem paper; `TsPredBench` = interface
  nova (`Porting: n/a`).
- **Atribuição canônica das back-impls/++** (Python é a referência; R backporta) com evidência:
  EMD (reconstrução exata 4e-16; ~1800× mais rápido que o `hht`), MODWT/wavelet (valor-a-valor
  ~5e-6), ARIMA++ (~14% melhor no NN5, aponta parity.md §5.3), `_RLinear` (=`lm` do R por
  descarte de colunas), ELM (pseudo-inversa de Moore-Penrose), `TsVar` (OLS+AICc).
- **Refs `Mirrors X.R` inexistentes corrigidas:** `ts_periodic.R`/`ts_persist.R` (não existem;
  são funções dentro de `ts_deterministic.R`) → corrigido; `grf_ts_pred.R` confirmado como
  arquivo do **daltoolbox** (ref cross-package legítima). Varridos todos os 59 refs de arquivo R.
- **Validação.** Python: ruff limpo, **261 testes verdes**, import OK (0.11.1). R: `roxygenise()`
  8.1.1 regenerou 6 `man/*.Rd` (NAMESPACE inalterado), **`R CMD INSTALL` limpo**, versão mantida
  em **2.0.747** (polimento de doc da release ainda não submetida ao CRAN — não mexi no alvo do
  CRAN; decisão de bump fica com o Eduardo). Branch R `m6-credit-audit` pushada, aguardando
  revisão/merge/CRAN do Eduardo.

### Mudança do fecho — o beta será `0.x.0`, não `1.0.0b1` (Eduardo, 2026-11-24)
Vamos **batizar de beta a versão subsequente à última de qualidade**, e ela **continua na linha
`0.x.0`** (ex.: `0.12.0`) — não salta para `1.0.0b1`. As passadas de maturidade (M1–M6) + **uma
tarefa extra que o Eduardo vai passar antes do beta** são "de qualidade"; a próxima `0.x.0`
depois delas é o beta (roda ~1 semana → promove a `1.0.0` estável). Ver `planejamento.md`
§5.4/Fechamento.

### Responsabilidade dos plots de TS + exemplos (2026-11-24) **[tarefa extra pré-beta do Eduardo]**
Decisão (Eduardo): os plots de **série temporal** são responsabilidade do pacote de TS
(`tspredit`/`pytspredit`), não do toolbox geral (`daltoolbox`/`pydaltoolbox`). Mover de fato
(quebra), todos os temporais (`plot_ts`/`plot_ts_pred`/`plot_ts_pred_mv`/`plot_series`), R+Python
juntos, **só o núcleo** (daltoolboxdp/reproduce ficam p/ depois). Plano em `develop/plano-plots.md`.
- **Fase 1 (aditiva):** `pytspredit.plot` ganhou `plot_ts`+`plot_series` (+ os já existentes
  `plot_ts_pred`/`plot_ts_pred_mv`); `tspredit` ganhou `grf_ts`/`grf_ts_pred`/`grf_series`
  (+ggplot2/reshape). Mesclado nas mains; paridade de geometria OK.
- **Fases 2–3 (remoção dos toolboxes) — SELADAS + RELEASED:** `pydaltoolbox 0.25.0` **no PyPI**
  (removidos os 3 plots de `viz`; exemplos TS 30/31/32 removidos, export 40/41 → `plot_scatter`;
  232 testes). `daltoolbox 1.4.717` na main (removidos grf_ts/grf_ts_pred/grf_series + NAMESPACE
  + Rd; 40/41 → plot_scatter; `R CMD INSTALL` limpo; **CRAN = passo manual do Eduardo**). Todas
  as 4 branches `plot-ownership` mescladas e deletadas.
- **Fase 4 (exemplos Python) — FEITA (branch `plot-examples`, aguardando revisão/merge):**
  **70/104 notebooks com plot** (era 6; o R plota ~70%). filter 16, prediction 9 (01-08+10),
  normalization 9, augment 8, lagmapping 13, tsdata 3, multivariate 4 (TsLmMv/TsArimax/TsVar/
  TsRegswMv), datasets 1 (tsd), custom 1 (filter), tutorial 6 (arima 01-03 + mlp 04/06/08).
  `plot_ts` (série crua), `plot_ts_pred` (forecast/filtro), `plot_ts_pred_mv` (MV). Os 34 sem
  plot espelham o R (datasets accessors, tuning, custom extensions, MV build/split, prediction
  concepts 00/09). Todos verdes pelo conversor (plots viram imagens). **MESCLADA na main.**
- **RELEASES (Eduardo "pode mesclar e colocar em produção", 2026-11-25):**
  **pytspredit 0.12.0 PUBLICADO no PyPI** (https://pypi.org/project/pytspredit/0.12.0/) --
  pytspredit vira o dono do plotting de TS (`plot_ts`+`plot_series` novos) + exemplos
  enriquecidos; aditivo, sem remoção de API. **pydaltoolbox 0.25.0** já estava no PyPI.
  **tspredit bumpado p/ 2.0.757** (Boeing) na main + README sincronizado, `R CMD INSTALL`
  limpo -- **preparado p/ o teste de submissão ao CRAN do Eduardo** (ele publica os R).
  daltoolbox 1.4.717 na main (CRAN = Eduardo).
- **Teste dos exemplos R pós-migração (2026-11-25):** rodado o `conversor.R` dos notebooks do
  tspredit contra a **2.0.757 instalada localmente**. Corrigido na migração um bug que teria
  quebrado o `R CMD check`: `R/ts_plot_mv.R` chamava `daltoolbox::plot_ts_pred()` (não mais
  exportado de lá) → passou a chamar o próprio `plot_ts_pred()` do pacote; `@example` do
  `plot_ts_pred_mv` acelerado (8.8s→0.4s) p/ limpar a NOTE de exemplo lento. `R CMD check
  --as-cran` da 2.0.757 = **0 ERROR / 0 WARNING / 1 NOTE benigno** (CRAN-ready). Restam só os
  exemplos torch com erro (daltoolboxdp/torch indisponíveis — fora de escopo, pré-existente).

### Auditoria de paridade dos exemplos + 0.12.1 (2026-11-25) **[na main; 0.12.1 no PyPI]**
Eduardo revisou os exemplos renderizados e apontou que os plots **não estavam fiéis ao R**
("onde clico vejo bug"). Auditoria geral família a família (commit `4861f21`):
- **filter** — os exemplos usavam `tsd` cru (seno puro), fazendo gabor/EMD parecerem
  quebrados. **Não era bug de código:** EMD em seno puro é **degenerado** (IMF1 = o sinal) e o
  gabor no sinal do R tem corr 0.996 (bate ~5e-9). Corrigido trocando a **entrada** para
  ruidosa (como o R: `tsd`+ruído+spikes; fft/gabor com seus sinais/params).
- **normalization** — faltava o gráfico da série normalizada → adicionado o compare do `t0`
  original vs normalizado.
- **augment** — faltava a comparação visual das janelas (original×aumentada); exigiu **expor o
  `idx`** na lib: `augment.py` passou a anexar `df.attrs["idx"]` (mapa 0-based da janela de
  origem, espelhando `attr(xa,"idx")` do R) e os exemplos desenham o facet a partir dele.
- **multivariate** — não plotavam no `.md` por causa de `matplotlib.use("Agg")` → removido.
- **prediction/tutorial** — passaram a plotar o ajuste in-sample (fit no treino) + as saídas
  das janelas, como o R.
- **custom-filter** — injetados spikes para o filtro de clip ter efeito visível.
- Verificação: varredura de `examples/**/*.md` **sem erros**; **70/104** notebooks plotam;
  261 testes + ruff verdes. **pytspredit 0.12.1 PUBLICADO no PyPI**
  (https://pypi.org/project/pytspredit/0.12.1/) — leva o `idx` do augment, de que os exemplos
  de augment dependem (não estava na 0.12.0). `parity.md` ganhou a **§7 Release status**.

### M6 mesclado + numeração do tspredit (2026-11-25)
- **M6 na main** nos dois repos (commit `4cf48a3` no pytspredit; `m6-credit-audit` no tspredit).
- **tspredit bumpado p/ 2.0.757** (Boeing) na main, CRAN-ready — este passou a ser o **alvo da
  submissão ao CRAN do Eduardo** (o alvo anterior era 2.0.747).

### 0.13.0 — RELEASE BETA (2026-11-25) **[PUBLICADO no PyPI]**
Eduardo confirmou: a **0.13.0 é o beta** (classificador `Development Status :: 4 - Beta`,
já posto no M4). Fecha a passada de maturidade (M1–M6) + a tarefa extra pré-beta (migração
dos plots de TS + auditoria de paridade dos exemplos). **Roda ~1 mês em beta** (cadência do
pydaltoolbox) coletando feedback, depois promove a **1.0.0** estável (a partir da qual o
pytspredit também adota numeração Boeing). Confirmado antes de publicar: sem pendência
bloqueante; `examples/**` sem erro (fora torch), 70/104 notebooks plotam; EMD/gabor **não
tinham bug de código** (o problema era a entrada seno-puro dos exemplos → trocada por ruidosa
como no R; gabor corr 0.996, EMD reconstrói a 4e-16).

---

## Estado atual (o resto está em `planejamento.md`)
- Últimas releases: **pytspredit 0.13.0 (BETA)** (PyPI) · **pydaltoolbox 0.25.0** (PyPI, sem plots de
  TS) · **tspredit 2.0.757** e **daltoolbox 1.4.717** nas mains R (CRAN = Eduardo).
- **Ciclo 1 + Ciclo 2 completos** (todo o `tspredit` portado, **sem nenhuma dep nova** — extras
  `[emd]`/`[wavelet]`/`[bench]` eliminados por back-implementation nativa). Deps de núcleo:
  `numpy`/`pandas`/`scikit-learn`/`statsmodels`/`scipy`/`matplotlib` + `pydaltoolbox`.
- **Maturidade M1–M6 ✓** (todas na main) + **tarefa extra pré-beta (migração dos plots de TS +
  exemplos) ✓**. `main` é a única branch de código nos dois repos.
- **Próximo:** rodar a **0.13.0 em beta ~1 mês** → **1.0.0** estável. Detalhes e pendências em
  `planejamento.md`.


## Governança unificada de documentação/paridade e alinhamento Boeing — 2.0.777 (2026-12-06)

- Adotada a autoridade única `develop/documentation_authority.md` e consolidada a paridade em duas camadas (Design/API + Behavioral) no único `develop/parity.md` (removido `mapeamento.md`).
- Padronizados logo, badges dinâmicos (incluindo `img.shields.io/pypi/dm/pytspredit`) e `[project.urls]` (`Examples`) sem versões fixas no `README.md`.
- Formalizada a política de versionamento Boeing conduzida pelo Python e alinhada a versão para **2.0.777** (+1 sequência Boeing sobre o R 2.0.767).


## Métrica MASE na seleção ARIMA++ (auto="cv") — 2.0.797 (2026-12-25)

- Portada a mudança do R `tspredit 2.0.789` (branch `feat-arima-cv-metric`): `TsArima(auto="cv")`
  ganhou o argumento `metric` (`"smape"` default, compatível; ou `"mase"`), threaded
  `TsArima → fit_arima → _auto_order_cv → _cv_error`, com o helper `_mase(a, p, train)`
  (MAE da previsão ÷ MAE naive de um passo in-sample; `nan` em prefixo constante → fold pulado).
  É a mudança que selecionou os resultados do artigo `warma-jidm` (seleção interna por MASE).
- **Smoke test R↔Python** (`develop/parity` + `Rscript` no `tspredit` branch): arithmetic do
  helper **exata** (`_mase` 0.0, `_smape` 6e-16); caminho `smape` default inalterado e idêntico
  ao R na ordem selecionada; ordem sob `mase` fica **backend** (statsmodels vs `stats::arima`
  desempatam near-ties diferente — esperado para o seletor `++`).
- Guard R-free: `tests/test_quality_arima_metric.py`. `ruff` limpo; `tests/test_arima.py` 10/10.
- Versão Boeing alinhada para **2.0.797** (próximo número Boeing ≥ R 2.0.789). Publicada no
  PyPI (2.0.797) e confirmada ao vivo. No R: branch mergeado na main, versão subida para
  igualar o Python (2.0.797), `R CMD check --as-cran` OK (0/0/0), branch apagado — submissão
  ao CRAN pendente do OK do Eduardo.


## Default cv_folds=3 e virada de série 2.1.0 (2026-12-25)

- `TsArima(auto="cv")`: default de origens de validação **`cv_folds` 2 → 3** (em `TsArima`,
  `fit_arima`, `_auto_order_cv`), alinhando o default da biblioteca ao protocolo usado no
  estudo WARMA++ (e ao R `tspredit 2.0.797`, que adotou o mesmo default). Paridade de defaults
  restaurada entre R e Python.
- **Fim da sequência Boeing:** 797 é o último modelo 7x7, então a próxima versão do Python
  não cabia na numeração Boeing. Eduardo decidiu virar para **série 2.1.x**; esta release é a
  **2.1.0**. (O R segue em 2.0.797 até o próximo avanço.)

## AN com referência de último valor e envelope causal — 2.1.707 (2026-12-27)

- Integrada a variante `TsNormAn(average="last", scale="diff_mad")`, usada no estudo de AN.
  O fallback da escala de diferenças evita o aviso em janelas de uma observação.
- Adicionado `TsAnEnvelope`: estima, no histórico disponível, os extremos de mudanças
  observadas em `h` passos e projeta previsões na escala original. É uma faixa empírica,
  sem alegação de cobertura nominal. As 1.045 faixas do estudo IJCNN foram reproduzidas
  exatamente pelo componente público.
- Eduardo restabeleceu a convenção de publicar apenas versões Boeing. A série `2.1.x`
  segue com o primeiro sufixo Boeing, `2.1.707`.

## AN-shift (gearbox `TsAn`), operador `stab` e detecção de lag — 2.1.717 (2026-12-27)

- **`asinh` clássico removido, `stab` no lugar.** O operador `asinh` (poucos dias de vida,
  nunca usado) saiu; `operation="stab"` é o asinh estabilizador de variância com joelho
  preso ao nível `a = max(R0^(1-π)·|c|^π, κ·S_floor)`: linear perto do nível (limite
  subtract, π→0) e logarítmico nos grandes movimentos (limite divide, π→1), sem
  singularidade perto de zero; π estimado causalmente das janelas. **Paridade R↔Python
  exata** (`ts_norm_an.R` + `tsanutils.R`, verificada valor-a-valor tol 1e-9); galeria de
  exemplos do R renomeada de asinh para stab e re-renderizada.
- **`TsAn` é a AN** — o gearbox AN-shift causal, ciente do horizonte, é o ponto de entrada
  da normalização adaptativa. Escolhe uma marcha por horizonte — S (subtract), L (lastvalue),
  D (divide saturado = `stab` com π=1) — a partir do horizonte, da admissibilidade da série
  e da confiança do expoente de variância; calibra com min-max de sucessores
  (`TsNormAnMargin`) e projeta a previsão invertida no envelope causal de horizonte. O
  operador `divide` ficou intocado (preserva a paridade R); o divide saturado mora na marcha D.
- **`TsAbstractAn`**: base abstrata da família AN; `TsNormAn` continua como container de
  operador de baixo nível, não mais em primeiro plano.
- **Detecção automática de lag** em `TsAn` (`automatic_lag_detection=True` por default):
  com a série, detecta os lags PACF significativos (`detect_lags`, Yule-Walker, limiar
  1.96/√n) até o teto da janela `m` (não um número fixo) e os guarda em `.lags`, como nos
  experimentos IJCNN.
- `TsAnEnvelope` virou as funções `an_envelope_bounds`/`apply_an_envelope` (faixa causal
  stateless). Suíte verde (305 testes), `ruff` limpo. Versão Boeing **2.1.717**.


## Aderência às Linhas de Experimentos + Paridade R↔Python da família AN (2026-12-28)

- **Refatoração para aderência 100% à Linha de Experimentos:**
  - `TsAbstractAn` (ancestral da família AN) centralizou atributos por janela em `df.attrs`
    (`an_center`, `an_scale`, `an_origin`, espelhando `attr(data, ...)` do R), calibração de
    margem com sucessores causais de 1 passo extraídos internamente de `data` (`margin=0.1`
    default) e envelope causal anti-explosão de 1 passo aplicado automaticamente no
    `inverse_transform` (`envelope=True` default).
  - `TsNormAnMargin` eliminado (substituído por `margin` em `TsAbstractAn`/`TsNormAn`).
  - `TsAn.__init__` recebe apenas hiperparâmetros (`TsAn()` sem argumentos obrigatórios);
    toda estimação causal ocorre em `fit(data)`, plugável em `TsRegSW` e `TsIntegtune`.
  - `detect_lags` movido para `lagmap.py` e integrado como `TsLagmap(method="pacf_sig")`
    (com resolução automática de `input_size` em `TsRegSW.fit`).
- **Paridade completa R ↔ Python (`tspredit` ↔ `pytspredit`):**
  - Portados para o R: `margin=0.1` e `envelope=TRUE` em `ts_norm_an.R`, `ts_an.R`
    (`ts_an`, `an_admissible`, `choose_gear`, `variance_exponent`), `ts_an_envelope.R`
    (`an_envelope_bounds`, `apply_an_envelope`), `detect_lags` e `pacf_sig` em
    `ts_lagmap.R` + `tslagutils.R` + `ts_regsw.R`.
  - Guards committados: `develop/parity/normalization.R` (10 configs) e `develop/parity/an.R`
    → `tests/test_quality_an.py` (≤1e-9 nos determinísticos; regime concordante no bootstrap).
- **Documentação e exemplos 1:1:** corrigidos `08-adaptive-stab-normalization.md` (ex-`asinh`)
  e `09-adaptive-normalization-comparison.md`, adicionado `10-adaptive-shift-normalization`
  em Python e R, e estendido `tests/test_quality_contract.py` para auditar funções públicas.

## Endurecimento de paridade, plots nos tutoriais e bump Boeing — 2.1.727 (2026-12-28)

- **Endurecimento de paridade concluído (`parity_result.md` §8):** adicionados
  `develop/parity/augment.R` → `tests/test_quality_augment.py` (5 determinísticos ≤1e-9 +
  3 estocásticos evidenciados por shape, `sd` exato e preservação do alvo) e
  `develop/parity/tuning.R` → `tests/test_quality_tuning.py` (`TsTune` e `TsIntegtune` sob
  regime concordante). Toda a matriz de paridade agora possui gerador R + guard R-free.
- **Plots adicionados nos tutoriais `05/07/09/10`** (`05-mlp-normalization-comparison`,
  `07-mlp-with-augmentation`, `09-model-comparison`, `10-integrated-tuning`) e índice
  `notebooks/normalization/README.Rmd` do R atualizado com `10-adaptive-shift-normalization`.
- **Versão Boeing alinhada nos dois pacotes para `2.1.727`** (`pytspredit` e `tspredit`).
- **Migrações downstream concluídas:** `daltoolboxdp` (7 notebooks `.Rmd` atualizados com
  `library(tspredit)`; `pydaltoolboxdp` e `reproduce` já conformes) e `msc-aline/tspredit-an`
  (`ijcnn_probe_next_target_margin.py`, `ijcnn_multimodel_an.py`, `ijcnn_anstab_gate_pilot.py`
  migrados para `TsNormAn(margin=0.1)`, `TsAn()` e `detect_lags`, validados por smoke test).

## Curadoria de datasets `(py)tspredit` + `tspredbench` — Etapas 1, 2 e 3 (2026-12-28)

- **Etapa 1 (Limpeza & unificação):** removidos `SantaFe.A` e `SantaFe.D`; unificados
  `EUNITE.Loads`, `EUNITE.Reg` e `EUNITE.Temp` em um único dataset diário multivariado
  **`EUNITE`** (`761 × 6`: `load_max`, `load_mean`, `temperature`, `weekday`, `holiday`,
  `split`) via `tspredbench/etl/eunite/01-extract_load-eunite.R`.
- **Etapa 2 (Novos benchmarks mundiais):** incluídos no `tspredbench`, `tspredit` e
  `pytspredit` com ETLs reprodutíveis: **`ETTh1`** (`17.420 × 8`, Informer/AAAI 2021),
  **`Exchange`** (`7.588 × 8`, LSTNet/SIGIR 2018) e **`Tourism`** (30 mensais + 30
  trimestrais + 30 anuais = 90 séries, Monash Archive).
- **Etapa 3 (Suíte sintética canônica `examples_tsd`):** criada em
  `tspredbench/etl/synthetic/01-extract_load-synthetic.R` (`120 × 6`: `x`, `sine`,
  `noisy_spikes`, `trend_seasonal`, `multiplicative`, `regime_drift`), sincronizada R↔Python
  e aplicada ao exemplo `10-adaptive-shift-normalization` (marcha `"D"` no regime
  multiplicativo). Paridade de todos os 20 datasets travada em `datasets_ref.json` (≤1e-9).
