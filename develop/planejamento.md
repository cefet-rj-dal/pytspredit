# Planejamento — o que falta no pytspredit

> Documento vivo. **Contém só o que resta fazer.** A história do que já foi concluído está
> em `historico.md`; a correspondência de classes R↔Python em `parity.md`; a metodologia
> e a matriz de paridade em `parity.md` (derivando de `../../pydaltoolbox/develop/parity.md`);
> e a autoridade de documentação/auditoria em `parity.md` (§4).

Última atualização: 2026-12-05

---

## Onde estamos (resumo de 1 linha)

Todo o `tspredit` portado; beta `0.13.0` concluído e **1.0.0 alcançado** — hoje em
**pytspredit 2.1.707** (Production/Stable, numeração Boeing), com atualização institucional
`CEFET/RJ → UFCIRJ` aplicada. Detalhe do caminho até aqui: `historico.md`.

---

## O que falta

### 1. ⬜ Endurecimento de paridade (`parity.md` §8)
Re-evidenciar sob **seed/regime-concordante** os dois vereditos ainda *asseridos* e não
*re-rodados*: **RNG do augmentation** (jitter/awareness/awaresmooth) e **RNG das folds do
tuning** (`TsTune`/`TsIntegtune`). As linhas estocásticas dos regressores já citam seed/regime;
é fechar essas duas.

---

## Pendências externas (Eduardo faz)
- **Submissão ao CRAN** dos pacotes R prontos: `tspredit 2.0.767` e `daltoolbox 1.4.727`
  (0E/0W, NOTEs benignos). Os pacotes R o Eduardo publica.

## Diferido (combinado: depois do núcleo)
- **Migrar `daltoolboxdp` e `reproduce`** para os plots de TS realocados (hoje donos em
  `(py)tspredit`). A migração de responsabilidade foi feita **só no núcleo**
  (daltoolbox/pydaltoolbox/tspredit/pytspredit); esses dois downstream ficaram para depois.

## Em aberto (decidir com o Eduardo)
- **Plots dos tutoriais 05/07/09/10** (notebooks de comparação/tuning) — hoje sem plot; os
  equivalentes do R podem plotar. Adicionar se o Eduardo quiser paridade também aí.

---

## Princípios ainda em vigor (guiam o que falta)

Estes continuam valendo para qualquer trabalho novo (o detalhe e o histórico de cada decisão
estão em `historico.md`):

- **Convenção de docstring:** toda classe de algoritmo traz **Teoria + `References:`
  (paper original) + `Porting:`** (`Mirrors <arquivo_r>.R`; fidelidade exact/approximate/
  adapted). Sem frases proibidas ("native implementation"/"no dependency"/alfinetadas) —
  redução de dep vai na **mensagem de commit**, não na doc.
- **Back-implementation (Python = releitura canônica, R = backport):** trocar dep de terceiros
  por implementação nativa **só** em casos atípicos/nicho (lib falta/não mantida/atrito de
  build/impede paridade). Libs canônicas (`sklearn`/`scipy`/`numpy`/`pandas`/`statsmodels`)
  **seguem embrulhadas**. **Gate ++:** toda back-impl ou melhoria algorítmica tem de **medir o
  gap vs. a referência** e, se for "++", **bater a baseline** com evidência. Decidido **caso a
  caso** com o Eduardo, nunca por automação.
- **Paridade a cada passo:** rodar R e Python sobre o mesmo input congelado, comparar o
  **invariante da família** (não a representação), e **travar em `tests/test_quality_*.py` +
  `develop/parity/<fam>.R`**. **Bug em qualquer lado corrige-se nos dois repos.** Reference
  não é verdade: paridade é concordância **depois dos dois certos**.
- **Autoridade de documentação:** seguir `parity.md` (§4) (docstrings, frases
  proibidas, exemplos, badges dinâmicos sem versão fixa nos READMEs).
- **Versionamento conduzido pelo Python (Boeing):** `pytspredit` lidera a sequência Boeing.
  Após `2.0.797`, a série `2.1.x` foi aberta; por decisão atual do Eduardo, somente
  sufixos Boeing são publicados, começando por `2.1.707`. A cada atualização do R no CRAN,
  o R sobe para igualar a versão Python vigente; o próximo avanço volta a iniciar no Python.
- **Como trabalhamos:** incremental, verde sempre (`ruff` + `pytest` + build dos exemplos);
  **branch por milestone** → push → Eduardo revisa no GitHub → ff-merge (sem `gh` aqui); nada
  na `main` sem o Eduardo pedir; cada upload ao PyPI exige o **"pode fazer"** dele.
