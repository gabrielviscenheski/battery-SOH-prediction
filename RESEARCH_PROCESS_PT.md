# Artigo 2 — Processo de pesquisa

## 1. Objetivo
Estimar SOH relativo a partir da descarga inicial, sem usar capacidade como entrada. Comparar LR, RF e MLP em baterias não vistas.

## 2. Revisão bibliográfica
Organizar por degradação, modelos físicos, ML, PINNs, descarga parcial e generalização. Usar `references.bib` e conferir os trabalhos recentes integralmente antes de submissão.

## 3. Dados e extração
NASA B0005, B0006, B0007 e B0018: 636 descargas, 185.721 amostras e 887 registros de impedância conforme extração histórica. Inspecionar estruturas MATLAB, unidades, ciclos, corrente positiva de descarga e capacidade válida. Separar EIS.

## 4. SOH

$$
\mathrm{SOH}_{b,k}=100\frac{C_{b,k}}{C_{b,\mathrm{ref}}}
$$

![SOH](results/v1/figures/soh_degradation.png)

Referência: primeira capacidade válida incluída. Fixar referência e população comum para comparar janelas na V2.

## 5. Atributos
Primeiras 30 amostras: média, desvio padrão e mínimo de tensão; média e desvio padrão de corrente e temperatura; duração. Não usar identificador, ciclo ou capacidade como entrada.

## 6. Treinamento
LOBO externo: três baterias para treino, uma para teste. LOBO interno para ajuste de hiperparâmetros. Ajustar imputação e escala somente no treino. LR como referência, RF com árvores e MLP com ReLU/Adam.

## 7. Metrics / Métricas

$$
\mathrm{MAE}=\frac1n\sum_i|y_i-\hat y_i|
$$

$$
\mathrm{RMSE}=\sqrt{\frac1n\sum_i(y_i-\hat y_i)^2}
$$

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
$$

| Model | MAE (pp) | RMSE (pp) | R² |
|---|---:|---:|---:|
| RF | 4.020 | 4.788 | 0.745 |
| LR | 6.505 | 7.311 | 0.167 |
| MLP | 105.488 | 108.762 | -466.560 |

![Predictions](results/v1/figures/actual_vs_predicted_soh.png)

![Comparison](results/v1/figures/model_comparison.png)

Resultados históricos V1, média não ponderada por bateria. MLP falhou; não atribuir causa sem diagnóstico.

## 8. Execução e V2
```bash
python -m pip install -r requirements.txt
python run_v1.py
python run_v2.py --experiment nested --quick --seeds 42
python run_v2.py --experiment all --seeds 42,123,2026
```

O lançador V2 deve chamar `src/experiments_v2.py`, não V1. Resultados separados em `results/v1` e `results/v2`.

## 9. Próximas etapas
- [ ] Validar execução integral V2.
- [ ] Comparar janelas 10–100 amostras e duração fixa.
- [ ] Ablação e perturbações de tensão: ruído, ganho, offset e quantização.
- [ ] Diagnosticar MLP com sementes e convergência.
- [ ] Validar em células externas.

Não há resultados V2 completos disponíveis nesta revisão.
