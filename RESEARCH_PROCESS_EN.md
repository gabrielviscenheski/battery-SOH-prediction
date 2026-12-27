# Article 2 — Research process

## 1. Objective
Estimate relative SOH from early discharge without using capacity as input. Compare LR, RF and MLP on unseen batteries.

## 2. Literature review
Organize degradation, physical models, ML, PINNs, partial discharge and generalization. Use `references.bib` and read priority papers in full before submission.

## 3. Data extraction
NASA B0005, B0006, B0007 and B0018: 636 discharges, 185,721 samples and 887 impedance records in the archived extraction. Inspect MATLAB structures, units, cycles, positive discharge-current convention and valid capacity. Keep EIS separate.

## 4. SOH

$$
\mathrm{SOH}_{b,k}=100\frac{C_{b,k}}{C_{b,\mathrm{ref}}}
$$

![SOH](results/v1/figures/soh_degradation.png)

Reference: first valid included capacity. Fix reference and common cycle population when comparing V2 windows.

## 5. Features
First 30 samples: voltage mean, standard deviation and minimum; current and temperature means and standard deviations; elapsed duration. Exclude battery ID, cycle and capacity from predictors.

## 6. Training
Outer LOBO: three training batteries and one test battery. Inner LOBO for hyperparameter selection. Fit imputation and scaling on training data only. LR baseline, RF trees and ReLU/Adam MLP.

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

Archived V1 results, unweighted mean across batteries. MLP failed; do not infer a cause without diagnostics.

## 8. Execution and V2
```bash
python -m pip install -r requirements.txt
python run_v1.py
python run_v2.py --experiment nested --quick --seeds 42
python run_v2.py --experiment all --seeds 42,123,2026
```

The V2 launcher must invoke `src/experiments_v2.py`, not V1. Keep outputs in `results/v1` and `results/v2`.

## 9. Next steps
- [ ] Validate complete V2 execution.
- [ ] Compare 10–100 sample and fixed-duration windows.
- [ ] Ablation and voltage noise, gain, offset and quantization.
- [ ] Diagnose MLP across seeds and convergence.
- [ ] Validate on external cells.

Complete V2 results are unavailable in this revision.
