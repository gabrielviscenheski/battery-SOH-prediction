# Battery State-of-Health Estimation

Reproducible research using early-discharge features from NASA lithium-ion battery aging data (B0005, B0006, B0007, B0018). V1 preserves the original baseline; V2 adds nested leave-one-battery-out evaluation, feature ablation, sample-window analysis and synthetic voltage perturbations.

## Setup
Use Python 3.11 or 3.12 and install the dependencies with `python -m pip install -r requirements.txt`. See [data instructions](data/README.md).

## Run
```bash
python run_v1.py
python run_v2.py --experiment nested --quick --seeds 42 --out results/v2/quick
python run_v2.py --experiment all --seeds 42,123,2026
```
V1 writes to `results/v1/`; V2 writes to `results/v2/` by default. V2 prepares discharge data if missing. Full runs may be lengthy.

## Historical V1 results
| Model | MAE (pp) | RMSE (pp) | Mean R² |
|---|---:|---:|---:|
| Linear Regression | 6.505 | 7.311 | 0.167 |
| Random Forest | 4.020 | 4.788 | 0.745 |
| MLP | 105.488 | 108.762 | -466.560 |

These are historical preliminary results, not new V2 results. The MLP shows severe generalization failure. Full V2 results are not included.

## Repository
Commit source, launchers, requirements, documentation, notebooks and verified result tables/figures. Do not commit raw or processed datasets, virtual environments or serialized models. No license is assigned here; choose one with the research team before public release.
