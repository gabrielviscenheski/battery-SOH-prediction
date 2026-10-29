# Battery SOH Prediction — NASA Dataset (Linear Regression, Random Forest & MLP)

Research code for predicting **relative State of Health (SOH)** of lithium-ion cells from the **early portion of a discharge cycle**. The repository reproduces the existing NASA Battery Aging Dataset baseline and includes scripts for exploratory analysis, leave-one-battery-out evaluation, and feature-ablation experiments.

> **Research status:** Baseline executed on four cells. Random Forest performs best among the three evaluated baselines. The MLP has severe out-of-battery generalization failure; this is a documented finding, **not** a successful MLP result. Feature-window standardization, measurement-noise robustness, and improved MLP training remain research work.

## 1. Research objective and scope

- **Task:** Supervised regression of battery SOH (%), using voltage, current, temperature and elapsed-time statistics from the beginning of each discharge.
- **Dataset:** NASA Battery Aging Dataset, cells `B0005`, `B0006`, `B0007`, and `B0018`.
- **Models:** Linear Regression, Random Forest Regressor, and multilayer perceptron (`sklearn.neural_network.MLPRegressor`).
- **Evaluation:** Leave-One-Battery-Out (LOBO): one entire cell is excluded from training and used only for testing.
- **Metrics:** MAE and RMSE in **SOH percentage points**; coefficient of determination R².
- **Relation to Article 1:** This is the lithium-ion SOH/ML study, **not** experimental validation of the lead-acid Zener conditioning circuit or least-squares resistance method.

## 2. Repository structure

```text
SOH-MLP_GitHub_Ready/
├── README.md                         # This guide
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Excludes raw NASA files, intermediate data, trained models
├── data/
│   ├── raw/.gitkeep                 # Put B0005.mat, B0006.mat, B0007.mat, B0018.mat here - locatted in 1. BatteryAgingARC-FY08Q4
│   └── processed/.gitkeep           # Generated CSVs (not tracked)
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # MATLAB parsing; discharge and impedance extraction
│   ├── inspect_data.py              # Inspect raw files and export extracted measurements
│   ├── build_soh_dataset.py         # Convert discharge measurements to cycle-level features
│   ├── soh_features.py              # SOH label and feature definitions
│   ├── eda.py                       # Exploratory charts and statistics
│   ├── train_models.py              # Nested battery-wise selection and LOBO evaluation
│   ├── report_results.py            # Model comparison table and figure
│   ├── experiments_ablation.py      # Feature-ablation experiment
│   ├── resistance_analysis.py       # Optional resistance-related exploratory utilities
│   └── run_all.py                   # Baseline pipeline entry point
├── notebooks/
│   └── 02_nasa_dataset_eda.ipynb    # Exploratory notebook
├── results/
│   ├── tables/                      # Tracked baseline result CSVs
│   └── figures/                     # Tracked baseline PNG plots
└── models/.gitkeep                  # Serialized estimators generated locally (not tracked)
```

### What should be committed?

**Commit:** `README.md`, `requirements.txt`, `.gitignore`, all reviewed `src/*.py` files, the notebook, `results/tables/*.csv`, `results/figures/*.png`, and the `.gitkeep` placeholders.

**Do not commit:** NASA `.mat` files, intermediate `data/processed/*.csv` files, `.venv/`, `__pycache__/`, or trained `.joblib` models. These are generated artifacts or externally distributed data. If model artifacts must be released later, publish a versioned release or artifact with provenance and hashes.

The `results/` snapshots are deliberately **tracked** to make reported baseline findings inspectable without rerunning the experiment. They are not guaranteed to reproduce byte-for-byte under every future dependency version.

## 3. Data acquisition

Download the NASA Battery Aging Dataset from the [NASA Prognostics Center of Excellence dataset archive](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) or the [NASA battery dataset ZIP](https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip). The four `.mat` files are in `1. BatteryAgingARC-FY08Q4P` folder and place them in:

```text
data/raw/B0005.mat
data/raw/B0006.mat
data/raw/B0007.mat
data/raw/B0018.mat
```

No NASA dataset files are bundled in this repository. Confirm that the downloaded files correspond to the intended cell IDs and document any alternative data version.

## 4. Installation

Recommended: Python 3.10–3.12 with a clean virtual environment. The dependencies specify version ranges, **not an exact lockfile**.

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run all commands below **from the repository root**. In a headless environment, set `MPLBACKEND=Agg` if needed.

## 5. Reproduce the baseline

```bash
# Step 1: Read the NASA .mat files and export extracted measurements
python src/inspect_data.py

# Step 2: Build cycle-level SOH labels and early-discharge features
python src/build_soh_dataset.py --samples 30

# Step 3: Exploratory figures
python src/eda.py

# Step 4: LOBO model training and evaluation
python src/train_models.py --seed 42

# Step 5: Aggregate the comparison and plot results
python src/report_results.py
```

Convenience baseline command:

```bash
python src/run_all.py
python src/report_results.py
```

`run_all.py` performs the first four steps with default settings; reporting is a separate command. The full training may take time because the MLP is repeatedly fitted in inner validation.

### Expected generated files

| Output | Meaning |
|---|---|
| `data/processed/nasa_discharge.csv` | Time-series discharge measurements extracted from MATLAB |
| `data/processed/nasa_impedance.csv` | Impedance records (not used as SOH predictors by default) |
| `data/processed/nasa_soh_features.csv` | One feature row per valid discharge cycle |
| `results/tables/model_metrics.csv` | MAE/RMSE/R² for each model and held-out battery |
| `results/tables/model_predictions.csv` | Per-cycle actual and predicted SOH |
| `results/tables/model_selection.csv` | Inner-validation choices and scores |
| `results/tables/model_summary.csv` | Mean metrics across four held-out battery folds |
| `results/figures/soh_degradation.png` | SOH trajectories |
| `results/figures/voltage_distribution.png` | Input voltage exploration |
| `results/figures/actual_vs_predicted_soh.png` | Actual vs predicted SOH |
| `results/figures/model_comparison.png` | Battery-wise MAE comparison |
| `models/*_test_*.joblib` | Trained fold-specific estimators, excluded from Git |

## 6. Label, features, and leakage controls

### Target definition

For battery $b$ and discharge cycle $k$:

$$
SOH_{b,k}(\%)=100\frac{C_{b,k}}{C_{b,\mathrm{ref}}},
$$

where $C_{b,k}$ is measured discharge capacity and $C_{b,\mathrm{ref}}$ is the **first valid discharge capacity for that battery**. This is **relative SOH** and is not necessarily SOH normalized by the manufacturer's rated capacity. In deployment, a valid reference capacity must be available from commissioning or a documented specification; deriving the reference from the future test sequence is not a deployable inference procedure.

### Input features

The default `--samples 30` extracts statistics from the **first 30 measurements of each discharge**, using `soh_features.py`. These include summary statistics of voltage, current, temperature and elapsed time. Consult the `FEATURES` list in the source for the authoritative exact column names. The target capacity is **not an input feature**.

**Critical limitation:** 30 samples do not necessarily correspond to the same elapsed duration across batteries or cycles. These windows may include transient/rest-to-load behavior; standardizing the window by time and operating conditions is a proposed improvement.

### Avoiding data leakage

- Split by **battery ID**, not by random cycle rows.
- Fit imputers/scalers **inside each training fold**, never on the full dataset.
- Select MLP regularization using **inner battery-wise validation**, excluding the outer test battery.
- Do not use discharge capacity, full-discharge duration, or any other post-window information as early-discharge model inputs.
- Do not interpret EIS `Re`/`Rct` as equivalent to DC least-squares internal resistance.

## 7. Models and evaluation design

| Model | Implementation | Baseline configuration |
|---|---|---|
| Linear Regression | `LinearRegression` | Median imputation and standardization |
| Random Forest | `RandomForestRegressor` | 100 trees, `min_samples_leaf=3`, seed 42; median imputation |
| MLP | `MLPRegressor` | Hidden layers `(32, 16)`, ReLU, Adam, max 250 iterations; imputation and standardization |

MLP `alpha` is selected from `{0.1, 1.0, 10.0}` by an inner battery-wise validation. Internal `early_stopping` is disabled to avoid random cycle-level splits inside the estimator. The MLP is a baseline implementation, not a tuned production model.

**Outer evaluation:** hold out each of `B0005`, `B0006`, `B0007`, `B0018` in turn. Models are fit on the other three cells. Inner validation rotates among training cells. Summary metrics are the **arithmetic mean of the four battery-wise fold metrics**; they are not pooled per-cycle metrics. There are only four independent test cells, so generalization claims must be cautious.

## 8. Recorded baseline results

Source: tracked `results/tables/model_summary.csv` from the previous four-battery run (2026-10-17).

| Model | Mean MAE (pp) | Mean RMSE (pp) | Mean R² |
|---|---:|---:|---:|
| **Random Forest** | **4.020** | **4.788** | **0.745** |
| Linear Regression | 6.505 | 7.311 | 0.167 |
| MLP | 105.488 | 108.762 | -466.560 |

`pp` = percentage points of SOH. These numbers are **preliminary** and apply to the described data preprocessing and LOBO evaluation. The MLP's extremely negative R² reflects severe generalization failure, particularly for the held-out B0007 cell. It must not be omitted or replaced with an unsupported improvement claim.

![SOH degradation](results/figures/soh_degradation.png)

![Model comparison](results/figures/model_comparison.png)

![Actual vs predicted](results/figures/actual_vs_predicted_soh.png)

## 9. Research extensions and publication roadmap

The following are **proposed investigations**, not established improvements:

1. **Early-window sensitivity:** compare first `N = 10, 20, 30, 50, 100` samples and fixed-duration windows; report the effective time span of each window.
2. **Feature ablation:** evaluate voltage-only, current-only, temperature-only and combined subsets. The repository includes `src/experiments_ablation.py` and an existing snapshot `results/tables/ablation_seed_42.csv`; review its exact settings before citing results.
3. **Measurement robustness:** perturb voltage/current/temperature with calibrated noise, ADC quantization, gain/offset errors and thermal drift. Compare clean-trained vs perturbed-trained models.
4. **MLP failure analysis:** inspect target scaling, optimization convergence, outlier predictions, seeds, learning rates, regularization, architecture and battery-wise domain shift. Keep all tuning inside training batteries.
5. **Statistical rigor:** report per-battery outcomes and uncertainty; four cells are insufficient for strong population-level claims.
6. **Reproducibility:** pin exact dependency versions, record machine/environment and seeds, and publish experiment configurations alongside new results.

## 10. Research integrity and limitations

- The NASA dataset is based on **lithium-ion cells**; the other battery article studies **lead-acid** instrumentation. Results must not be conflated.
- Relative SOH requires a valid capacity reference for the evaluated cell.
- The input feature window may not be physically comparable across cycles.
- LOBO on four cells is useful for a baseline, but does not establish broad generalization across chemistries, temperatures, operating conditions or battery manufacturers.
- The stored figures and tables are **snapshots of an executed baseline**, not evidence that proposed ablation/noise experiments were completed.
- Model serialization with `joblib` is Python-environment dependent and must only be loaded from trusted sources.

## 11. GitHub upload

```bash
git init
git add README.md requirements.txt .gitignore src/ notebooks/ data/raw/.gitkeep data/processed/.gitkeep models/.gitkeep results/
git status
git commit -m "Initial NASA SOH baseline: LOBO evaluation and reproducible scripts"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Before pushing, verify that **no `.mat`, `.joblib`, environment files, secrets or generated intermediate CSVs** appear in `git status`. Replace the example GitHub URL with your repository URL. If the remote already has a history, pull/reconcile rather than force-pushing.

## 12. References and attribution

- NASA Prognostics Center of Excellence, **Battery Aging Dataset**. https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- NASA battery dataset archive: https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
- scikit-learn documentation: https://scikit-learn.org/stable/

If you publish results, cite the original NASA dataset and relevant scientific literature in the paper, and record the dataset version and acquisition date. Authorship and project license have intentionally not been invented; add a `LICENSE` only after deciding the appropriate terms.
