# Battery State-of-Health Estimation Using Machine Learning

**NASA Battery Aging Dataset · Capacity-based SOH · Regression · Cross-battery validation**

A reproducible Python research pipeline for exploring lithium-ion battery degradation and estimating **State of Health (SOH)** from early-discharge voltage, current, and temperature measurements. The repository compares **Linear Regression**, **Random Forest**, and a **Multi-Layer Perceptron (MLP)** under a leave-one-battery-out evaluation protocol.

> **Research status:** This is an experimental baseline, not a production-ready battery management system. The original research also investigates a Zener-based voltage acquisition circuit and Least Squares (LS) resistance estimation. The current SOH pipeline **does not yet use LS resistance as an ML feature** and **does not implement the Zener/ADC circuit simulation**.

## Contents

1. [Research motivation and scope](#research-motivation-and-scope)
2. [What the software does](#what-the-software-does)
3. [Dataset](#dataset)
4. [Methodology](#methodology)
5. [Repository layout](#repository-layout)
6. [Installation](#installation)
7. [Running the pipeline](#running-the-pipeline)
8. [Module reference](#module-reference)
9. [Outputs and how to interpret them](#outputs-and-how-to-interpret-them)
10. [Experimental design and reproducibility](#experimental-design-and-reproducibility)
11. [Limitations and future work](#limitations-and-future-work)
12. [Data attribution](#data-attribution)

## Research motivation and scope

Rechargeable batteries lose usable capacity as they age. Accurate health estimation can support battery monitoring, maintenance planning, and battery management system (BMS) development. This project studies whether relatively simple features extracted from an early portion of a discharge can estimate the **capacity-based SOH** of a battery, including when the model is applied to a cell that was **not used during training**.

The **primary target** is SOH regression. This is **not** yet remaining useful life (RUL) forecasting, prediction of a future SOH trajectory, or an independent internal-resistance estimator.

The original, related research studies **lead-acid batteries**, Zener-based small-signal voltage acquisition, and Least Squares resistance estimation. The public NASA cells used here are **lithium-ion**. Results on these cells must not be represented as experimental validation on lead-acid batteries or on the proposed Zener circuit.

### Research questions

- Can electrical features from the beginning of a discharge estimate capacity-based SOH?

- How do linear, tree-based, and neural-network regressors compare?

- Does performance hold up when the test battery was not present in training?

- Which preprocessing and feature-engineering decisions matter most?

- In future work, can LS-derived resistance or better acquisition hardware improve prediction?

## What the software does

```text
NASA .mat files (B0005, B0006, B0007, B0018)
             |
             v
     Read MATLAB cycles
             |
             +--------------------+
             |                    |
             v                    v
   Discharge time series     EIS/impedance records
             |                    |
             v                    v
  nasa_discharge.csv        nasa_impedance.csv
             |
             v
  Early-discharge feature extraction
  + capacity-derived SOH labels
             |
             v
     nasa_soh_features.csv
             |
             +--------------------------+
             |                          |
             v                          v
       EDA and plots           Leave-one-battery-out
                                       |
                                       v
                            LR / Random Forest / MLP
                                       |
                                       v
                            Metrics, predictions, models
                                       |
                                       v
                              Comparison report
```

The pipeline is intentionally modular: data extraction, feature construction, plotting, training, and reporting can run independently.

## Dataset

**Source:** [NASA Prognostics Center of Excellence — Battery Data Set (ZIP)](https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip)

The initial experiments use four MATLAB files:

| File | Cell | Discharge cycles in the inspected dataset |
|---|---|---:|
| `B0005.mat` | B0005 | 168 |
| `B0006.mat` | B0006 | 168 |
| `B0007.mat` | B0007 | 168 |
| `B0018.mat` | B0018 | 132 |
| **Total** | **4 cells** | **636** |

The previously inspected extraction contains **185,721 discharge time samples** and **887 impedance records**. These counts describe the specific input files previously examined; rerun the inspection script to verify your local copy.

### Data available

The MATLAB files include different cycle types. The loader extracts:

| Measurement | Processed column | Notes |
|---|---|---|
| Battery ID | `battery_id` | E.g. `B0005` |
| Original MATLAB cycle position | `cycle_index` | Includes other cycle types; **not** consecutive discharge count |
| Time | `time_s` | Within-discharge time series |
| Voltage | `voltage_v` | Terminal voltage (V) |
| Current | `current_a_raw` | Original sign convention; typically negative during discharge |
| Temperature | `temperature_c` | Measured temperature (°C) |
| Discharge capacity | `capacity_ah` | Used to calculate SOH **labels**, not model inputs |
| EIS-related quantities | `Re_ohm`, `Rct_ohm` | Separate impedance records, not DC LS resistance ground truth |

**Raw data is intentionally not committed to Git.** Download the dataset yourself and place the four `.mat` files in `data/raw/`.

## Methodology

### 1. Capacity-based State of Health

For discharge cycle $k$ of battery $b$:

```math
\mathrm{SOH}_{b,k}(\%) = 100 \cdot \frac{C_{b,k}}{C_{b,\mathrm{ref}}}
```
- $C_{b,k}$: measured discharge capacity (Ah).

- $C_{b,\mathrm{ref}}$: first **valid included** discharge capacity for that battery.

This is **relative SOH**, not necessarily SOH normalized to a manufacturer's nominal rated capacity. A value above 100% is mathematically possible if a later recorded capacity exceeds the chosen reference.

The current feature-building code computes the reference **after** removing invalid or too-short discharge cycles. Changing the observation-window length can therefore change the included cycles and potentially the reference capacity.

### 2. Early-discharge features

Each valid discharge cycle becomes **one supervised-learning observation**. The initial implementation takes the first `N` recorded samples (default `N = 30`) and extracts:

| Model feature | Meaning |
|---|---|
| `voltage_mean` | Mean voltage in the observation window |
| `voltage_std` | Voltage standard deviation |
| `voltage_min` | Minimum observed voltage |
| `current_mean` | Mean discharge current after sign inversion |
| `current_std` | Discharge-current standard deviation |
| `temperature_mean` | Mean temperature |
| `temperature_std` | Temperature standard deviation |
| `elapsed_time_s` | Time between first and last selected samples |

Other fields saved for identification or supervision include `battery_id`, `cycle_index`, `discharge_number`, `capacity_ah`, `n_samples`, and `soh_pct`.

**Data leakage prevention:** `capacity_ah`, `soh_pct`, `battery_id`, and `discharge_number` are **not** among the eight model input features. Capacity is used only to construct the target. The code does not use full-discharge duration as an input.

**Observation-window caveat:** The first 30 **samples** do not necessarily correspond to the same elapsed time or electrochemical state across batteries. Initial current-onset transients can also vary. Comparing standardized time windows and current conditions is an important future experiment.

### 3. Models

The implementation trains three estimators using scikit-learn:

| Model | Current configuration | Role |
|---|---|---|
| Linear Regression | Ordinary least squares | Simple interpretable baseline |
| Random Forest | 100 trees, `min_samples_leaf=3` | Nonlinear tree ensemble |
| MLP Regressor | `8 → 32 → 16 → 1`, ReLU, Adam, max 250 iterations | Neural-network baseline |

For Linear Regression and MLP, a pipeline applies **median imputation** and **standard scaling**, fitted on training data. Random Forest uses median imputation without scaling. The feature-building and training scripts currently reject missing feature/label values before training; the imputer remains in the pipeline for robustness but is not normally needed for the generated dataset.

The MLP uses an L2 regularization parameter (`alpha`) selected from `0.1`, `1.0`, and `10.0`. Its scikit-learn `early_stopping` setting is **disabled** to avoid the estimator's internal random sample split across batteries. A fixed maximum number of iterations is used instead. Therefore, this code does **not** currently implement group-aware early stopping or plot training/validation learning curves.

### 4. Cross-battery validation

The primary evaluation is **leave-one-battery-out (LOBO)**:

| Fold | Training batteries | Held-out test battery |
|---|---|---|
| 1 | B0006, B0007, B0018 | B0005 |
| 2 | B0005, B0007, B0018 | B0006 |
| 3 | B0005, B0006, B0018 | B0007 |
| 4 | B0005, B0006, B0007 | B0018 |

Within each outer fold, MLP regularization is selected using an **inner leave-one-battery-out validation** over the three training batteries. The selected model is then refitted on all three training batteries and evaluated on the untouched outer test battery. Linear Regression and Random Forest also pass through the inner evaluation code, but they have no hyperparameter search in the current version.

This avoids the common mistake of randomly splitting time samples or discharge cycles from the **same battery** between training and test sets. Nevertheless, four cells provide only a small number of independent battery-level test cases.

### 5. Evaluation metrics

The code calculates:

```math
\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
```
```math
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
```
```math
R^2 = 1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
```
Because the target is SOH expressed as a percentage, MAE and RMSE are reported in **percentage points (pp)**. Lower MAE/RMSE is better; higher $R^2$ is better. **Negative $R^2$** is possible and indicates performance worse than predicting the mean SOH of that particular test set.

The summary file calculates the **unweighted arithmetic mean of per-battery metrics**. This gives each battery equal importance, even though the batteries contain different numbers of discharge cycles. It is not identical to a sample-weighted pooled metric.

## Repository layout

```text
battery-RLS-MLP/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                       # Local .mat files (ignored by Git)
│   └── processed/                 # Generated CSVs (ignored by Git)
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── inspect_data.py
│   ├── soh_features.py
│   ├── build_soh_dataset.py
│   ├── eda.py
│   ├── resistance_analysis.py
│   ├── train_models.py
│   ├── report_results.py
│   └── run_all.py
├── notebooks/
│   └── 02_nasa_dataset_eda.ipynb
├── docs/
│   └── research_plan.md
├── models/                         # Generated .joblib files (ignored by Git)
└── results/
    ├── figures/                    # Selected figures can be committed
    └── tables/                     # Metrics and prediction CSVs
```

## Installation

**Prerequisites:** Python 3.10+ recommended, Git, and enough memory/disk space to process the NASA files. This project uses CPU-compatible scikit-learn; a CUDA GPU is **not required**.

```bash
git clone <YOUR_REPOSITORY_URL>
cd battery-RLS-MLP
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Main dependencies are NumPy, pandas, SciPy, scikit-learn, Matplotlib, joblib, and Jupyter. Versions are constrained in `requirements.txt` but **not fully pinned**; for archival reproducibility, record your exact environment when publishing results.

### Add the NASA files

```text
data/raw/B0005.mat
data/raw/B0006.mat
data/raw/B0007.mat
data/raw/B0018.mat
```

The loader searches recursively for filenames matching `B*.mat` under `data/raw/`. Avoid placing unrelated MATLAB files there, since the parser expects the NASA battery structure.

## Running the pipeline

Run commands from the **repository root**.

### Option A — Full pipeline

```bash
python src/run_all.py
python src/report_results.py
```

`run_all.py` sequentially extracts the data, builds SOH features, creates EDA plots, and trains the models. `report_results.py` is a **separate** command and is not called by `run_all.py`.

### Option B — Individual stages

**1. Inspect and extract MATLAB data:**

```bash
python src/inspect_data.py
```

Writes `data/processed/nasa_discharge.csv` and `data/processed/nasa_impedance.csv`, and prints cycle counts, available MATLAB fields, and descriptive statistics.

**2. Generate SOH labels and feature vectors:**

```bash
python src/build_soh_dataset.py --samples 30
```

Writes `data/processed/nasa_soh_features.csv`. Change `--samples` to investigate another number of early samples (minimum accepted value: 3). **Rerun model training after changing the features.**

**3. Generate exploratory figures:**

```bash
python src/eda.py
```

Writes the capacity-based SOH degradation plot, voltage distributions, and a voltage/current/temperature summary CSV.

**4. Train and evaluate:**

```bash
python src/train_models.py --seed 42
```

Fits all three models for each held-out battery, selects MLP regularization using inner battery-based validation, and writes metrics, predictions, selection records, saved models, and an actual-vs-predicted plot.

**5. Summarize results:**

```bash
python src/report_results.py
```

Creates a model-summary CSV and a comparison figure. This script requires `model_metrics.csv` from the preceding training stage.

### Interactive notebook

```bash
jupyter notebook notebooks/02_nasa_dataset_eda.ipynb
```

The notebook supports interactive dataset exploration; the command-line scripts are the canonical end-to-end workflow.

## Module reference

| File | Responsibility | Important detail |
|---|---|---|
| `data_loader.py` | Read MATLAB battery structures; flatten discharge and impedance records | Uses `scipy.io.loadmat(..., simplify_cells=True)` |
| `inspect_data.py` | Print cycle/field inspection and export raw-derived CSVs | Does not train models |
| `soh_features.py` | Convert each discharge cycle into features and an SOH label | `FEATURES` defines the eight predictors |
| `build_soh_dataset.py` | CLI wrapper for feature extraction | `--samples` controls observation length |
| `eda.py` | Create SOH and voltage visualizations | Reads generated CSVs |
| `resistance_analysis.py` | Compute exploratory LS resistance from a selected voltage/current window | **Not** part of the current ML training pipeline |
| `train_models.py` | Build pipelines, perform LOBO validation, calculate metrics, save fitted models | MLP alpha tuned on other batteries |
| `report_results.py` | Summarize metrics and create comparison chart | Run separately after training |
| `run_all.py` | Orchestrate extraction → features → EDA → training | Does not invoke `report_results.py` |

### Optional LS resistance helper

`estimate_ls_resistance(voltage_v, current_a_raw, min_current_std=0.05)` in `src/resistance_analysis.py` implements the exploratory short-window approximation:

```math
\hat{R}_{\mathrm{LS}} = -\frac{\sum_{k=1}^{N}(I_k-\bar{I})(V_k-\bar{V})}{\sum_{k=1}^{N}(I_k-\bar{I})^2}
```
It converts the NASA current sign convention to positive discharge current and returns `NaN` for insufficient current variation or invalid/nonpositive estimates. It assumes approximately constant OCV over the window. **It is not an independently validated resistance reference**, and it is not automatically included in `FEATURES`.

## Outputs and how to interpret them

### Generated datasets (not committed by default)

| Path | Description |
|---|---|
| `data/processed/nasa_discharge.csv` | One row per discharge time sample |
| `data/processed/nasa_impedance.csv` | EIS-related records from impedance cycles |
| `data/processed/nasa_soh_features.csv` | One row per eligible discharge cycle; eight predictors and SOH target |

### Evaluation tables

| Path | Description |
|---|---|
| `results/tables/voltage_summary.csv` | Per-battery measurement ranges |
| `results/tables/model_metrics.csv` | MAE, RMSE, R², and inner validation MAE per model and test battery |
| `results/tables/model_predictions.csv` | Per-cycle actual and predicted SOH |
| `results/tables/model_selection.csv` | Selected MLP `alpha` and validation scores |
| `results/tables/model_summary.csv` | Unweighted average metrics across test batteries; created by `report_results.py` |

### Figures

| Path | Description |
|---|---|
| `results/figures/soh_degradation.png` | SOH (%) vs. discharge number, grouped by battery |
| `results/figures/voltage_distribution.png` | Voltage distributions across batteries |
| `results/figures/actual_vs_predicted_soh.png` | Predicted vs. actual SOH across held-out batteries |
| `results/figures/model_comparison.png` | Per-battery MAE by model; **symmetric-logarithmic y-axis** |

### Saved models

Training writes `models/<ModelName>_test_<BatteryID>.joblib`. Each file contains a fitted scikit-learn pipeline and metadata identifying the input feature names and the training/test batteries. These are **fold-specific research artifacts**, not a single universally validated deployment model. The repository's `.gitignore` excludes these binary files.

### Current baseline findings

The included previously generated results suggest that **Random Forest performed best on mean held-out-battery MAE** among the tested configurations. The current MLP baseline produced very large errors on some held-out batteries; it should **not** be described as a successful or validated improvement. See the committed `results/tables/model_metrics.csv` and `model_summary.csv` for exact recorded values, and rerun the pipeline before reporting them in a paper.

The figures and CSVs in `results/` are **experimental outputs**, not evidence of an implemented hardware comparison or a validated resistance-enhanced neural network.

## Experimental design and reproducibility

To reproduce a reported run:

1. Use the same four NASA MATLAB files and document their source/version.
2. Record the Python and package versions.
3. Use the same `--samples` setting (default: 30) and `--seed` (default: 42).
4. Regenerate the processed CSVs from the original `.mat` files.
5. Run all four outer held-out-battery folds.
6. Report **per-battery** metrics, not only an overall mean.
7. Record any changes to features, models, or hyperparameter selection.

The training script sets a random seed for stochastic estimators, but exact numerical reproducibility may still vary with package versions, hardware, and parallel execution.

**Do not** choose a model based on outer-test performance and then describe those same held-out scores as an unbiased final assessment. Future model selection should be performed within the training/validation process or confirmed on an independent external dataset.

## Limitations and future work

### Current limitations

- **Only four batteries:** Battery-level generalization evidence is limited.

- **Chemistry mismatch:** NASA lithium-ion data does not validate the original lead-acid circuit.

- **Early sample window:** The first 30 points may not reflect identical elapsed time or load conditions.

- **Relative SOH definition:** Each cell's first included valid discharge sets its own 100% reference.

- **MLP instability:** The present configuration can fail badly on unseen batteries; the existing results do not establish an MLP advantage.

- **No independent LS resistance target:** EIS parameters (`Re`, `Rct`) are not automatically interchangeable with DC resistance estimates.

- **No Zener/ADC simulation:** Circuit-level benefits have not yet been implemented or demonstrated in this pipeline.

- **No future-life forecast:** SOH estimation from a discharge window is different from predicting future degradation or RUL.

- **No group-aware early stopping:** MLP training currently uses fixed iteration limits instead.

### Proposed next experiments (not implemented)

- Compare **fixed-duration** and fixed-sample early-discharge windows.

- Add battery-aware feature ablations and more systematic nested hyperparameter tuning.

- Stabilize MLP training and compare against Random Forest without using held-out test cells for model selection.

- Examine current-step windows suitable for physically meaningful LS resistance estimation.

- Test whether a **validated** resistance feature improves SOH prediction.

- Model a traditional voltage divider, Zener front end, ADC quantization, temperature effects, and noise in a **separate** controlled study.

- Collect independent experimental measurements if claiming real circuit performance.

- Validate on additional cells or external datasets (e.g. [CALCE](https://calce.umd.edu/data) and [Oxford Battery Degradation Dataset](https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac)).

- Explore RUL forecasting only after defining an explicit prediction horizon and end-of-life criterion.

For the detailed research plan, see [`docs/research_plan.md`](docs/research_plan.md).

## Data attribution

The battery data belongs to the original NASA dataset authors/providers. This repository distributes processing and modeling code, **not** the original `.mat` files. When publishing research, cite the original NASA data source and any relevant dataset documentation or publications.

**Dataset:** [NASA Battery Data Set](https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip)

**---**

**Project focus:** Reproducible, leakage-aware battery SOH estimation and scientifically defensible comparisons between regression baselines and a lightweight neural network.
