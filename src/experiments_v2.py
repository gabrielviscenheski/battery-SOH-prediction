"""Nested battery-level evaluation, feature ablation, window length and sensor robustness.

Uses the ORIGINAL repository's data_loader, soh_features and model definitions.
No outer test battery is used for hyperparameter selection. Results are NEW,
not the baseline metrics included in the paper.
"""
import argparse
import json
import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.exceptions import ConvergenceWarning
from models_v2 import make_model
from soh_features import FEATURES, build_soh_dataset

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('LinearRegression', 'RandomForest', 'MLP')
GROUPS = {
    'all': FEATURES,
    'no_voltage': [x for x in FEATURES if not x.startswith('voltage_')],
    'no_current': [x for x in FEATURES if not x.startswith('current_')],
    'no_temperature': [x for x in FEATURES if not x.startswith('temperature_')],
    'no_elapsed_time': [x for x in FEATURES if x != 'elapsed_time_s'],
    'voltage_only': [x for x in FEATURES if x.startswith('voltage_')],
}

def candidate_params(name, quick=False):
    if name == 'LinearRegression':
        return [{}]
    if name == 'RandomForest':
        return [{'model__n_estimators': n, 'model__min_samples_leaf': leaf}
                for n in ([100] if quick else [100, 200])
                for leaf in ([3] if quick else [2, 3, 5])]
    return [{'model__hidden_layer_sizes': h, 'model__alpha': alpha,
             'model__max_iter': 300 if quick else 600}
            for h in ([(32, 16)] if quick else [(16,), (32, 16)])
            for alpha in ([1.0] if quick else [0.1, 1.0, 10.0])]

def validate(df, features):
    required = set(features) | {'battery_id', 'cycle_index', 'soh_pct'}
    if missing := required.difference(df.columns):
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.battery_id.nunique() < 3:
        raise ValueError('Nested battery validation needs at least 3 cells')
    if not np.isfinite(df[features + ['soh_pct']].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite features/labels; inspect preprocessing')
    if df.duplicated(['battery_id', 'cycle_index']).any():
        raise ValueError('Duplicate battery/cycle identifiers')

def fit(name, params, seed, train, features):
    model = make_model(name, seed).set_params(**params)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        model.fit(train[features], train.soh_pct)
    return model

def choose(train, name, features, seed, quick):
    cells = sorted(train.battery_id.unique())
    if len(cells) < 2:
        raise ValueError('At least 2 training cells needed')
    scores = []
    for params in candidate_params(name, quick):
        fold = []
        for val in cells:
            a, b = train[train.battery_id != val], train[train.battery_id == val]
            model = fit(name, params, seed, a, features)
            fold.append(mean_absolute_error(b.soh_pct, model.predict(b[features])))
        scores.append((float(np.mean(fold)), json.dumps(params, sort_keys=True), params))
    scores.sort(key=lambda x: (x[0], x[1]))
    return scores[0][2], scores[0][0]

def metrics(actual, predicted):
    return {'MAE_pp': float(mean_absolute_error(actual, predicted)),
            'RMSE_pp': float(np.sqrt(mean_squared_error(actual, predicted))),
            'R2': float(r2_score(actual, predicted)) if len(actual) > 1 else float('nan')}

def nested_evaluate(df, seeds, features, quick, label='baseline', perturbed=None):
    validate(df, features)
    if perturbed is not None:
        validate(perturbed, features)
        # Align by battery/cycle; missing cycles are not silently dropped.
        if set(map(tuple, df[['battery_id','cycle_index']].to_numpy())) != set(map(tuple, perturbed[['battery_id','cycle_index']].to_numpy())):
            raise ValueError('Perturbation changed the available cycles; cannot compare')
    rows, preds, choices = [], [], []
    for seed in seeds:
        for held in sorted(df.battery_id.unique()):
            train = df[df.battery_id != held]
            test = (perturbed if perturbed is not None else df)
            test = test[test.battery_id == held].sort_values('cycle_index')
            for name in MODELS:
                params, inner_mae = choose(train, name, features, seed, quick)
                model = fit(name, params, seed, train, features)
                predicted = model.predict(test[features])
                rows.append({'experiment': label, 'seed': seed, 'battery_id': held,
                             'model': name, 'n_cycles': len(test), **metrics(test.soh_pct, predicted)})
                choices.append({'experiment': label, 'seed': seed, 'battery_id': held,
                                'model': name, 'inner_MAE_pp': inner_mae,
                                'hyperparameters': json.dumps(params, sort_keys=True)})
                preds.extend({'experiment': label, 'seed': seed, 'battery_id': held,
                              'model': name, 'cycle_index': int(c), 'actual': float(y),
                              'predicted': float(p)} for c, y, p in zip(test.cycle_index, test.soh_pct, predicted))
    return pd.DataFrame(rows), pd.DataFrame(preds), pd.DataFrame(choices)

def perturb_discharge(raw, kind, magnitude, seed):
    """Perturb VOLTAGE in the first-window source signals, before feature extraction.
    Gaussian noise and quantization are in V; offset in V; gain is fractional.
    Only the held-out battery is perturbed during evaluation (see main).
    """
    df = raw.copy()
    rng = np.random.default_rng(seed)
    v = df.voltage_v.to_numpy(dtype=float).copy()
    if kind == 'noise': v += rng.normal(0, magnitude, len(v))
    elif kind == 'offset': v += magnitude
    elif kind == 'gain': v *= 1.0 + magnitude
    elif kind == 'quantization':
        if magnitude <= 0: raise ValueError('Quantization step must be > 0')
        v = np.round(v / magnitude) * magnitude
    else: raise ValueError(kind)
    df['voltage_v'] = v
    return df

def load_features(samples):
    rawpath = ROOT / 'data/processed/nasa_discharge.csv'
    if not rawpath.exists():
        raise FileNotFoundError(f'{rawpath} missing. Run python src/inspect_data.py first.')
    raw = pd.read_csv(rawpath)
    return raw, build_soh_dataset(raw, n_samples=samples)

def save(df, out, name):
    df.to_csv(out / name, index=False)
    print(f'Saved {out / name} ({len(df)} rows)')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['nested','ablation','windows','robustness','all'], default='nested')
    p.add_argument('--seeds', default='42', help='Comma-separated random seeds')
    p.add_argument('--samples', type=int, default=30)
    p.add_argument('--windows', default='10,20,30,50,100')
    p.add_argument('--quick', action='store_true', help='Small hyperparameter grid for smoke testing')
    p.add_argument('--out', default='results/v2')
    args = p.parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]
    windows = [int(x) for x in args.windows.split(',')]
    if args.samples < 3 or any(x < 3 for x in windows): p.error('sample windows must be >=3')
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    raw, baseline = load_features(args.samples)
    manifest = {'generated_utc': datetime.now(timezone.utc).isoformat(),
                'python': platform.python_version(), 'sklearn': sklearn.__version__,
                'pandas': pd.__version__, 'numpy': np.__version__,
                'experiment': args.experiment, 'seeds': seeds, 'samples': args.samples,
                'windows': windows, 'quick': args.quick,
                'dataset_cells': baseline.groupby('battery_id').size().to_dict(),
                'label_definition': 'capacity / first valid capacity per cell * 100',
                'validation': 'outer leave-one-battery-out; inner leave-one-training-battery-out',
                'note': 'These are new experiments, not the original paper baseline.'}
    (out / 'experiment_manifest.json').write_text(json.dumps(manifest, indent=2, default=str), encoding='utf-8')
    if args.experiment in ('nested','all'):
        m, pred, hp = nested_evaluate(baseline, seeds, FEATURES, args.quick)
        save(m,out,'nested_metrics.csv'); save(pred,out,'nested_predictions.csv'); save(hp,out,'nested_hyperparameters.csv')
        save(m.groupby(['seed','model'],as_index=False)[['MAE_pp','RMSE_pp','R2']].mean(),out,'nested_macro_by_seed.csv')
        save(m.groupby('model',as_index=False)[['MAE_pp','RMSE_pp','R2']].agg(['mean','std']).reset_index(),out,'nested_model_stability.csv')
    if args.experiment in ('ablation','all'):
        parts=[]
        for group, cols in GROUPS.items():
            m,_,_=nested_evaluate(baseline,seeds,cols,args.quick,label=group)
            parts.append(m)
        save(pd.concat(parts,ignore_index=True),out,'ablation_metrics.csv')
    if args.experiment in ('windows','all'):
        parts=[]
        for n in windows:
            df = build_soh_dataset(raw,n_samples=n)
            m,_,_=nested_evaluate(df,seeds,FEATURES,args.quick,label=f'window_{n}')
            m['window_samples'] = n
            parts.append(m)
        save(pd.concat(parts,ignore_index=True),out,'window_metrics.csv')
    if args.experiment in ('robustness','all'):
        # Keep clean train features, perturb ONLY held-out battery source measurements.
        # Target capacity is unchanged; ensure matching SOH label per cycle.
        scenarios = [('noise',0.005),('noise',0.02),('offset',0.01),('offset',-0.01),
                     ('gain',0.01),('gain',-0.01),('quantization',0.005),('quantization',0.02)]
        parts=[]
        for kind, mag in scenarios:
            for seed in seeds:
                changed = perturb_discharge(raw,kind,mag,seed)
                noisy = build_soh_dataset(changed,n_samples=args.samples)
                m,_,_=nested_evaluate(baseline,[seed],FEATURES,args.quick,
                    label=f'{kind}_{mag}',perturbed=noisy)
                m['perturbation'] = kind; m['magnitude'] = mag
                parts.append(m)
        save(pd.concat(parts,ignore_index=True),out,'robustness_metrics.csv')
    print('Finished. Outputs:',out)

if __name__ == '__main__':
    main()
