from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from soh_features import FEATURES

ROOT = Path(__file__).resolve().parent.parent


def make_model(name, seed):
    if name == 'LinearRegression':
        estimator = LinearRegression()
    elif name == 'RandomForest':
        estimator = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                          random_state=seed, n_jobs=-1)
    elif name == 'MLP':
        # No random-cycle validation. Early stopping is disabled because
        # sklearn's internal validation split would mix cycles by battery.
        estimator = MLPRegressor(hidden_layer_sizes=(32,16), activation='relu',
                                 solver='adam', alpha=1.0, learning_rate_init=0.001,
                                 max_iter=250, tol=0.001, n_iter_no_change=20, early_stopping=False, random_state=seed)
    else:
        raise ValueError(name)
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if name != 'RandomForest':
        steps.append(('scaler', StandardScaler()))
    steps.append(('model', estimator))
    return Pipeline(steps)


def metrics(y, pred):
    return dict(MAE_pp=float(mean_absolute_error(y,pred)),
                RMSE_pp=float(np.sqrt(mean_squared_error(y,pred))),
                R2=float(r2_score(y,pred)) if len(y)>1 else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    df = pd.read_csv(ROOT / 'data/processed/nasa_soh_features.csv')
    if df['battery_id'].nunique() < 3:
        raise ValueError('At least three batteries required for train/validation/test groups')
    if df[FEATURES + ['soh_pct']].isna().any().any():
        raise ValueError('Missing features/labels: inspect dataset before training')
    output = ROOT / 'results/v1/tables'; output.mkdir(parents=True,exist_ok=True)
    models_dir = ROOT / 'models/v1'; models_dir.mkdir(parents=True,exist_ok=True)
    figdir = ROOT / 'results/v1/figures'; figdir.mkdir(parents=True,exist_ok=True)
    batteries = sorted(df['battery_id'].unique())
    records, predictions, selections = [], [], []
    for test_battery in batteries:
        train_batteries = [b for b in batteries if b != test_battery]
        # Inner group-based validation selects the MLP regularization strength.
        # All hyperparameter selection excludes the held-out test battery.
        for name in ['LinearRegression','RandomForest','MLP']:
            alphas = [0.1,1.0,10.0] if name == 'MLP' else [None]
            candidates = []
            for alpha in alphas:
                inner_mae = []
                for val_battery in train_batteries:
                    inner_train = df[df.battery_id.isin([b for b in train_batteries if b != val_battery])]
                    inner_val = df[df.battery_id == val_battery]
                    model = make_model(name, args.seed)
                    if alpha is not None:
                        model.set_params(model__alpha=alpha)
                    model.fit(inner_train[FEATURES], inner_train['soh_pct'])
                    pred = model.predict(inner_val[FEATURES])
                    inner_mae.append(mean_absolute_error(inner_val['soh_pct'],pred))
                candidates.append((float(np.mean(inner_mae)),alpha))
            best_val_mae, best_alpha = min(candidates, key=lambda t:t[0])
            model = make_model(name,args.seed)
            if best_alpha is not None:
                model.set_params(model__alpha=best_alpha)
            train = df[df.battery_id != test_battery]
            test = df[df.battery_id == test_battery].copy()
            model.fit(train[FEATURES],train['soh_pct'])
            pred = model.predict(test[FEATURES])
            score = metrics(test['soh_pct'],pred)
            records.append(dict(model=name,test_battery=test_battery,
                                validation_MAE_pp=best_val_mae,**score))
            selections.append(dict(model=name,test_battery=test_battery,
                                   selected_alpha=best_alpha,validation_MAE_pp=best_val_mae))
            for (_,row), yhat in zip(test.iterrows(),pred):
                predictions.append(dict(model=name,battery_id=test_battery,
                                        cycle_index=int(row['cycle_index']),
                                        discharge_number=int(row['discharge_number']),
                                        soh_actual=float(row['soh_pct']),soh_predicted=float(yhat)))
            joblib.dump({'pipeline':model,'features':FEATURES,
                         'training_batteries':train_batteries,'test_battery':test_battery},
                        models_dir / f'{name}_test_{test_battery}.joblib')
            print(name,test_battery,score)
    result=pd.DataFrame(records); pred_df=pd.DataFrame(predictions)
    result.to_csv(output/'model_metrics.csv',index=False)
    pred_df.to_csv(output/'model_predictions.csv',index=False)
    pd.DataFrame(selections).to_csv(output/'model_selection.csv',index=False)
    print('\nMean metrics across held-out batteries:')
    print(result.groupby('model')[['MAE_pp','RMSE_pp','R2']].mean().round(3))
    fig,ax=plt.subplots(figsize=(7,6))
    for name,g in pred_df.groupby('model'):
        ax.scatter(g['soh_actual'],g['soh_predicted'],s=12,alpha=.4,label=name)
    lo=min(pred_df[['soh_actual','soh_predicted']].min())
    hi=max(pred_df[['soh_actual','soh_predicted']].max())
    ax.plot([lo,hi],[lo,hi],'k--',lw=1)
    ax.set(xlabel='Actual SOH (%)',ylabel='Predicted SOH (%)',title='Held-out battery predictions')
    ax.grid(alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(figdir/'actual_vs_predicted_soh.png',dpi=160);plt.close(fig)

if __name__ == '__main__':
    main()
