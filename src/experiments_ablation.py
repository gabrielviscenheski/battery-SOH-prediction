"""Ablação de grupos de atributos com LOBO; resultados novos NÃO estão no artigo.
Executar na raiz do repo: python src/experiments_ablation.py --seed 42
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from train_models import make_model

ROOT=Path(__file__).resolve().parents[1]
GROUPS={
 'tensao':['voltage_mean','voltage_std','voltage_min'],
 'tensao_corrente':['voltage_mean','voltage_std','voltage_min','current_mean','current_std'],
 'tensao_temperatura':['voltage_mean','voltage_std','voltage_min','temperature_mean','temperature_std'],
 'todos':['voltage_mean','voltage_std','voltage_min','current_mean','current_std','temperature_mean','temperature_std','elapsed_time_s'],
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42)
 p.add_argument('--models',nargs='+',default=['LinearRegression','RandomForest','MLP'],choices=['LinearRegression','RandomForest','MLP'])
 a=p.parse_args()
 df=pd.read_csv(ROOT/'data/processed/nasa_soh_features.csv')
 results=[]
 for group,features in GROUPS.items():
  if df[features+['soh_pct']].isna().any().any(): raise ValueError('Valores ausentes; auditar antes de treinar')
  for test_id in sorted(df.battery_id.unique()):
   train=df[df.battery_id!=test_id];test=df[df.battery_id==test_id]
   for model_name in a.models:
    # Para MLP, escolher alpha somente por validação interna entre baterias de treino.
    alphas=[0.1,1.0,10.0] if model_name=='MLP' else [None]
    scores=[]
    for alpha in alphas:
     fold_errors=[]
     for val_id in sorted(train.battery_id.unique()):
      inner=train[train.battery_id!=val_id];val=train[train.battery_id==val_id]
      model=make_model(model_name,a.seed)
      if alpha is not None:model.set_params(model__alpha=alpha)
      model.fit(inner[features],inner.soh_pct)
      fold_errors.append(mean_absolute_error(val.soh_pct,model.predict(val[features])))
     scores.append((np.mean(fold_errors),alpha))
    best_alpha=min(scores,key=lambda x:x[0])[1]
    model=make_model(model_name,a.seed)
    if best_alpha is not None:model.set_params(model__alpha=best_alpha)
    model.fit(train[features],train.soh_pct);pred=model.predict(test[features])
    results.append(dict(grupo=group,modelo=model_name,bateria_teste=test_id,seed=a.seed,
      alpha=best_alpha,MAE_pp=mean_absolute_error(test.soh_pct,pred),
      RMSE_pp=np.sqrt(mean_squared_error(test.soh_pct,pred)),R2=r2_score(test.soh_pct,pred)))
 out=ROOT/'results/v1/tables';out.mkdir(parents=True,exist_ok=True)
 res=pd.DataFrame(results);res.to_csv(out/f'ablation_seed_{a.seed}.csv',index=False)
 print(res.groupby(['grupo','modelo'])[['MAE_pp','RMSE_pp','R2']].mean().round(3).to_string())
 print('Salvo:',out/f'ablation_seed_{a.seed}.csv')
if __name__=='__main__':main()
