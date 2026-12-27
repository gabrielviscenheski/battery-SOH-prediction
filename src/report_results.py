from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent
T=ROOT/'results/v1/tables'; F=ROOT/'results/v1/figures'; F.mkdir(parents=True,exist_ok=True)
m=pd.read_csv(T/'model_metrics.csv')
summary=m.groupby('model')[['MAE_pp','RMSE_pp','R2']].mean().sort_values('MAE_pp')
summary.to_csv(T/'model_summary.csv')
fig,ax=plt.subplots(figsize=(9,5))
for name,g in m.groupby('model'):
    ax.plot(g['test_battery'],g['MAE_pp'],marker='o',label=name)
ax.set_yscale('symlog',linthresh=1)
ax.set(xlabel='Held-out battery',ylabel='MAE (percentage points, symlog)',title='SOH model comparison (unseen batteries)')
ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(F/'model_comparison.png',dpi=160);plt.close(fig)
print(summary.round(3))
