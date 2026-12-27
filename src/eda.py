from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data/processed'
FIG = ROOT / 'results/v1/figures'
TABLE = ROOT / 'results/v1/tables'


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TABLE.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA / 'nasa_discharge.csv')
    s = pd.read_csv(DATA / 'nasa_soh_features.csv')
    voltage = d.groupby('battery_id').agg(
        samples=('voltage_v','size'), voltage_min=('voltage_v','min'),
        voltage_max=('voltage_v','max'), voltage_mean=('voltage_v','mean'),
        current_min=('current_a_raw','min'), current_max=('current_a_raw','max'),
        temperature_min=('temperature_c','min'), temperature_max=('temperature_c','max')
    )
    print(voltage.round(4))
    voltage.to_csv(TABLE / 'voltage_summary.csv')
    fig, ax = plt.subplots(figsize=(9,5))
    for name, g in s.groupby('battery_id'):
        ax.plot(g['discharge_number'], g['soh_pct'], label=name)
    ax.set(xlabel='Discharge number', ylabel='SOH (%)', title='Capacity-based SOH degradation')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / 'soh_degradation.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    for name, g in d.groupby('battery_id'):
        ax.hist(g['voltage_v'], bins=60, density=True, alpha=.35, label=name)
    ax.set(xlabel='Voltage (V)', ylabel='Density', title='Discharge voltage distribution')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / 'voltage_distribution.png', dpi=160); plt.close(fig)
    print('Figures saved to', FIG)

if __name__ == '__main__':
    main()
