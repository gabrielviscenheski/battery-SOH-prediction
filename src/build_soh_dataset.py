from pathlib import Path
import argparse
import pandas as pd
from soh_features import build_soh_dataset

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=30)
    args = parser.parse_args()
    if args.samples < 3:
        parser.error('--samples must be >= 3')
    inp = ROOT / 'data/processed/nasa_discharge.csv'
    if not inp.exists():
        raise FileNotFoundError(f'{inp} not found. Run python src/inspect_data.py first.')
    df = build_soh_dataset(pd.read_csv(inp), n_samples=args.samples)
    out = ROOT / 'data/processed/nasa_soh_features.csv'
    df.to_csv(out, index=False)
    print(df.groupby('battery_id').agg(cycles=('soh_pct','size'),
          soh_min=('soh_pct','min'), soh_max=('soh_pct','max')).round(2))
    print('Saved', out)

if __name__ == '__main__':
    main()
