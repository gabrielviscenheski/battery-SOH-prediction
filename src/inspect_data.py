from pathlib import Path
from data_loader import inspect_all_mat_files, load_all_batteries

ROOT = Path(__file__).resolve().parent.parent


def main():
    raw = ROOT / 'data' / 'raw'
    processed = ROOT / 'data' / 'processed'
    processed.mkdir(parents=True, exist_ok=True)
    inspect_all_mat_files(raw)
    discharge, impedance = load_all_batteries(raw)
    print('\nDISCHARGE:', discharge.shape)
    print(discharge.head())
    print('\nIMPEDANCE:', impedance.shape)
    print(impedance.head())
    if not discharge.empty:
        print(discharge.groupby('battery_id').agg(
            samples=('voltage_v','size'), cycles=('cycle_index','nunique'),
            voltage_min=('voltage_v','min'), voltage_max=('voltage_v','max'),
            current_min=('current_a_raw','min'), current_max=('current_a_raw','max'),
            temperature_min=('temperature_c','min'), temperature_max=('temperature_c','max')
        ).round(4))
    discharge.to_csv(processed / 'nasa_discharge.csv', index=False)
    impedance.to_csv(processed / 'nasa_impedance.csv', index=False)
    print('Saved CSVs to', processed)

if __name__ == '__main__':
    main()
