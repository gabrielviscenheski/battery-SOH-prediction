import numpy as np
import pandas as pd

FEATURES = [
    'voltage_mean', 'voltage_std', 'voltage_min',
    'current_mean', 'current_std',
    'temperature_mean', 'temperature_std', 'elapsed_time_s'
]


def build_soh_dataset(discharge_df, n_samples=30):
    """SOH from discharge capacity; features from first n_samples only.

    Initial valid capacity per battery is the reference. No capacity-derived
    feature or full-discharge duration is used as a predictor.
    """
    required = {'battery_id','cycle_index','time_s','voltage_v',
                'current_a_raw','temperature_c','capacity_ah'}
    missing = required - set(discharge_df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    records = []
    for (battery, cycle), group in discharge_df.groupby(['battery_id','cycle_index'], sort=True):
        group = group.sort_values('time_s')
        if len(group) < n_samples:
            continue
        capacity = float(group['capacity_ah'].iloc[0])
        if not np.isfinite(capacity) or capacity <= 0:
            continue
        early = group.iloc[:n_samples]
        cols = ['voltage_v','current_a_raw','temperature_c','time_s']
        if not np.isfinite(early[cols].to_numpy(dtype=float)).all():
            continue
        duration = float(early['time_s'].iloc[-1] - early['time_s'].iloc[0])
        if duration <= 0:
            continue
        current = -early['current_a_raw']  # positive discharge current
        records.append(dict(
            battery_id=battery, cycle_index=cycle, capacity_ah=capacity,
            voltage_mean=early['voltage_v'].mean(),
            voltage_std=early['voltage_v'].std(ddof=0),
            voltage_min=early['voltage_v'].min(),
            current_mean=current.mean(), current_std=current.std(ddof=0),
            temperature_mean=early['temperature_c'].mean(),
            temperature_std=early['temperature_c'].std(ddof=0),
            elapsed_time_s=duration, n_samples=n_samples
        ))
    if not records:
        raise ValueError('No valid cycles available')
    df = pd.DataFrame(records).sort_values(['battery_id','cycle_index']).reset_index(drop=True)
    ref = df.groupby('battery_id')['capacity_ah'].transform('first')
    df['soh_pct'] = 100.0 * df['capacity_ah'] / ref
    df['discharge_number'] = df.groupby('battery_id').cumcount() + 1
    return df
