from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat


def _cycles(value):
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray):
        return list(value.ravel())
    raise TypeError(f"Unsupported cycle structure: {type(value)}")


def _vector(data, key):
    if key not in data:
        raise KeyError(f"Missing {key}; available: {list(data)}")
    return np.asarray(data[key], dtype=float).ravel()


def _scalar(data, key, default=np.nan):
    a = np.asarray(data.get(key, default)).ravel()
    return float(np.real(a[0])) if a.size else default


def inspect_mat(filepath):
    path = Path(filepath)
    mat = loadmat(path, simplify_cells=True)
    battery = mat[path.stem]
    cycles = _cycles(battery['cycle'])
    print(f"\nFILE: {path.name}; total cycles: {len(cycles)}")
    kinds = pd.Series([str(c['type']).lower() for c in cycles]).value_counts()
    print('Cycle distribution:', kinds.to_dict())
    for kind in kinds.index:
        sample = next(c for c in cycles if str(c['type']).lower() == kind)
        print(f"[{kind.upper()}]")
        for key, value in sample['data'].items():
            arr = np.asarray(value)
            print(f"  {key:25s} shape={str(arr.shape):14s} dtype={arr.dtype}")
    return cycles


def inspect_all_mat_files(data_dir='data/raw'):
    paths = sorted(Path(data_dir).rglob('B*.mat'))
    if not paths:
        raise FileNotFoundError(f'No B*.mat files found in {data_dir}')
    for path in paths:
        try:
            inspect_mat(path)
        except Exception as exc:
            print(f'ERROR reading {path.name}: {exc}')


def load_battery(filepath):
    path = Path(filepath)
    mat = loadmat(path, simplify_cells=True)
    if path.stem not in mat:
        raise KeyError(f'Expected MATLAB variable {path.stem}; found {list(mat)}')
    cycles = _cycles(mat[path.stem]['cycle'])
    discharge_rows, impedance_rows = [], []
    for idx, cycle in enumerate(cycles):
        if not isinstance(cycle, dict):
            raise TypeError(f'{path.name}, cycle {idx}: expected dict, got {type(cycle)}')
        kind = str(cycle['type']).strip().lower()
        data = cycle['data']
        if kind == 'discharge':
            v = _vector(data, 'Voltage_measured')
            i = _vector(data, 'Current_measured')
            t = _vector(data, 'Temperature_measured')
            ts = _vector(data, 'Time')
            if len({len(v), len(i), len(t), len(ts)}) != 1:
                raise ValueError(f'Mismatched vectors in {path.name}, cycle {idx}')
            capacity = _scalar(data, 'Capacity')
            discharge_rows.extend(dict(
                battery_id=path.stem, cycle_index=idx, time_s=float(ts[j]),
                voltage_v=float(v[j]), current_a_raw=float(i[j]),
                temperature_c=float(t[j]), capacity_ah=capacity
            ) for j in range(len(v)))
        elif kind == 'impedance':
            impedance_rows.append(dict(
                battery_id=path.stem, cycle_index=idx,
                Re_ohm=_scalar(data, 'Re'), Rct_ohm=_scalar(data, 'Rct')
            ))
    return pd.DataFrame(discharge_rows), pd.DataFrame(impedance_rows)


def load_all_batteries(data_dir='data/raw'):
    paths = sorted(Path(data_dir).rglob('B*.mat'))
    if not paths:
        raise FileNotFoundError(f'No B*.mat files found in {data_dir}')
    discharges, impedances = [], []
    for path in paths:
        discharge, impedance = load_battery(path)
        if not discharge.empty:
            discharges.append(discharge)
        if not impedance.empty:
            impedances.append(impedance)
    return (pd.concat(discharges, ignore_index=True) if discharges else pd.DataFrame(),
            pd.concat(impedances, ignore_index=True) if impedances else pd.DataFrame())
