import numpy as np


def estimate_ls_resistance(voltage_v, current_a_raw, min_current_std=0.05):
    """Exploratory LS resistance, not ground truth.

    NASA current is negative for discharge, so invert it. Assumes OCV
    approximately constant in window; not valid under strong polarization.
    """
    v = np.asarray(voltage_v, dtype=float)
    i = -np.asarray(current_a_raw, dtype=float)
    if len(v) < 3 or len(v) != len(i) or not (np.isfinite(v).all() and np.isfinite(i).all()):
        return np.nan
    di = i - i.mean()
    if di.std() < min_current_std:
        return np.nan
    dv = v - v.mean()
    r = -float(np.dot(di, dv) / np.dot(di, di))
    return r if np.isfinite(r) and r > 0 else np.nan
