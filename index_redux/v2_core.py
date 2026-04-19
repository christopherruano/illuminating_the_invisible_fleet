"""
DFI v2: Three-sensor residualized dark fishing index.

Combines SAR (dark fishing), VIIRS (nighttime lights), and Sentinel-2
(dark vessels) after residualizing each against shipping lane density
and coastal proximity. Fixed reliability weights: SAR 0.5, VIIRS 0.3, S2 0.2.

Usage:
    from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS
    df = pd.read_parquet(path, columns=NEEDED_COLS)
    result = compute_v2_for_month(df)
"""
import numpy as np
import pandas as pd

# Fixed reliability weights reflecting sensor confidence ranking:
# SAR: highest (detects fishing specifically via fishing_score, excludes AIS-matched)
# VIIRS: medium (nighttime lights, includes tracked vessels — no matching metadata)
# S2: lowest (daytime optical, cloud-dependent, includes non-fishing vessels)
W_SAR, W_VIIRS, W_S2 = 0.5, 0.3, 0.2

# Shore band encoding for vectorized OLS
SHORE_MAP = {'0-10km': 1, '10-50km': 2, '50-100km': 3, '100km+': 4}

# Columns required from cell_indices_month parquets
NEEDED_COLS = [
    'i_lat', 'i_lon', 'year', 'month', 'eez_id',
    'n_detect_sum', 'cvg_sum',                    # VIIRS: all detections, overpasses
    'n_detect_dark_fishing', 'n_scenes',           # SAR: unmatched fishing, scenes
    's2_detect_dark_vessel', 's2_effective_cov',   # S2: unmatched vessels, coverage
    'sd_commercial', 'sd_nonfishing',              # shipping lane density (time-invariant)
    'shore_band',                                  # coastal proximity band
    'dfi_combined',                                # original DFI (for comparison)
]


def _residualize(y, sd_comm, sd_nonf, shore_codes, min_obs=100):
    """
    OLS residualize log-rate against shipping infrastructure.

    Design matrix:
        [intercept, log(commercial+1), log(nonfishing+1),
         I(0-10km), I(10-50km), I(50-100km)]
    Reference category: 100km+ from shore.

    Removes: shipping lane contamination, coastal congestion.
    Preserves: within-cell time-series variation (ship density is static).
    """
    valid = np.isfinite(y) & np.isfinite(sd_comm) & np.isfinite(sd_nonf) & (shore_codes > 0)
    nv = valid.sum()
    if nv < min_obs:
        return y.copy()
    X = np.empty((nv, 6))
    X[:, 0] = 1.0
    X[:, 1] = np.log1p(sd_comm[valid])
    X[:, 2] = np.log1p(sd_nonf[valid])
    X[:, 3] = (shore_codes[valid] == 1).astype(float)
    X[:, 4] = (shore_codes[valid] == 2).astype(float)
    X[:, 5] = (shore_codes[valid] == 3).astype(float)
    try:
        beta = np.linalg.lstsq(X, y[valid], rcond=None)[0]
        out = y.copy()
        out[valid] = y[valid] - X @ beta
        return out
    except Exception:
        return y.copy()


def _zscore(arr):
    """Within-month z-score of finite values. NaN preserved."""
    f = np.isfinite(arr)
    if f.sum() < 2:
        return np.full_like(arr, np.nan)
    m, s = arr[f].mean(), arr[f].std(ddof=1)
    if s < 1e-10:
        s = 1.0
    out = np.full_like(arr, np.nan)
    out[f] = (arr[f] - m) / s
    return out


def _zscore_by_group(arr, groups):
    """Within-group z-score of finite values. NaN preserved."""
    out = np.full_like(arr, np.nan)
    groups = np.asarray(groups)
    valid_group = pd.notna(groups)
    for g in pd.unique(groups[valid_group]):
        gm = valid_group & (groups == g)
        f = gm & np.isfinite(arr)
        if f.sum() < 2:
            continue
        m, s = arr[f].mean(), arr[f].std(ddof=1)
        if s < 1e-10:
            s = 1.0
        out[f] = (arr[f] - m) / s
    return out


def compute_v2_for_month(df, z_scope='global'):
    """
    Compute DFI v2 for one month of cell-level data.

    Parameters
    ----------
    df : DataFrame with columns from NEEDED_COLS, filtered to cells with EEZ.

    z_scope : {'global', 'eez'}
        'global' -> z-score residualized sensor log-rates across all observed
                    cells in the month (default, original behavior).
        'eez'    -> z-score residualized sensor log-rates within each EEZ
                    in the month (against other cells in that EEZ).

    Returns
    -------
    dict with keys:
        'dfi_v2'      : np.ndarray — combined index (z-score units)
        'z_sar'       : np.ndarray — SAR z-score (residualized)
        'z_viirs'     : np.ndarray — VIIRS z-score (residualized)
        'z_s2'        : np.ndarray — S2 z-score (residualized)
        'sar_rate_raw': np.ndarray — raw SAR rate (n_dark_fishing / n_scenes, no smoothing)
        'n_sensors'   : np.ndarray — count of sensors with data per cell
    """
    n = len(df)

    # --- Sensor rates (Bayesian smoothed: Beta(1,1) prior) ---
    ns = np.nan_to_num(df['n_scenes'].values)
    cv = np.nan_to_num(df['cvg_sum'].values)
    s2c = np.nan_to_num(df['s2_effective_cov'].values)
    has_sar = ns > 0
    has_viirs = cv > 0
    has_s2 = s2c > 0

    sar_rate = np.full(n, np.nan)
    viirs_rate = np.full(n, np.nan)
    s2_rate = np.full(n, np.nan)

    ndf = np.nan_to_num(df['n_detect_dark_fishing'].values)
    nds = np.nan_to_num(df['n_detect_sum'].values)
    s2d = np.nan_to_num(df['s2_detect_dark_vessel'].values)

    if has_sar.any():
        sar_rate[has_sar] = (ndf[has_sar] + 1) / (ns[has_sar] + 1)
    if has_viirs.any():
        viirs_rate[has_viirs] = (nds[has_viirs] + 1) / (cv[has_viirs] + 1)
    if has_s2.any():
        s2_rate[has_s2] = (s2d[has_s2] + 1) / (s2c[has_s2] + 1)

    # --- Log transform ---
    log_sar = np.where(has_sar, np.log(sar_rate), np.nan)
    log_viirs = np.where(has_viirs, np.log(viirs_rate), np.nan)
    log_s2 = np.where(has_s2, np.log(s2_rate), np.nan)

    # --- Residualize against shipping + shore ---
    sd_c = df['sd_commercial'].values.astype(float)
    sd_n = df['sd_nonfishing'].values.astype(float)
    sc = df['shore_band'].map(SHORE_MAP).fillna(0).values.astype(np.int8)

    r_sar = _residualize(log_sar, sd_c, sd_n, sc)
    r_viirs = _residualize(log_viirs, sd_c, sd_n, sc)
    r_s2 = _residualize(log_s2, sd_c, sd_n, sc)

    if z_scope == 'global':
        z_sar = _zscore(r_sar)
        z_viirs = _zscore(r_viirs)
        z_s2 = _zscore(r_s2)
    elif z_scope == 'eez':
        groups = df['eez_id'].values
        z_sar = _zscore_by_group(r_sar, groups)
        z_viirs = _zscore_by_group(r_viirs, groups)
        z_s2 = _zscore_by_group(r_s2, groups)
    else:
        raise ValueError(f"Unknown z_scope='{z_scope}'. Use 'global' or 'eez'.")

    # --- Fixed-weight combination ---
    ws = np.where(np.isfinite(z_sar), W_SAR, 0.0)
    wv = np.where(np.isfinite(z_viirs), W_VIIRS, 0.0)
    w2 = np.where(np.isfinite(z_s2), W_S2, 0.0)
    wt = ws + wv + w2
    dfi_v2 = np.where(
        wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
        np.nan
    )

    # --- Raw SAR rate (for backward compatibility / comparison) ---
    sar_raw = np.full(n, np.nan)
    if has_sar.any():
        sar_raw[has_sar] = ndf[has_sar] / ns[has_sar]

    # --- Sensor count ---
    n_sensors = has_sar.astype(np.int8) + has_viirs.astype(np.int8) + has_s2.astype(np.int8)

    return {
        'dfi_v2': dfi_v2,
        'z_sar': z_sar,
        'z_viirs': z_viirs,
        'z_s2': z_s2,
        'sar_rate_raw': sar_raw,
        'n_sensors': n_sensors,
    }


def build_eez_month_panel(index_dir='cell_indices_month', print_fn=print):
    """
    Stream through all monthly cell indices, compute V2, aggregate to EEZ-month.

    Returns DataFrame with columns:
        eez_id, year, month, yyyymm,
        dfi_v2_mean, dfi_v1_mean, sar_rate_mean,
        z_sar_mean, z_viirs_mean, z_s2_mean, n_cells
    """
    import os
    from time import time
    t0 = time()
    files = sorted(f for f in os.listdir(index_dir) if f.endswith('.parquet'))
    print_fn(f"Building EEZ-month panel from {len(files)} months...")

    parts = []
    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(index_dir, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].notna()].copy()
        if len(df) == 0:
            continue

        v = compute_v2_for_month(df, z_scope='global')
        v_eez = compute_v2_for_month(df, z_scope='eez')
        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])

        tmp = pd.DataFrame({
            'eez_id': df['eez_id'].values,
            'v2': v['dfi_v2'],
            'v2_eez': v_eez['dfi_v2'],
            'v1': df['dfi_combined'].values.astype(float),
            'sr': v['sar_rate_raw'],
            'zs': v['z_sar'],
            'zv': v['z_viirs'],
            'z2': v['z_s2'],
        })
        agg = tmp.groupby('eez_id', sort=False).agg(
            dfi_v2_mean=('v2', 'mean'),
            dfi_v2_eez_mean=('v2_eez', 'mean'),
            dfi_v1_mean=('v1', 'mean'),
            sar_rate_mean=('sr', 'mean'),
            z_sar_mean=('zs', 'mean'),
            z_viirs_mean=('zv', 'mean'),
            z_s2_mean=('z2', 'mean'),
            n_cells=('eez_id', 'size'),
        ).reset_index()
        agg['year'] = year
        agg['month'] = month
        agg['yyyymm'] = year * 100 + month
        parts.append(agg)
        del df, v, tmp, agg

        if (i + 1) % 20 == 0:
            print_fn(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    panel = pd.concat(parts, ignore_index=True)

    # EEZ-by-calendar-month anomaly z-score:
    # "How unusual is this month for this EEZ, relative to its own same-month history?"
    g = panel.groupby(['eez_id', 'month'])['dfi_v2_mean']
    mu = g.transform('mean')
    sd = g.transform('std')
    n = g.transform('count')
    panel['eez_month_hist_n'] = n.astype('int16')
    panel['eez_month_anom_z'] = np.where(
        (n >= 3) & np.isfinite(sd) & (sd > 1e-10),
        (panel['dfi_v2_mean'] - mu) / sd,
        np.nan
    )

    print_fn(f"Done: {panel.shape} ({panel['eez_id'].nunique()} EEZs, "
             f"{panel['yyyymm'].nunique()} months, {time()-t0:.0f}s)")
    return panel


if __name__ == '__main__':
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    index_dir = os.path.join(root, 'cell_indices_month')

    panel = build_eez_month_panel(index_dir)

    # Backward-compatible column aliases for downstream scripts
    # (rebuild_dfi_v2.py used dfi_v2_fixed_mean; v2_core uses dfi_v2_mean)
    panel['dfi_v2_fixed_mean'] = panel['dfi_v2_mean']
    panel['sar_rate_raw_mean'] = panel['sar_rate_mean']

    out_path = os.path.join(root, 'dfi_v2_eez_month.parquet')
    panel.to_parquet(out_path, index=False)
    print(f"Saved {out_path} ({panel.shape}, "
          f"{os.path.getsize(out_path) / 1e6:.1f} MB)", flush=True)

    # Also save sensor decomposition for price_channel.py
    sensor_cols = ['eez_id', 'year', 'month', 'yyyymm',
                   'dfi_v2_mean', 'z_sar_mean', 'z_viirs_mean', 'z_s2_mean',
                   'sar_rate_mean', 'n_cells']
    sensor_panel = panel[[c for c in sensor_cols if c in panel.columns]].copy()
    sensor_path = os.path.join(root, 'dfi_v2_sensor_eez_month.parquet')
    sensor_panel.to_parquet(sensor_path, index=False)
    print(f"Saved {sensor_path} ({sensor_panel.shape})", flush=True)
