#!/usr/bin/env python3
"""
Offshore primary specification — Displacement replication.

Uses cell_ais_dfi_merged.parquet filtered to cells >=100km from shore.
At these distances, vessels are industrial — no artisanal false positives.
All surge thresholds and z-scores are recomputed within the offshore subset.

Figures (7 total, saved to index_redux/figures/):
  s3r_fig1_lag_profile_offshore.png        — V2 cell-level displacement by lag
  s3r_fig2_threshold_robustness_offshore.png — p50 through p95
  s3r_fig3_cluster_aggregation_offshore.png  — cell vs 3x3 vs 5x5
  s3r_fig4_sensor_decomposition_offshore.png — SAR, VIIRS, S2 individual
  s3r_fig5_seasonality_robustness_offshore.png — 4 deseasonalization methods
  s3r_fig6_seven_margins_offshore.png      — all AIS outcomes decline
  s3r_fig7_v1_v2_comparison_offshore.png   — SAR raw vs V2 combined

Usage:
    python3 analysis/run_offshore_displacement.py
"""
import pandas as pd
import numpy as np
import os, gc, sys
from time import time
from scipy import stats as sps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, 'index_redux', 'figures')
INDEX_DIR = os.path.join(ROOT, 'cell_indices_month')

def pr(*a, **kw): print(*a, **kw, flush=True)


# =====================================================================
# Style constants
# =====================================================================

DPI = 300
FONT_TITLE = 18
FONT_LABEL = 15
FONT_TICK = 13
FONT_ANNOT = 12
COL_NEG = "#c0392b"
COL_POS = "#27ae60"
COL_NEUTRAL = "#95a5a6"
COL_SAR = "#c0392b"
COL_VIIRS = "#e67e22"
COL_S2 = "#3498db"
COL_DFI = "#2c3e50"
COL_CELL = "#e74c3c"
COL_3x3 = "#2980b9"
COL_5x5 = "#27ae60"


# =====================================================================
# Regression helpers
# =====================================================================

def ols(y, X):
    """OLS with OLS standard errors."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    r = yv - Xv @ beta
    sse = r @ r
    s2 = sse / (n - k)
    try:
        cov = s2 * np.linalg.inv(Xv.T @ Xv)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        return None
    t = beta / se
    ss = np.sum((yv - yv.mean()) ** 2)
    return {'beta': beta, 't': t, 'se': se, 'n': n, 'r2': 1 - sse / ss if ss > 0 else 0}


def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE."""
    valid = (np.all(np.isfinite(np.column_stack([y, X])), axis=1)
             & np.isfinite(clusters))
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    try:
        XtX_inv = np.linalg.inv(Xv.T @ Xv)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    uids = np.unique(cv)
    G = len(uids)
    meat = np.zeros((k, k))
    for g in uids:
        m = cv == g
        score = Xv[m].T @ e[m]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    se[se == 0] = np.inf
    sse = e @ e
    sst = np.sum((yv - yv.mean()) ** 2)
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n, 'G': G,
            'r2': 1 - sse / sst if sst > 0 else 0}


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


def ym_lag(ym, lag):
    """Compute yyyymm - lag months."""
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0:
        yr -= 1
        mo += 12
    return yr * 100 + mo


# =====================================================================
# Data loading — offshore cells only
# =====================================================================

def load_offshore_cells(min_months=24, min_cells=50):
    """
    Load cell_ais_dfi_merged.parquet, filter to >=100km from shore,
    recompute within-EEZ surge thresholds and AIS z-scores.
    """
    pr("Loading cell AIS+DFI merged data...")
    t0 = time()
    merged_path = os.path.join(ROOT, 'cell_ais_dfi_merged.parquet')
    df = pd.read_parquet(merged_path)
    pr(f"  Loaded: {df.shape[0]:,} rows ({time() - t0:.0f}s)")

    # Join shore distance
    pr("Joining shore distance...")
    dist = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_distance_to_shore.parquet'))
    # Match on cell_ll_lat, cell_ll_lon (float coords)
    dist['cell_ll_lat'] = (dist['cell_ll_lat'] * 10).round(0) / 10
    dist['cell_ll_lon'] = (dist['cell_ll_lon'] * 10).round(0) / 10
    df['cell_ll_lat'] = (df['cell_ll_lat'] * 10).round(0) / 10
    df['cell_ll_lon'] = (df['cell_ll_lon'] * 10).round(0) / 10
    dist = dist.drop_duplicates(subset=['cell_ll_lat', 'cell_ll_lon'])

    df = df.merge(dist, on=['cell_ll_lat', 'cell_ll_lon'], how='left')
    n_before = len(df)
    df = df[df['distance_to_shore_km'] >= 100].copy()
    pr(f"  Offshore filter: {n_before:,} -> {len(df):,} rows "
       f"({len(df) / n_before * 100:.1f}%)")

    # Filter EEZs with sufficient data
    eez_mos = df.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = df.groupby('eez_id').apply(
        lambda g: g[['i_lat', 'i_lon']].drop_duplicates().shape[0]
    )
    good = set(eez_mos[eez_mos >= min_months].index) & set(eez_cls[eez_cls >= min_cells].index)
    df = df[df['eez_id'].isin(good)].copy()
    pr(f"  After EEZ filter (>={min_months} months, >={min_cells} cells): "
       f"{len(df):,} rows, {len(good)} EEZs")

    # Recompute within-EEZ AIS z-scores
    pr("Recomputing AIS z-scores for offshore cells...")
    cell_stats = df.groupby(['i_lat', 'i_lon'])['ais_fishing_hours'].agg(['mean', 'std'])
    cell_stats.columns = ['ais_mean_off', 'ais_std_off']
    cell_stats['ais_std_off'] = cell_stats['ais_std_off'].replace(0, np.nan)
    df = df.merge(cell_stats, on=['i_lat', 'i_lon'], how='left')
    df['ais_z'] = (df['ais_fishing_hours'] - df['ais_mean_off']) / df['ais_std_off']

    # Deseasonalize AIS z-scores
    for ck, grp in df.groupby(['i_lat', 'i_lon']):
        for m in range(1, 13):
            mm = grp['month'] == m
            if mm.sum() > 0:
                idx = grp.index[mm]
                z_vals = df.loc[idx, 'ais_z']
                finite = z_vals[z_vals.notna()]
                if len(finite) > 0:
                    df.loc[idx, 'ais_z'] -= finite.mean()

    # First-differences
    df.sort_values(['i_lat', 'i_lon', 'yyyymm'], inplace=True)
    df['cell_key'] = df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64)
    df['d_ais_z'] = df.groupby('cell_key')['ais_z'].diff()
    df['d_ais_z_lag1'] = df.groupby('cell_key')['d_ais_z'].shift(1)

    # Recompute SAR surge (within-EEZ median of offshore cells)
    eez_sar_med = df.groupby('eez_id')['sar_rate'].median()
    df['surge'] = (df['sar_rate'] > df['eez_id'].map(eez_sar_med)).astype(float)
    df.loc[df['sar_rate'].isna(), 'surge'] = np.nan

    # Lagged surges
    for lag in range(1, 7):
        df[f'surge_lag{lag}'] = df.groupby('cell_key')['surge'].shift(lag)

    n_cells = df['cell_key'].nunique()
    n_eezs = df['eez_id'].nunique()
    pr(f"  Final offshore panel: {len(df):,} rows, {n_cells:,} cells, {n_eezs} EEZs")
    return df


def build_cell_dicts(df):
    """Convert DataFrame to cell-level dicts for fast regression."""
    pr("Building cell dicts...")
    t0 = time()
    cell_ais = {}
    cell_sar = {}  # sar_rate per cell for DFI-like analysis

    for ck, grp in df.groupby('cell_key'):
        grp = grp.sort_values('yyyymm')
        yms = grp['yyyymm'].values.astype(int)
        d_ais = grp['d_ais_z'].values
        mo = grp['month'].values.astype(int)
        eez = grp['eez_id'].iloc[0]

        fin = np.isfinite(d_ais)
        if fin.sum() < 6:
            continue

        cell_ais[int(ck)] = (yms, d_ais, mo, float(eez))

        # SAR rate per cell
        sr = grp['sar_rate'].values
        if np.isfinite(sr).sum() >= 6:
            cell_sar[int(ck)] = dict(zip(yms, sr))

    pr(f"  Cell dicts: {len(cell_ais):,} cells ({time() - t0:.0f}s)")
    return cell_ais, cell_sar


# =====================================================================
# Cell-level regression
# =====================================================================

def run_cell_regression_sar(cell_ais, cell_sar, lags, pct=50):
    """
    Cell-level displacement regression using SAR rate.
    Returns dict of {lag: ols_result}.
    """
    results = {}
    for lag_k in lags:
        accum_y, accum_xs, accum_xa = [], [], []
        for ck, ais_data in cell_ais.items():
            if ck not in cell_sar:
                continue
            ym_ais, d_ais_z, mo_ais, eez = ais_data
            sar_dict = cell_sar[ck]
            if len(sar_dict) < 6:
                continue

            vals = np.array(list(sar_dict.values()))
            fin = np.isfinite(vals)
            if fin.sum() < 6:
                continue
            thresh = np.nanpercentile(vals[fin], pct)
            surge_lookup = {ym: float(v > thresh) for ym, v in sar_dict.items()
                            if np.isfinite(v)}

            T = len(d_ais_z)
            for t in range(max(1, lag_k), T):
                yi = d_ais_z[t]
                lag_ym_val = ym_lag(int(ym_ais[t]), lag_k)
                sv = surge_lookup.get(lag_ym_val, np.nan)
                xa = d_ais_z[t - 1] if t > 0 else np.nan
                if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                    accum_y.append(yi)
                    accum_xs.append(sv)
                    accum_xa.append(xa)

        if len(accum_y) < 100:
            continue
        ya = np.array(accum_y); ya -= ya.mean()
        xsa = np.array(accum_xs); xsa -= xsa.mean()
        xaa = np.array(accum_xa); xaa -= xaa.mean()
        X = np.column_stack([xsa, xaa])
        results[lag_k] = ols(ya, X)
    return results


# =====================================================================
# Stream DFI V2 for offshore cells and run sensor decomposition
# =====================================================================

def stream_offshore_dfi(cell_keys_set):
    """
    Stream cell_indices_month/ and collect DFI V2 + per-sensor z-scores
    for offshore cells only (shore_band == '100km+').
    Returns: cell_dfi dict: cell_key -> list of (ym, v2, z_sar, z_viirs, z_s2, sar_raw)
    """
    pr("Streaming cell indices for offshore DFI V2...")
    t0 = time()
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    cell_keys_arr = np.array(list(cell_keys_set))
    cell_dfi = {}

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        # Filter to offshore cells
        df = df[df['shore_band'] == '100km+'].copy()
        if len(df) == 0:
            del df
            continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        ck = (df['i_lat'].values.astype(np.int64) * 10000
              + df['i_lon'].values.astype(np.int64))
        in_ais = np.isin(ck, cell_keys_arr)
        if in_ais.sum() == 0:
            del df
            continue

        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]
        v = compute_v2_for_month(df_sub)

        for j in range(len(ck_sub)):
            key = int(ck_sub[j])
            if key not in cell_keys_set:
                continue
            if key not in cell_dfi:
                cell_dfi[key] = []
            cell_dfi[key].append((
                ym,
                float(v['dfi_v2'][j]),
                float(v['z_sar'][j]),
                float(v['z_viirs'][j]),
                float(v['z_s2'][j]),
                float(v['sar_rate_raw'][j]),
            ))

        del df, df_sub
        if (i + 1) % 20 == 0:
            pr(f"  {i + 1}/{len(files)} ({time() - t0:.0f}s)")

    pr(f"  DFI collected: {len(cell_dfi):,} cells ({time() - t0:.0f}s)")
    return cell_dfi


def run_cell_regression_dfi(cell_ais, cell_dfi, variant_idx, lags, pct=50):
    """Cell-level displacement regression using DFI V2 or per-sensor z-scores."""
    results = {}
    for lag_k in lags:
        accum_y, accum_xs, accum_xa = [], [], []
        for ck, ais_data in cell_ais.items():
            if ck not in cell_dfi:
                continue
            ym_ais, d_ais_z, mo_ais, eez = ais_data
            records = sorted(cell_dfi[ck], key=lambda r: r[0])
            if len(records) < 6:
                continue

            dfi_yms = np.array([r[0] for r in records], dtype=int)
            dfi_vals = np.array([r[variant_idx] for r in records])
            fin = np.isfinite(dfi_vals)
            if fin.sum() < 6:
                continue
            thresh = np.nanpercentile(dfi_vals[fin], pct)
            surge = np.where(fin, (dfi_vals > thresh).astype(float), np.nan)
            lookup = dict(zip(dfi_yms, surge))

            T = len(d_ais_z)
            for t in range(max(1, lag_k), T):
                yi = d_ais_z[t]
                lag_ym_val = ym_lag(int(ym_ais[t]), lag_k)
                sv = lookup.get(lag_ym_val, np.nan)
                xa = d_ais_z[t - 1] if t > 0 else np.nan
                if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                    accum_y.append(yi)
                    accum_xs.append(sv)
                    accum_xa.append(xa)

        if len(accum_y) < 100:
            continue
        ya = np.array(accum_y); ya -= ya.mean()
        xsa = np.array(accum_xs); xsa -= xsa.mean()
        xaa = np.array(accum_xa); xaa -= xaa.mean()
        X = np.column_stack([xsa, xaa])
        results[lag_k] = ols(ya, X)
    return results


def run_cluster_regression(cell_ais, cell_dfi, radius, lag_k=2, pct=50):
    """Cluster-level displacement: average DFI V2 in neighborhood."""
    cell_coords = {ck: (ck // 10000, ck % 10000) for ck in cell_dfi}
    accum_y, accum_xs, accum_xa = [], [], []

    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi or ck not in cell_coords:
            continue
        i_lat, i_lon = cell_coords[ck]
        ym_ais, d_ais_z, mo_ais, eez = ais_data

        # Collect neighbor DFI records (V2 = index 1)
        neighbor_records = []
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                nk = (i_lat + di) * 10000 + (i_lon + dj)
                if nk in cell_dfi:
                    neighbor_records.extend(cell_dfi[nk])

        if len(neighbor_records) < 6:
            continue

        ym_to_vals = {}
        for rec in neighbor_records:
            v = rec[1]  # V2
            if np.isfinite(v):
                ym_to_vals.setdefault(rec[0], []).append(v)
        cluster = {ym: np.mean(vals) for ym, vals in ym_to_vals.items()}
        if len(cluster) < 6:
            continue

        cdfi = np.array(list(cluster.values()))
        thresh = np.percentile(cdfi, pct)
        csurge = {ym: float(v > thresh) for ym, v in cluster.items()}

        T = len(d_ais_z)
        for t in range(max(1, lag_k), T):
            yi = d_ais_z[t]
            sv = csurge.get(ym_lag(int(ym_ais[t]), lag_k), np.nan)
            xa = d_ais_z[t - 1] if t > 0 else np.nan
            if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                accum_y.append(yi)
                accum_xs.append(sv)
                accum_xa.append(xa)

    if len(accum_y) < 100:
        return None
    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xaa = np.array(accum_xa); xaa -= xaa.mean()
    return ols(ya, np.column_stack([xsa, xaa]))


# =====================================================================
# Seasonality robustness
# =====================================================================

def run_seasonality_methods(df_offshore):
    """Run lag-2 displacement under 4 deseasonalization methods."""
    pr("\n=== SEASONALITY ROBUSTNESS ===")
    results = []

    df = df_offshore.dropna(subset=['d_ais_z', 'surge_lag2', 'd_ais_z_lag1']).copy()
    if len(df) < 100:
        pr("  Too few observations for seasonality tests")
        return results

    # S1: Current method (AIS deseasonalized, surge raw) — default
    ya = df['d_ais_z'].values.copy(); ya -= ya.mean()
    xs = df['surge_lag2'].values.copy(); xs -= xs.mean()
    xa = df['d_ais_z_lag1'].values.copy(); xa -= xa.mean()
    X = np.column_stack([xs, xa])
    r = ols(ya, X)
    if r:
        results.append({'method': 'S1: AIS deseas\nonly', 'beta': r['beta'][0],
                        't': r['t'][0], 'se': r['se'][0], 'n': r['n']})
        pr(f"  S1: b={r['beta'][0]:+.5f} t={r['t'][0]:+.2f}{sig(r['t'][0])} n={r['n']:,}")

    # S2: Both-side deseasonalization
    df2 = df.copy()
    for ck, grp in df2.groupby('cell_key'):
        for m in range(1, 13):
            mm = grp['month'] == m
            if mm.sum() > 0:
                idx = grp.index[mm]
                surge_vals = df2.loc[idx, 'surge_lag2']
                finite = surge_vals[surge_vals.notna()]
                if len(finite) > 0:
                    df2.loc[idx, 'surge_lag2'] -= finite.mean()
    ya2 = df2['d_ais_z'].values.copy(); ya2 -= ya2.mean()
    xs2 = df2['surge_lag2'].values.copy(); xs2 -= xs2.mean()
    xa2 = df2['d_ais_z_lag1'].values.copy(); xa2 -= xa2.mean()
    r2 = ols(ya2, np.column_stack([xs2, xa2]))
    if r2:
        results.append({'method': 'S2: Both-side\ndeseas', 'beta': r2['beta'][0],
                        't': r2['t'][0], 'se': r2['se'][0], 'n': r2['n']})
        pr(f"  S2: b={r2['beta'][0]:+.5f} t={r2['t'][0]:+.2f}{sig(r2['t'][0])} n={r2['n']:,}")

    # S3: Month dummies in regression
    month_dummies = pd.get_dummies(df['month'], prefix='m', drop_first=True).values.astype(float)
    ya3 = df['d_ais_z'].values.copy(); ya3 -= ya3.mean()
    xs3 = df['surge_lag2'].values.copy(); xs3 -= xs3.mean()
    xa3 = df['d_ais_z_lag1'].values.copy(); xa3 -= xa3.mean()
    X3 = np.column_stack([xs3, xa3, month_dummies])
    r3 = ols(ya3, X3)
    if r3:
        results.append({'method': 'S3: Month\ndummies', 'beta': r3['beta'][0],
                        't': r3['t'][0], 'se': r3['se'][0], 'n': r3['n']})
        pr(f"  S3: b={r3['beta'][0]:+.5f} t={r3['t'][0]:+.2f}{sig(r3['t'][0])} n={r3['n']:,}")

    # S4: Year-over-year (12-month differences)
    df4 = df_offshore.copy()
    df4['ais_z_lag12'] = df4.groupby('cell_key')['ais_z'].shift(12)
    df4['d_ais_z_yoy'] = df4['ais_z'] - df4['ais_z_lag12']
    df4['d_ais_z_yoy_lag1'] = df4.groupby('cell_key')['d_ais_z_yoy'].shift(1)
    df4 = df4.dropna(subset=['d_ais_z_yoy', 'surge_lag2', 'd_ais_z_yoy_lag1'])
    if len(df4) >= 100:
        ya4 = df4['d_ais_z_yoy'].values.copy(); ya4 -= ya4.mean()
        xs4 = df4['surge_lag2'].values.copy(); xs4 -= xs4.mean()
        xa4 = df4['d_ais_z_yoy_lag1'].values.copy(); xa4 -= xa4.mean()
        r4 = ols(ya4, np.column_stack([xs4, xa4]))
        if r4:
            results.append({'method': 'S4: Year-over-\nyear', 'beta': r4['beta'][0],
                            't': r4['t'][0], 'se': r4['se'][0], 'n': r4['n']})
            pr(f"  S4: b={r4['beta'][0]:+.5f} t={r4['t'][0]:+.2f}{sig(r4['t'][0])} n={r4['n']:,}")

    return results


# =====================================================================
# Seven AIS margins (EEZ-month)
# =====================================================================

def run_seven_margins():
    """
    Seven AIS margins: EEZ-month level.
    Uses offshore V2 panel + AIS EEZ-month.
    """
    pr("\n=== SEVEN AIS MARGINS (EEZ-month) ===")
    ais_path = os.path.join(ROOT, 'ais_eez_month.parquet')
    v2_path = os.path.join(ROOT, 'dfi_v2_strong_offshore_eez_month.parquet')

    if not os.path.exists(ais_path) or not os.path.exists(v2_path):
        pr("  Missing AIS or V2 EEZ-month data")
        return []

    ais = pd.read_parquet(ais_path)
    v2 = pd.read_parquet(v2_path)

    ais['eez_id'] = ais['eez_id'].astype(int)
    v2['eez_id'] = v2['eez_id'].astype(int)
    merged = v2.merge(ais[['eez_id', 'year', 'month', 'ais_fishing_hours',
                           'ais_n_vessels', 'ais_n_cells_active', 'ais_n_days']],
                      on=['eez_id', 'year', 'month'], how='inner')
    merged.sort_values(['eez_id', 'year', 'month'], inplace=True)

    # Derived margins
    merged["hrs_per_vessel"] = (merged["ais_fishing_hours"]
                                 / merged["ais_n_vessels"].replace(0, np.nan))
    merged["hrs_per_cell"] = (merged["ais_fishing_hours"]
                               / merged["ais_n_cells_active"].replace(0, np.nan))
    merged["vessels_per_cell"] = (merged["ais_n_vessels"]
                                   / merged["ais_n_cells_active"].replace(0, np.nan))

    outcomes = [
        ("ais_fishing_hours", "Total fishing hours"),
        ("ais_n_vessels", "Number of vessels"),
        ("ais_n_cells_active", "Cells fished"),
        ("ais_n_days", "Active days"),
        ("hrs_per_vessel", "Hours / vessel"),
        ("hrs_per_cell", "Hours / cell"),
        ("vessels_per_cell", "Vessels / cell"),
    ]

    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in merged.columns
               else 'dfi_v2_mean')
    lag = 2
    results = []

    for outcome_col, outcome_label in outcomes:
        rows = []
        for eez_id, grp in merged.groupby("eez_id"):
            g = grp.sort_values(["year", "month"]).copy()
            if len(g) < 30:
                continue
            y_std = g[outcome_col].std()
            if y_std == 0 or pd.isna(y_std):
                continue
            g["y_z"] = (g[outcome_col] - g[outcome_col].mean()) / y_std
            v2_median = g[dfi_col].median()
            g["surge"] = (g[dfi_col] > v2_median).astype(float)
            g["d_y_z"] = g["y_z"].diff()
            g["surge_lag"] = g["surge"].shift(lag)
            g["d_y_z_lag1"] = g["d_y_z"].shift(1)
            rows.append(g)

        if not rows:
            continue
        panel = pd.concat(rows, ignore_index=True)
        df_reg = panel[["surge_lag", "d_y_z", "d_y_z_lag1", "eez_id"]].dropna()
        if len(df_reg) < 100:
            continue

        y = df_reg["d_y_z"].values
        x_surge = df_reg["surge_lag"].values
        x_lag = df_reg["d_y_z_lag1"].values

        eez_means = df_reg.groupby("eez_id").transform("mean")
        y_dm = y - eez_means["d_y_z"].values
        x_dm = x_surge - eez_means["surge_lag"].values
        z_dm = x_lag - eez_means["d_y_z_lag1"].values

        X = np.column_stack([x_dm, z_dm])
        if np.std(X[:, 0]) == 0:
            continue

        try:
            beta_vec = np.linalg.lstsq(X, y_dm, rcond=None)[0]
            resid = y_dm - X @ beta_vec
            n = len(y_dm)
            k = X.shape[1]
            mse = np.sum(resid ** 2) / (n - k)
            XtX_inv = np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(XtX_inv) * mse)
            t_stat = beta_vec[0] / se[0]
            results.append({"outcome": outcome_label, "beta": beta_vec[0],
                            "se": se[0], "t_stat": t_stat, "n": n})
            pr(f"  {outcome_label:25s}: b={beta_vec[0]:+.4f} "
               f"t={t_stat:+.2f}{sig(t_stat)} n={n:,}")
        except (np.linalg.LinAlgError, ValueError):
            continue

    return results


# =====================================================================
# Figures
# =====================================================================

def make_fig1_lag_profile(res_v2, res_sar, save_path):
    """Lag profile: V2 and SAR raw across lags."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for res, label, color, fmt in [
        (res_v2, 'V2 DFI (3-sensor)', COL_DFI, 'o-'),
        (res_sar, 'SAR rate raw', COL_SAR, 's--'),
    ]:
        if not res:
            continue
        lags = sorted(res.keys())
        betas = [res[l]['beta'][0] if res[l] else 0 for l in lags]
        ses = [res[l]['se'][0] if res[l] else 0 for l in lags]
        ax.errorbar(lags, betas, yerr=[1.96 * s for s in ses],
                    fmt=fmt, color=color, capsize=4, linewidth=2, markersize=8,
                    label=label)
        for l, b, s in zip(lags, betas, ses):
            if s > 0:
                t_val = b / s
                ax.annotate(f't={t_val:.1f}', (l, b),
                            textcoords="offset points", xytext=(10, 10),
                            fontsize=FONT_ANNOT, color=color)

    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('Lag (months)', fontsize=FONT_LABEL)
    ax.set_ylabel(r'$\beta$ (surge $\to$ $\Delta$ AIS_z)', fontsize=FONT_LABEL)
    ax.set_title('Displacement Lag Profile — Offshore (100km+)',
                 fontsize=FONT_TITLE, fontweight='bold')
    ax.legend(fontsize=FONT_ANNOT + 1)
    ax.grid(alpha=0.15)

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig2_threshold(threshold_results, save_path):
    """Threshold robustness: p50-p95."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    pcts = sorted(threshold_results.keys())
    betas = [threshold_results[p]['beta'][0] for p in pcts]
    ses = [threshold_results[p]['se'][0] for p in pcts]
    ts = [threshold_results[p]['t'][0] for p in pcts]

    # Panel A: Coefficients
    colors = [COL_NEG if abs(t) > 1.96 else COL_NEUTRAL for t in ts]
    ax1.bar(range(len(pcts)), betas, yerr=[1.96 * s for s in ses],
            color=colors, alpha=0.85, capsize=4, edgecolor="white", width=0.6)
    ax1.set_xticks(range(len(pcts)))
    ax1.set_xticklabels([f"p{p}" for p in pcts], fontsize=FONT_TICK)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_ylabel(r"$\beta$ (V2 surge lag 2 $\to$ $\Delta$AIS)", fontsize=FONT_LABEL)
    ax1.set_title("A. Coefficient by threshold", fontsize=FONT_TITLE, fontweight="bold")
    ax1.grid(alpha=0.15, axis="y")

    # Panel B: t-statistics
    ax2.plot(pcts, [abs(t) for t in ts], "o-", color=COL_DFI, lw=2, markersize=8)
    ax2.axhline(1.96, color="red", lw=0.8, ls="--", label="p < 0.05")
    ax2.axhline(2.58, color="orange", lw=0.8, ls=":", label="p < 0.01")
    for p, t in zip(pcts, ts):
        ax2.annotate(f"|t|={abs(t):.1f}", (p, abs(t)),
                     textcoords="offset points", xytext=(5, 8), fontsize=FONT_ANNOT)
    ax2.set_xlabel("Surge threshold (percentile)", fontsize=FONT_LABEL)
    ax2.set_ylabel("|t-statistic|", fontsize=FONT_LABEL)
    ax2.set_title("B. Monotonic strengthening", fontsize=FONT_TITLE, fontweight="bold")
    ax2.legend(fontsize=FONT_ANNOT)
    ax2.grid(alpha=0.15)

    fig.suptitle("Threshold Robustness — Offshore (100km+)",
                 fontsize=FONT_TITLE + 1, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig3_cluster(cluster_results, save_path):
    """Cluster aggregation: cell vs 3x3 vs 5x5."""
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(cluster_results.keys())
    betas = [cluster_results[l]['beta'][0] for l in labels]
    ses = [cluster_results[l]['se'][0] for l in labels]
    ts = [cluster_results[l]['t'][0] for l in labels]
    colors = [COL_CELL, COL_3x3, COL_5x5]

    ax.bar(range(len(labels)), betas, yerr=[1.96 * s for s in ses],
           color=colors[:len(labels)], alpha=0.85, capsize=5,
           edgecolor="white", width=0.5)
    ax.axhline(0, color="black", lw=0.8)
    for i, (b, se, t) in enumerate(zip(betas, ses, ts)):
        ax.text(i, b - 1.96 * se - 0.001, f"t={t:.1f}{sig(t)}",
                ha="center", va="top", fontsize=FONT_ANNOT + 1, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=FONT_TICK + 1)
    ax.set_ylabel("Peak beta (lag 2)", fontsize=FONT_LABEL)
    ax.set_title("Cluster Aggregation — Offshore (100km+)",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="y")

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig4_sensor(sensor_results, save_path):
    """Sensor decomposition forest plot."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = list(sensor_results.keys())
    betas = [sensor_results[l]['beta'][0] for l in labels]
    ses = [sensor_results[l]['se'][0] for l in labels]
    ts = [sensor_results[l]['t'][0] for l in labels]
    colors = [COL_DFI, COL_SAR, COL_VIIRS, COL_S2][:len(labels)]

    ax.barh(range(len(labels)), betas, xerr=[1.96 * s for s in ses],
            color=colors, alpha=0.85, capsize=4, edgecolor="white", height=0.5)
    ax.axvline(0, color="black", lw=0.8)
    for i, (b, se, t) in enumerate(zip(betas, ses, ts)):
        x_text = b - 1.96 * se - 0.001 if b < 0 else b + 1.96 * se + 0.001
        ax.text(x_text, i, f"b={b:.4f} (t={t:.2f}{sig(t)})",
                ha="right" if b < 0 else "left", va="center",
                fontsize=FONT_ANNOT, fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=FONT_TICK + 1)
    ax.set_xlabel(r"$\beta$ (sensor surge lag 2 $\to$ $\Delta$AIS)", fontsize=FONT_LABEL)
    ax.set_title("Sensor Decomposition — Offshore (100km+)",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="x")

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig5_seasonality(season_results, save_path):
    """Seasonality robustness: 4 methods."""
    if not season_results:
        pr("  No seasonality results to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

    for i, m in enumerate(season_results):
        ax.bar(i, m['beta'], yerr=1.96 * m['se'], color=colors[i % len(colors)],
               alpha=0.85, capsize=5, edgecolor="white", width=0.5)
        ax.text(i, m['beta'] - 1.96 * m['se'] - 0.002,
                f"t={m['t']:.1f}{sig(m['t'])}", ha="center", va="top",
                fontsize=FONT_ANNOT + 1, fontweight="bold")

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(season_results)))
    ax.set_xticklabels([m['method'] for m in season_results], fontsize=FONT_TICK)
    ax.set_ylabel(r"$\beta$ (V2 surge $\to$ $\Delta$AIS)", fontsize=FONT_LABEL)
    ax.set_title("Seasonality Robustness — Offshore (100km+)",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="y")

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig6_seven_margins(margin_results, save_path):
    """Seven AIS margins decline."""
    if not margin_results:
        pr("  No margin results to plot")
        return

    res_df = pd.DataFrame(margin_results)
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = range(len(res_df))
    colors = [COL_NEG if abs(row["t_stat"]) > 1.96 and row["beta"] < 0 else COL_NEUTRAL
              for _, row in res_df.iterrows()]

    ax.barh(y_pos, res_df["beta"], xerr=1.96 * res_df["se"],
            color=colors, alpha=0.85, capsize=4, edgecolor="white", height=0.6)
    ax.axvline(0, color="black", lw=0.8)
    for i, (_, row) in enumerate(res_df.iterrows()):
        stars = sig(row["t_stat"])
        x_text = row["beta"] - 1.96 * row["se"] - 0.005
        ax.text(x_text, i, f"b={row['beta']:.3f} (t={row['t_stat']:.1f}){stars}",
                ha="right", va="center", fontsize=FONT_ANNOT, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(res_df["outcome"], fontsize=FONT_TICK + 1)
    ax.set_xlabel(r"$\beta$ (V2 DFI surge lag 2 $\to$ $\Delta$outcome)", fontsize=FONT_LABEL)
    ax.set_title("All Seven Margins Decline — Offshore (100km+)",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="x")

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig7_v1_v2(res_v2, res_sar, save_path):
    """V1 (SAR raw) vs V2 comparison."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for res, label, color, fmt in [
        (res_v2, 'V2 DFI (3-sensor resid)', COL_DFI, 'o-'),
        (res_sar, 'SAR rate raw', COL_SAR, 's--'),
    ]:
        if not res:
            continue
        lags = sorted(res.keys())
        betas = [res[l]['beta'][0] if res[l] else 0 for l in lags]
        ses = [res[l]['se'][0] if res[l] else 0 for l in lags]
        ax.errorbar(lags, betas, yerr=[1.96 * s for s in ses], fmt=fmt,
                    color=color, lw=2.5, markersize=8, capsize=4, label=label)

    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Lag (months)", fontsize=FONT_LABEL)
    ax.set_ylabel(r"$\beta$ on $\Delta$AIS (z-scored)", fontsize=FONT_LABEL)
    ax.set_title("V2 DFI vs SAR Raw — Offshore (100km+)",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(range(1, 6))
    ax.legend(fontsize=FONT_ANNOT + 1)
    ax.grid(alpha=0.15)

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# =====================================================================
# Main
# =====================================================================

def main():
    t_start = time()
    os.makedirs(FIG_DIR, exist_ok=True)

    pr("=" * 70)
    pr("OFFSHORE DISPLACEMENT — Strong-Sensor + 100km+")
    pr("=" * 70)

    # ---- Load offshore cells ----
    df_offshore = load_offshore_cells(min_months=24, min_cells=50)
    cell_ais, cell_sar = build_cell_dicts(df_offshore)

    # Variant indices: (ym, v2, z_sar, z_viirs, z_s2, sar_raw)
    V2_IDX, SAR_IDX, VIIRS_IDX, S2_IDX, SARRAW_IDX = 1, 2, 3, 4, 5

    # ---- 1. Lag profile (SAR-based, from cached merged data) ----
    pr("\n=== 1. LAG PROFILE (SAR-based) ===")
    lags = [1, 2, 3, 4, 5]
    res_sar = run_cell_regression_sar(cell_ais, cell_sar, lags, pct=50)

    pr(f"\n{'Variant':25s}  {'Lag':>3s}  {'b':>9s}  {'t':>9s}  {'n':>12s}")
    pr("-" * 65)
    for lag in lags:
        if lag in res_sar and res_sar[lag]:
            r = res_sar[lag]
            pr(f"{'SAR rate raw':25s}  {lag:3d}  {r['beta'][0]:+9.5f}  "
               f"{r['t'][0]:+9.2f}{sig(r['t'][0]):3s}  {r['n']:12,}")

    # ---- Stream DFI V2 for offshore cells ----
    cell_keys_set = set(cell_ais.keys())
    cell_dfi = stream_offshore_dfi(cell_keys_set)

    # ---- 1b. Lag profile (V2-based) ----
    pr("\n=== 1b. LAG PROFILE (V2-based) ===")
    res_v2 = run_cell_regression_dfi(cell_ais, cell_dfi, V2_IDX, lags, pct=50)
    for lag in lags:
        if lag in res_v2 and res_v2[lag]:
            r = res_v2[lag]
            pr(f"{'V2 DFI':25s}  {lag:3d}  {r['beta'][0]:+9.5f}  "
               f"{r['t'][0]:+9.2f}{sig(r['t'][0]):3s}  {r['n']:12,}")

    make_fig1_lag_profile(res_v2, res_sar,
                          os.path.join(FIG_DIR, 's3r_fig1_lag_profile_offshore.png'))

    # ---- 2. Threshold robustness (V2, lag 2) ----
    pr("\n=== 2. THRESHOLD ROBUSTNESS (V2, lag 2) ===")
    threshold_results = {}
    for pct in [50, 60, 67, 75, 80, 90, 95]:
        r = run_cell_regression_dfi(cell_ais, cell_dfi, V2_IDX, [2], pct=pct)
        if 2 in r and r[2]:
            threshold_results[pct] = r[2]
            pr(f"  p{pct:2d}: b={r[2]['beta'][0]:+.5f} "
               f"t={r[2]['t'][0]:+.2f}{sig(r[2]['t'][0]):3s} n={r[2]['n']:,}")

    if threshold_results:
        make_fig2_threshold(threshold_results,
                            os.path.join(FIG_DIR, 's3r_fig2_threshold_robustness_offshore.png'))

    # ---- 3. Cluster analysis (V2, lag 2) ----
    pr("\n=== 3. CLUSTER ANALYSIS (V2, lag 2) ===")
    cluster_results = {}

    # Cell-level (already computed)
    if 2 in res_v2 and res_v2[2]:
        cluster_results['Cell (0.1 deg)'] = res_v2[2]
        pr(f"  Cell: b={res_v2[2]['beta'][0]:+.5f} "
           f"t={res_v2[2]['t'][0]:+.2f}{sig(res_v2[2]['t'][0])}")

    for name, radius in [('3x3 (0.3 deg)', 1), ('5x5 (0.5 deg)', 2)]:
        r = run_cluster_regression(cell_ais, cell_dfi, radius, lag_k=2, pct=50)
        if r:
            cluster_results[name] = r
            pr(f"  {name}: b={r['beta'][0]:+.5f} "
               f"t={r['t'][0]:+.2f}{sig(r['t'][0])}")

    if len(cluster_results) >= 2:
        make_fig3_cluster(cluster_results,
                          os.path.join(FIG_DIR, 's3r_fig3_cluster_aggregation_offshore.png'))

    # ---- 4. Sensor decomposition (lag 2) ----
    pr("\n=== 4. SENSOR DECOMPOSITION (lag 2) ===")
    sensor_results = {}
    for name, idx in [('V2 Combined', V2_IDX), ('SAR only', SAR_IDX),
                       ('VIIRS only', VIIRS_IDX), ('S2 only', S2_IDX)]:
        r = run_cell_regression_dfi(cell_ais, cell_dfi, idx, [2], pct=50)
        if 2 in r and r[2]:
            sensor_results[name] = r[2]
            pr(f"  {name:15s}: b={r[2]['beta'][0]:+.5f} "
               f"t={r[2]['t'][0]:+.2f}{sig(r[2]['t'][0])}")

    if len(sensor_results) >= 2:
        make_fig4_sensor(sensor_results,
                         os.path.join(FIG_DIR, 's3r_fig4_sensor_decomposition_offshore.png'))

    # ---- 5. Seasonality robustness ----
    season_results = run_seasonality_methods(df_offshore)
    if season_results:
        make_fig5_seasonality(season_results,
                              os.path.join(FIG_DIR, 's3r_fig5_seasonality_robustness_offshore.png'))

    # ---- 6. Seven AIS margins ----
    margin_results = run_seven_margins()
    if margin_results:
        make_fig6_seven_margins(margin_results,
                                os.path.join(FIG_DIR, 's3r_fig6_seven_margins_offshore.png'))

    # ---- 7. V1 vs V2 comparison ----
    pr("\n=== 7. V1 vs V2 COMPARISON ===")
    make_fig7_v1_v2(res_v2, res_sar,
                    os.path.join(FIG_DIR, 's3r_fig7_v1_v2_comparison_offshore.png'))

    # ---- Summary ----
    pr("\n" + "=" * 70)
    pr("OFFSHORE DISPLACEMENT SUMMARY")
    pr("=" * 70)

    if 2 in res_v2 and res_v2[2]:
        r = res_v2[2]
        pr(f"Cell-level V2 (lag 2): b={r['beta'][0]:+.5f} "
           f"t={r['t'][0]:+.2f}{sig(r['t'][0])} n={r['n']:,}")
    if 2 in res_sar and res_sar[2]:
        r = res_sar[2]
        pr(f"Cell-level SAR (lag 2): b={r['beta'][0]:+.5f} "
           f"t={r['t'][0]:+.2f}{sig(r['t'][0])} n={r['n']:,}")
    if '5x5 (0.5 deg)' in cluster_results:
        r = cluster_results['5x5 (0.5 deg)']
        pr(f"5x5 cluster (lag 2): b={r['beta'][0]:+.5f} "
           f"t={r['t'][0]:+.2f}{sig(r['t'][0])} n={r['n']:,}")
    if threshold_results:
        p50 = threshold_results.get(50, {})
        p90 = threshold_results.get(90, {})
        if p50 and p90:
            pr(f"Threshold: p50 t={p50['t'][0]:+.1f} -> p90 t={p90['t'][0]:+.1f}")

    pr(f"\nTotal time: {time() - t_start:.0f}s")
    pr(f"Figures saved to: {FIG_DIR}/")


if __name__ == '__main__':
    main()
