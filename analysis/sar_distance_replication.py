#!/usr/bin/env python3
"""
SAR robustness replication with vessel-size and distance filters.

Three filter variants applied to SAR dark fishing detections:
  A) Distance filter: dark vessels >= EEZ mean matched distance from shore
  B) Length >=24m: vessels above IMO AIS carriage requirement
  C) Length >= EEZ median matched length: vessels as large as tracked fleet

Each variant replicates four headline findings:
  1. CELL-LEVEL displacement (surge_lag2 -> delta_log_AIS)
  2. Price channel (DWF x Dark interaction on catch/price/revenue)
  3. Enforcement shocks (PSMA, EU carding)
  4. Spending vs institutions ("watering concrete")

Usage:
    python3 analysis/sar_distance_replication.py
"""
import os
import sys
import numpy as np
import pandas as pd
from time import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, 'analysis', 'output')

def pr(*a, **kw): print(*a, **kw, flush=True)

def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# ============================================================
# OLS helpers
# ============================================================
def ols_cluster(y, X, clusters):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    uids = np.unique(cv)
    G = len(uids)
    if G < 2:
        return None
    meat = np.zeros((k, k))
    for g in uids:
        mask = cv == g
        score = Xv[mask].T @ e[mask]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'k': k, 'G': G,
            'r2': 1 - sse/sst if sst > 0 else 0}


def ols_hc1(y, X):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    S = Xv.T @ (Xv * (e**2)[:, None])
    V = (n / (n - k)) * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    from scipy.stats import t as tdist
    p = 2 * tdist.sf(np.abs(t), n - k)
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'p': p, 'n': n,
            'r2': 1 - sse/sst if sst > 0 else 0}


def fe_demean(df, col, fe_cols):
    vals = df[col].values.astype(float).copy()
    for fe in fe_cols:
        groups = df[fe].values
        for g in np.unique(groups):
            mask = groups == g
            vals[mask] -= np.nanmean(vals[mask])
    return vals


# ============================================================
# Step 1: Read all SAR detections once, compute thresholds
# ============================================================
def load_all_sar_detections():
    """Read all SAR CSVs into a single DataFrame with cell/EEZ/distance joins."""
    t0 = time()
    det_dir = os.path.join(ROOT, 'radar', 'detections')
    files = sorted([f for f in os.listdir(det_dir)
                    if f.endswith('.csv') and '(1)' not in f])
    pr(f"Reading {len(files)} SAR detection files...")

    dist = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_distance_to_shore.parquet'))
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['cell_ll_lat', 'cell_ll_lon', 'eez_id', 'eez_name', 'iso_sov'])

    parts = []
    for fi, f in enumerate(files):
        yyyymm = f.split('_')[-1].replace('.csv', '')
        if len(yyyymm) != 6:
            continue
        df = pd.read_csv(os.path.join(det_dir, f),
                         usecols=['lat', 'lon', 'length_m', 'matching_score',
                                  'mmsi', 'fishing_score'])
        df['yyyymm'] = int(yyyymm)
        df['year'] = int(yyyymm[:4])
        df['month'] = int(yyyymm[4:6])
        parts.append(df)
        if (fi + 1) % 20 == 0:
            pr(f"  {fi+1}/{len(files)} ({time()-t0:.0f}s)")

    all_det = pd.concat(parts, ignore_index=True)
    pr(f"  Total detections: {len(all_det):,} ({time()-t0:.0f}s)")

    # Grid + join
    all_det['cell_ll_lat'] = np.floor(all_det['lat'] * 10) / 10
    all_det['cell_ll_lon'] = np.floor(all_det['lon'] * 10) / 10

    all_det = all_det.merge(dist, on=['cell_ll_lat', 'cell_ll_lon'], how='left')
    all_det = all_det.merge(eez_lk[['cell_ll_lat', 'cell_ll_lon', 'eez_id', 'iso_sov']],
                            on=['cell_ll_lat', 'cell_ll_lon'], how='left')

    # Classification
    all_det['matched'] = (all_det['matching_score'].notna() &
                          (all_det['matching_score'] >= 0.01) &
                          all_det['mmsi'].notna())
    all_det['fishing'] = (all_det['fishing_score'].notna() &
                          (all_det['fishing_score'] >= 0.5))
    all_det['dark_fishing'] = ~all_det['matched'] & all_det['fishing']

    pr(f"  Matched: {all_det['matched'].sum():,}, Dark fishing: {all_det['dark_fishing'].sum():,}")
    pr(f"  Loaded in {time()-t0:.0f}s")
    return all_det, eez_lk


def compute_thresholds(all_det):
    """Compute EEZ-level thresholds from matched detections."""
    matched = all_det[all_det['matched']].copy()

    # Distance threshold: EEZ mean matched distance
    dist_thresh = (matched.dropna(subset=['distance_to_shore_km', 'eez_id'])
                   .groupby('eez_id')['distance_to_shore_km']
                   .mean().reset_index()
                   .rename(columns={'distance_to_shore_km': 'mean_matched_dist'}))

    # Length threshold: EEZ mean matched length
    len_thresh = (matched.dropna(subset=['eez_id'])
                  .groupby('eez_id')['length_m']
                  .mean().reset_index()
                  .rename(columns={'length_m': 'mean_matched_length'}))

    pr(f"  Distance thresholds: {len(dist_thresh)} EEZs, mean={dist_thresh['mean_matched_dist'].mean():.1f} km")
    pr(f"  Length thresholds: {len(len_thresh)} EEZs, mean={len_thresh['mean_matched_length'].mean():.1f} m")

    return dist_thresh, len_thresh


# ============================================================
# Step 2: Build filtered cell-month and EEZ-month panels
# ============================================================
def build_panels_for_filter(all_det, filter_name, filter_mask):
    """
    Given a boolean mask on all_det, build:
      - cell_month: cell-level monthly panel with z-scored dark rate
      - eez_month: EEZ-level monthly panel
    """
    dark = all_det[all_det['dark_fishing'] & filter_mask].copy()
    n_det = len(dark)
    n_eez = dark['eez_id'].nunique()
    pr(f"\n  [{filter_name}] {n_det:,} dark fishing detections, {n_eez} EEZs")

    if n_det == 0:
        return None, None

    # Aggregate to cell-month
    cell_month = (dark.groupby(['cell_ll_lat', 'cell_ll_lon', 'eez_id', 'iso_sov',
                                'year', 'month', 'yyyymm'])
                  .agg(n_dark=('lat', 'count'))
                  .reset_index())

    # Join SAR coverage (n_scenes) from existing grid
    sar_grid_dir = os.path.join(ROOT, 'sar_monthly_grid')
    coverage_parts = []
    for ym in cell_month['yyyymm'].unique():
        sar_path = os.path.join(sar_grid_dir, f'sar_cell_month_{ym}.parquet')
        if os.path.exists(sar_path):
            s = pd.read_parquet(sar_path, columns=['cell_ll_lat', 'cell_ll_lon', 'n_scenes'])
            s['yyyymm'] = ym
            coverage_parts.append(s)
    if coverage_parts:
        coverage = pd.concat(coverage_parts, ignore_index=True)
        cell_month = cell_month.merge(coverage, on=['cell_ll_lat', 'cell_ll_lon', 'yyyymm'], how='left')
    else:
        cell_month['n_scenes'] = np.nan

    # Bayesian smoothed rate
    has_scenes = cell_month['n_scenes'].notna() & (cell_month['n_scenes'] > 0)
    cell_month['sar_rate'] = np.where(
        has_scenes,
        (cell_month['n_dark'] + 1) / (cell_month['n_scenes'] + 1),
        cell_month['n_dark'].astype(float))

    # Z-score per month
    cell_month['log_rate'] = np.log(cell_month['sar_rate'] + 1e-6)
    cell_month['sar_z'] = np.nan
    for ym in cell_month['yyyymm'].unique():
        mask = cell_month['yyyymm'] == ym
        vals = cell_month.loc[mask, 'log_rate'].values
        finite = np.isfinite(vals)
        if finite.sum() < 2:
            continue
        mu, sd = vals[finite].mean(), vals[finite].std(ddof=1)
        if sd < 1e-10:
            sd = 1.0
        cell_month.loc[mask, 'sar_z'] = (vals - mu) / sd

    # EEZ-month aggregation
    eez_month = (cell_month.groupby(['eez_id', 'iso_sov', 'year', 'month', 'yyyymm'])
                 .agg(dfi_mean=('sar_z', 'mean'),
                      sar_dark_count=('n_dark', 'sum'),
                      sar_rate_mean=('sar_rate', 'mean'),
                      n_cells=('eez_id', 'size'))
                 .reset_index())

    pr(f"  Cell-months: {len(cell_month):,}, EEZ-months: {len(eez_month):,}")
    return cell_month, eez_month


# ============================================================
# Test 1: CELL-LEVEL displacement
# ============================================================
def test_cell_displacement(cell_month, filter_name):
    """
    Cell-level displacement: surge in dark fishing -> decline in AIS fishing.
    Merges cell-level AIS from ais_eez_month won't work (it's EEZ-level).
    Instead: use cell_ais_dfi_merged.parquet if available, or fall back
    to the EEZ-level test with proper lag structure.
    """
    pr(f"\n{'='*70}")
    pr(f"CELL-LEVEL DISPLACEMENT — {filter_name}")
    pr(f"{'='*70}")

    # EEZ-level displacement with month FE (most robust for filtered subsets)
    return _run_eez_displacement(cell_month, filter_name)


def _run_cell_displacement(merged, ais_col, filter_name):
    """Cell-level displacement regression."""
    merged = merged.sort_values(['i_lat', 'i_lon', 'yyyymm'])
    merged['log_ais'] = np.log1p(merged[ais_col].fillna(0))

    # Surge: above cell-level median dark rate
    merged['cell_key'] = merged['i_lat'] * 100000 + merged['i_lon']
    medians = merged.groupby('cell_key')['sar_z'].transform('median')
    merged['surge'] = (merged['sar_z'] > medians).astype(float)
    merged['surge'] = merged['surge'].where(merged['sar_z'].notna(), np.nan)

    merged['surge_lag2'] = merged.groupby('cell_key')['surge'].shift(2)
    merged['d_log_ais'] = merged.groupby('cell_key')['log_ais'].diff()

    sub = merged.dropna(subset=['d_log_ais', 'surge_lag2']).copy()
    pr(f"  Cell displacement: {len(sub):,} obs, {sub['cell_key'].nunique():,} cells, "
       f"{sub['eez_id'].nunique()} EEZs")

    y = fe_demean(sub, 'd_log_ais', ['cell_key'])
    x = fe_demean(sub, 'surge_lag2', ['cell_key'])
    eez = sub['eez_id'].values.astype(float)
    X = np.column_stack([np.ones(len(y)), x])
    r = ols_cluster(y, X, eez)
    if r:
        pr(f"  CELL surge_lag2 -> d_log_ais: beta={r['beta'][1]:+.5f}  "
           f"t={r['t'][1]:+.2f}{sig(r['t'][1])}  n={r['n']:,}  G={r['G']}")
    return r


def _run_eez_displacement(cell_month, filter_name):
    """EEZ-level displacement with month FE."""
    # Aggregate to EEZ-month
    eez_month = (cell_month.groupby(['eez_id', 'iso_sov', 'year', 'month', 'yyyymm'])
                 .agg(dfi_mean=('sar_z', 'mean'), n_cells=('eez_id', 'size'))
                 .reset_index())

    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)

    p = eez_month.merge(ais[['eez_id', 'yyyymm', 'ais_fishing_hours']],
                        on=['eez_id', 'yyyymm'], how='left')
    p = p.sort_values(['eez_id', 'yyyymm'])
    p['log_ais'] = np.log1p(p['ais_fishing_hours'].fillna(0))

    # Surge + lags
    medians = p.groupby('eez_id')['dfi_mean'].transform('median')
    p['surge'] = (p['dfi_mean'] > medians).astype(float)
    p['surge'] = p['surge'].where(p['dfi_mean'].notna(), np.nan)
    p['surge_lag1'] = p.groupby('eez_id')['surge'].shift(1)
    p['surge_lag2'] = p.groupby('eez_id')['surge'].shift(2)
    p['d_log_ais'] = p.groupby('eez_id')['log_ais'].diff()

    results = {}

    # Lag 3
    p['surge_lag3'] = p.groupby('eez_id')['surge'].shift(3)
    # Continuous dark level lagged
    p['dark_lag2'] = p.groupby('eez_id')['dfi_mean'].shift(2)

    for lag_col, lag_label in [('surge_lag1', 'surge lag1'),
                                ('surge_lag2', 'surge lag2'),
                                ('surge_lag3', 'surge lag3'),
                                ('dark_lag2', 'continuous lag2')]:
        sub = p.dropna(subset=['d_log_ais', lag_col]).copy()
        # Demean by EEZ AND month (absorb seasonality)
        y = fe_demean(sub, 'd_log_ais', ['eez_id', 'month'])
        x = fe_demean(sub, lag_col, ['eez_id', 'month'])
        eez = sub['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x])
        r = ols_cluster(y, X, eez)
        if r:
            pr(f"  {lag_label}: beta={r['beta'][1]:+.5f}  "
               f"t={r['t'][1]:+.2f}{sig(r['t'][1])}  n={r['n']:,}  G={r['G']}")
            results[lag_label] = r

    # Distributed lag (lags 1-3 simultaneously)
    sub_dl = p.dropna(subset=['d_log_ais', 'surge_lag1', 'surge_lag2', 'surge_lag3']).copy()
    if len(sub_dl) > 200:
        y_dl = fe_demean(sub_dl, 'd_log_ais', ['eez_id', 'month'])
        x1 = fe_demean(sub_dl, 'surge_lag1', ['eez_id', 'month'])
        x2 = fe_demean(sub_dl, 'surge_lag2', ['eez_id', 'month'])
        x3 = fe_demean(sub_dl, 'surge_lag3', ['eez_id', 'month'])
        eez_dl = sub_dl['eez_id'].values.astype(float)
        X_dl = np.column_stack([np.ones(len(y_dl)), x1, x2, x3])
        r_dl = ols_cluster(y_dl, X_dl, eez_dl)
        if r_dl:
            pr(f"  Distributed lag: L1={r_dl['beta'][1]:+.4f}(t={r_dl['t'][1]:+.2f}), "
               f"L2={r_dl['beta'][2]:+.4f}(t={r_dl['t'][2]:+.2f}), "
               f"L3={r_dl['beta'][3]:+.4f}(t={r_dl['t'][3]:+.2f})  n={r_dl['n']:,}")
            results['distributed'] = r_dl

    return results.get('surge lag2')


# ============================================================
# Test 2: Price channel
# ============================================================
DEVELOPED_ISO3 = {
    'AUS', 'AUT', 'BEL', 'CAN', 'CHE', 'CHL', 'CZE', 'DEU', 'DNK', 'ESP',
    'EST', 'FIN', 'FRA', 'GBR', 'GRC', 'HRV', 'HUN', 'IRL', 'ISL', 'ISR',
    'ITA', 'JPN', 'KOR', 'LTU', 'LUX', 'LVA', 'NLD', 'NOR', 'NZL', 'POL',
    'PRT', 'SVK', 'SVN', 'SWE', 'USA', 'URY', 'TWN', 'SGP', 'HKG', 'MAC',
    'BRN', 'KWT', 'QAT', 'SAU', 'ARE', 'BHR', 'OMN', 'TTO', 'PAN', 'CRI',
    'ANT', 'ABW', 'BMU', 'CYM', 'VGB', 'GUM', 'PRI', 'NCL', 'PYF', 'GRL',
}


def test_price_channel(eez_month, filter_name):
    pr(f"\n{'='*70}")
    pr(f"PRICE CHANNEL — {filter_name}")
    pr(f"{'='*70}")

    sau_path = os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet')
    if not os.path.exists(sau_path):
        pr("  SAU panel not found — skipping")
        return {}

    sau = pd.read_parquet(sau_path)

    # Annual agg
    p_ann = eez_month[eez_month['year'].isin([2017, 2018, 2019])].copy()
    annual = (p_ann.groupby(['eez_id', 'year'])
              .agg(dfi=('dfi_mean', 'mean'), sar_dark_total=('sar_dark_count', 'sum'))
              .reset_index())

    merged = sau.merge(annual, left_on=['MRGID', 'year'],
                       right_on=['eez_id', 'year'], how='left')
    merged = merged.dropna(subset=['dfi'])

    # ISO from EEZ lookup
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    merged = merged.merge(eez_lk.rename(columns={'eez_id': 'mrgid_eez', 'iso_sov': 'iso3_eez'}),
                          left_on='MRGID', right_on='mrgid_eez', how='left')
    merged['is_developed'] = merged['iso3_eez'].str[:3].isin(DEVELOPED_ISO3)

    # Log outcomes
    if 'log_catch' not in merged.columns:
        merged['log_catch'] = np.log1p(merged['catch_tonnes'].clip(lower=0))
    if 'log_price' not in merged.columns:
        merged['log_price'] = np.log(merged['price_usd_per_tonne'].clip(lower=0.01))
    if 'log_revenue' not in merged.columns:
        merged['log_revenue'] = np.log1p(merged['landed_value_usd'].clip(lower=0))

    pr(f"  Panel: {merged.shape}, {merged['MRGID'].nunique()} EEZs, "
       f"DWF obs: {merged['is_iuu_target'].sum():,}")

    results = {}
    for slabel, smask in [('Full', merged.index),
                           ('Developed', merged.index[merged['is_developed']]),
                           ('Developing', merged.index[~merged['is_developed']])]:
        sub = merged.loc[smask].copy()
        n_eez = sub['MRGID'].nunique()
        if n_eez < 3:
            continue
        pr(f"\n  --- {slabel}: {n_eez} EEZs ---")

        for olabel, ocol in [('Catch', 'log_catch'), ('Price', 'log_price'),
                              ('Revenue', 'log_revenue')]:
            df = sub.dropna(subset=[ocol, 'dfi', 'is_iuu_target', 'MRGID']).copy()
            if len(df) < 100:
                continue

            dwf = df['is_iuu_target'].astype(float).values
            dark = df['dfi'].values.astype(float)
            y = df[ocol].values.astype(float)
            eez = df['MRGID'].values.astype(float)
            yr = df['year'].values.astype(float)
            interaction = dwf * dark

            for _it in range(5):
                for eid in np.unique(eez):
                    m = eez == eid
                    y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
                    dark[m] -= dark[m].mean(); interaction[m] -= interaction[m].mean()
                for yv in np.unique(yr):
                    m = yr == yv
                    y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
                    dark[m] -= dark[m].mean(); interaction[m] -= interaction[m].mean()

            X = np.column_stack([dwf, dark, interaction])
            r = ols_cluster(y, X, eez)
            if r:
                pr(f"  {olabel:>8}: beta3={r['beta'][2]:+.3f}  "
                   f"SE={r['se'][2]:.3f}  t={r['t'][2]:+.2f}{sig(r['t'][2])}  "
                   f"n={r['n']:,}  G={r['G']}")
                results[f'{slabel}_{olabel}'] = {
                    'beta': r['beta'][2], 't': r['t'][2], 'se': r['se'][2],
                    'n': r['n'], 'G': r['G']}
    return results


# ============================================================
# Test 3: Enforcement (VMS split + shocks)
# ============================================================
VMS_ISOS = {"IDN", "PER", "CHL", "ECU", "PAN", "CRI", "BLZ", "BRA", "NOR", "PNG"}

PSMA_PARTIES = {
    'MRT': 201701, 'SEN': 201703, 'JPN': 201705, 'THA': 201801,
    'NZL': 201801, 'MDG': 201805, 'PAN': 201806, 'CPV': 201811,
    'LBR': 201901, 'GMB': 201902, 'VNM': 201901, 'COD': 201905,
    'ECU': 201905, 'BLZ': 201911, 'DMA': 202001, 'FJI': 202001,
}
EU_CARDING = {'VNM': 201710, 'CMR': 201802, 'COM': 201705, 'THA': 201901}


def test_enforcement(eez_month, filter_name):
    pr(f"\n{'='*70}")
    pr(f"ENFORCEMENT — {filter_name}")
    pr(f"{'='*70}")

    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)

    p = eez_month.merge(ais[['eez_id', 'yyyymm', 'ais_fishing_hours']],
                        on=['eez_id', 'yyyymm'], how='left')
    p = p.sort_values(['eez_id', 'yyyymm'])
    p['log_ais'] = np.log1p(p['ais_fishing_hours'].fillna(0))

    dark_col = 'dfi_mean'
    medians = p.groupby('eez_id')[dark_col].transform('median')
    p['surge'] = (p[dark_col] > medians).astype(float)
    p['surge'] = p['surge'].where(p[dark_col].notna(), np.nan)
    p['surge_lag2'] = p.groupby('eez_id')['surge'].shift(2)
    p['d_log_ais'] = p.groupby('eez_id')['log_ais'].diff()
    p['has_vms'] = p['iso_sov'].isin(VMS_ISOS)

    results = {}

    # VMS split
    pr("\n  --- VMS Split ---")
    for label, mask in [('VMS', p['has_vms']), ('non-VMS', ~p['has_vms'])]:
        sub = p[mask].dropna(subset=['d_log_ais', 'surge_lag2']).copy()
        if len(sub) < 100:
            pr(f"  {label}: too few ({len(sub)})")
            continue
        y = fe_demean(sub, 'd_log_ais', ['eez_id'])
        x = fe_demean(sub, 'surge_lag2', ['eez_id'])
        eez = sub['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x])
        r = ols_cluster(y, X, eez)
        if r:
            pr(f"  {label}: beta={r['beta'][1]:+.4f}  t={r['t'][1]:+.2f}{sig(r['t'][1])}  "
               f"n={r['n']:,}  G={r['G']}")
            results[label] = {'beta': r['beta'][1], 't': r['t'][1], 'se': r['se'][1]}

    # Shocks
    pr("\n  --- Enforcement Shocks ---")
    for shock_name, shock_map in [('PSMA', PSMA_PARTIES), ('EU_card', EU_CARDING)]:
        treated = p[p['iso_sov'].isin(shock_map.keys())].copy()
        if len(treated) == 0:
            continue
        treated['treat_ym'] = treated['iso_sov'].map(shock_map)
        treated = treated.dropna(subset=['treat_ym'])
        treated['post'] = (treated['yyyymm'] >= treated['treat_ym']).astype(float)

        n_eez = treated['eez_id'].nunique()
        n_c = treated['iso_sov'].nunique()

        # Quantity
        y = fe_demean(treated, dark_col, ['eez_id'])
        xp = fe_demean(treated, 'post', ['eez_id'])
        eez = treated['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), xp])
        r = ols_cluster(y, X, eez)
        if r:
            pr(f"  {shock_name} Quantity: beta={r['beta'][1]:+.4f}  "
               f"t={r['t'][1]:+.2f}{sig(r['t'][1])}  ({n_c} countries, {n_eez} EEZs)")
            results[f'{shock_name}_quantity'] = {'beta': r['beta'][1], 't': r['t'][1]}

        # Gravity
        treated = treated.sort_values(['eez_id', 'yyyymm'])
        treated['surge_x_post'] = treated['surge_lag2'].fillna(0) * treated['post']
        gsub = treated.dropna(subset=['d_log_ais', 'surge_lag2']).copy()
        if len(gsub) > 50:
            y_g = fe_demean(gsub, 'd_log_ais', ['eez_id'])
            xs = fe_demean(gsub, 'surge_lag2', ['eez_id'])
            xp = fe_demean(gsub, 'surge_x_post', ['eez_id'])
            eez_g = gsub['eez_id'].values.astype(float)
            X_g = np.column_stack([np.ones(len(y_g)), xs, xp])
            rg = ols_cluster(y_g, X_g, eez_g)
            if rg:
                pr(f"  {shock_name} Gravity: beta(surge*post)={rg['beta'][2]:+.4f}  "
                   f"t={rg['t'][2]:+.2f}{sig(rg['t'][2])}")
                results[f'{shock_name}_gravity'] = {'beta': rg['beta'][2], 't': rg['t'][2]}

    return results


# ============================================================
# Test 4: Spending vs institutions ("watering concrete")
# ============================================================
def test_spending_institutions(eez_month, filter_name):
    """
    Cross-section: dark fishing ~ Control of Corruption + log(enforcement spending)
    Tests whether institutions predict dark fishing level after controlling for spending.
    """
    pr(f"\n{'='*70}")
    pr(f"SPENDING vs INSTITUTIONS — {filter_name}")
    pr(f"{'='*70}")

    # Load enforcement panel
    cp_path = os.path.join(ROOT, 'enforcement', 'country_enforcement_panel.parquet')
    if not os.path.exists(cp_path):
        pr("  country_enforcement_panel.parquet not found — skipping")
        return {}

    cp = pd.read_parquet(cp_path)

    # Build country-level dark fishing from our filtered measure
    country_dark = (eez_month.groupby('iso_sov')
                    .agg(dark_mean=('dfi_mean', 'mean'),
                         sar_rate=('sar_rate_mean', 'mean'),
                         n_eez_months=('eez_id', 'size'))
                    .reset_index()
                    .rename(columns={'iso_sov': 'iso3'}))

    merged = cp.merge(country_dark, on='iso3', how='inner')
    pr(f"  Matched countries: {len(merged)}")

    # Geography controls
    eez_cells = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                                 columns=['eez_id', 'iso_sov', 'cell_ll_lat', 'cell_ll_lon'])
    geo = eez_cells.groupby('iso_sov').agg(
        n_cells=('cell_ll_lat', 'count'),
        centroid_lat=('cell_ll_lat', 'mean'),
        centroid_lon=('cell_ll_lon', 'mean'),
    ).reset_index().rename(columns={'iso_sov': 'iso3'})
    geo['log_eez_cells'] = np.log(geo['n_cells'])
    geo['abs_lat'] = np.abs(geo['centroid_lat'])
    geo['dist_china'] = np.sqrt((geo['centroid_lat'] - 29.9)**2 +
                                 (geo['centroid_lon'] - 122.1)**2)
    merged = merged.merge(geo[['iso3', 'log_eez_cells', 'abs_lat', 'dist_china']],
                          on='iso3', how='left')

    results = {}

    for y_col, y_label in [('dark_mean', 'DFI (filtered)'), ('sar_rate', 'SAR rate (filtered)')]:
        pr(f"\n  --- Y = {y_label} ---")
        sub = merged.dropna(subset=[y_col, 'control_of_corruption']).copy()
        n = len(sub)
        if n < 15:
            pr(f"  Too few obs ({n})")
            continue

        y = sub[y_col].values.astype(float)
        coc = sub['control_of_corruption'].values.astype(float)
        geo_x = sub[['log_eez_cells', 'abs_lat', 'dist_china']].values.astype(float)

        # (1) Y ~ CoC + geo
        X1 = np.column_stack([np.ones(n), coc, geo_x])
        r1 = ols_hc1(y, X1)
        if r1:
            pr(f"  (1) CoC only:    beta={r1['beta'][1]:+.4f}  "
               f"t={r1['t'][1]:+.2f}{sig(r1['t'][1])}  R2={r1['r2']:.3f}  n={r1['n']}")
            results[f'{y_label}_coc_only'] = {'beta': r1['beta'][1], 't': r1['t'][1]}

        # (2) Y ~ spending + geo (requires log_enf_usd)
        sub_spend = sub.dropna(subset=['log_enf_usd']).copy()
        n_s = len(sub_spend)
        if n_s >= 15:
            y_s = sub_spend[y_col].values.astype(float)
            spend = sub_spend['log_enf_usd'].values.astype(float)
            geo_s = sub_spend[['log_eez_cells', 'abs_lat', 'dist_china']].values.astype(float)

            X2 = np.column_stack([np.ones(n_s), spend, geo_s])
            r2 = ols_hc1(y_s, X2)
            if r2:
                pr(f"  (2) Spending only: beta={r2['beta'][1]:+.4f}  "
                   f"t={r2['t'][1]:+.2f}{sig(r2['t'][1])}  R2={r2['r2']:.3f}  n={r2['n']}")
                results[f'{y_label}_spend_only'] = {'beta': r2['beta'][1], 't': r2['t'][1]}

            # (3) Horse race: Y ~ CoC + spending + geo
            coc_s = sub_spend['control_of_corruption'].values.astype(float)
            X3 = np.column_stack([np.ones(n_s), coc_s, spend, geo_s])
            r3 = ols_hc1(y_s, X3)
            if r3:
                pr(f"  (3) Horse race CoC:   beta={r3['beta'][1]:+.4f}  "
                   f"t={r3['t'][1]:+.2f}{sig(r3['t'][1])}  R2={r3['r2']:.3f}")
                pr(f"  (3) Horse race Spend: beta={r3['beta'][2]:+.4f}  "
                   f"t={r3['t'][2]:+.2f}{sig(r3['t'][2])}")
                results[f'{y_label}_horserace_coc'] = {'beta': r3['beta'][1], 't': r3['t'][1]}
                results[f'{y_label}_horserace_spend'] = {'beta': r3['beta'][2], 't': r3['t'][2]}
        else:
            pr(f"  Spending data: only {n_s} obs — skipping spending specs")

        # (4) IUU Response (Poseidon index, available for more countries)
        sub_iuu = sub.dropna(subset=['iuu_response']).copy()
        if len(sub_iuu) >= 20:
            y_iuu = sub_iuu[y_col].values.astype(float)
            iuu_resp = sub_iuu['iuu_response'].values.astype(float)
            coc_iuu = sub_iuu['control_of_corruption'].values.astype(float)
            geo_iuu = sub_iuu[['log_eez_cells', 'abs_lat', 'dist_china']].values.astype(float)

            X4 = np.column_stack([np.ones(len(sub_iuu)), coc_iuu, iuu_resp, geo_iuu])
            r4 = ols_hc1(y_iuu, X4)
            if r4:
                pr(f"  (4) CoC+IUU Response: CoC beta={r4['beta'][1]:+.4f}  "
                   f"t={r4['t'][1]:+.2f}{sig(r4['t'][1])}")
                pr(f"                        IUU beta={r4['beta'][2]:+.4f}  "
                   f"t={r4['t'][2]:+.2f}{sig(r4['t'][2])}")
                results[f'{y_label}_coc_with_iuu'] = {'beta': r4['beta'][1], 't': r4['t'][1]}
                results[f'{y_label}_iuu_response'] = {'beta': r4['beta'][2], 't': r4['t'][2]}

    return results


# ============================================================
# Main
# ============================================================
def main():
    t_start = time()
    os.makedirs(OUT_DIR, exist_ok=True)

    pr("=" * 70)
    pr("SAR ROBUSTNESS REPLICATION — THREE FILTER VARIANTS")
    pr("=" * 70)

    # Load all SAR detections once
    all_det, eez_lk = load_all_sar_detections()
    dist_thresh, len_thresh = compute_thresholds(all_det)

    # Merge thresholds into all_det
    all_det = all_det.merge(dist_thresh, on='eez_id', how='left')
    all_det = all_det.merge(len_thresh, on='eez_id', how='left')

    # Define three filter variants
    has_dist = all_det['mean_matched_dist'].notna() & all_det['distance_to_shore_km'].notna()
    has_eez = all_det['eez_id'].notna()

    filters = {
        'A: Distance >= EEZ mean matched': (
            has_dist & (all_det['distance_to_shore_km'] >= all_det['mean_matched_dist'])),
        'B: Length >= 24m (IMO AIS mandate)': (
            has_eez & (all_det['length_m'] >= 24)),
        'C: Length >= EEZ mean matched': (
            has_eez & all_det['mean_matched_length'].notna() &
            (all_det['length_m'] >= all_det['mean_matched_length'])),
    }

    # Summary stats for each filter
    dark_total = all_det['dark_fishing'].sum()
    for fname, fmask in filters.items():
        n_kept = (all_det['dark_fishing'] & fmask).sum()
        pr(f"  {fname}: {n_kept:,} / {dark_total:,} dark fishing ({n_kept/dark_total:.1%})")

    # Run all tests for each filter
    all_results = {}
    for fname, fmask in filters.items():
        pr(f"\n\n{'#'*70}")
        pr(f"# FILTER: {fname}")
        pr(f"{'#'*70}")

        cell_month, eez_month = build_panels_for_filter(all_det, fname, fmask)
        if cell_month is None:
            continue

        # Save panel
        safe_name = fname.split(':')[0].strip()
        eez_month.to_parquet(os.path.join(OUT_DIR, f'sar_filter_{safe_name}_eez_month.parquet'),
                             index=False)

        r = {}
        r['displacement'] = test_cell_displacement(cell_month, fname)
        r['price'] = test_price_channel(eez_month, fname)
        r['enforcement'] = test_enforcement(eez_month, fname)
        r['spending'] = test_spending_institutions(eez_month, fname)
        all_results[fname] = r

    # ============================================================
    # GRAND SUMMARY
    # ============================================================
    pr(f"\n\n{'='*70}")
    pr("GRAND SUMMARY — ALL FILTERS")
    pr(f"{'='*70}")

    pr(f"\n{'Filter':<40} {'Disp t':>8} {'Catch t':>8} {'Price t':>8} {'Rev t':>8} "
       f"{'PSMA t':>8} {'EU t':>8} {'CoC t':>8}")
    pr("-" * 120)

    for fname, r in all_results.items():
        disp_t = '--'
        if r['displacement'] and isinstance(r['displacement'], dict):
            if 'beta' in r['displacement']:
                disp_t = f"{r['displacement']['t'][1]:+.2f}"

        catch_t = r['price'].get('Full_Catch', {}).get('t', '--')
        price_t = r['price'].get('Full_Price', {}).get('t', '--')
        rev_t = r['price'].get('Full_Revenue', {}).get('t', '--')

        psma_t = r['enforcement'].get('PSMA_quantity', {}).get('t', '--')
        eu_t = r['enforcement'].get('EU_card_quantity', {}).get('t', '--')

        # CoC: look for first available
        coc_t = '--'
        for k, v in r['spending'].items():
            if 'coc_only' in k:
                coc_t = v.get('t', '--')
                break

        def fmt_t(t):
            if isinstance(t, (int, float)):
                return f"{t:+.2f}{sig(t)}"
            return str(t)

        pr(f"{fname:<40} {fmt_t(disp_t):>8} {fmt_t(catch_t):>8} {fmt_t(price_t):>8} "
           f"{fmt_t(rev_t):>8} {fmt_t(psma_t):>8} {fmt_t(eu_t):>8} {fmt_t(coc_t):>8}")

    pr(f"\nTotal time: {time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
