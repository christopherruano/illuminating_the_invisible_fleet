#!/usr/bin/env python3
"""
Systematic length-threshold sweep for SAR-only robustness.

Tests ALL headline findings at each length cutoff from 24m to 150m:
  1. Displacement (EEZ-level, continuous lag2 + surge lag3, month FE)
  2. Price channel (Developed: catch, price, revenue)
  3. Institutions > spending (CoC vs enforcement_usd)

Goal: find the range of thresholds where all three replicate,
and identify the most defensible single specification.

Usage:
    python3 analysis/sar_length_sweep.py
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
# OLS helpers (same as sar_distance_replication.py)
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
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G}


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
    return {'beta': beta, 'se': se, 't': t, 'n': n}


def fe_demean(df, col, fe_cols):
    vals = df[col].values.astype(float).copy()
    for fe in fe_cols:
        groups = df[fe].values
        for g in np.unique(groups):
            mask = groups == g
            vals[mask] -= np.nanmean(vals[mask])
    return vals


# ============================================================
# Data loading (cached)
# ============================================================
_CACHE = {}

def load_all_sar():
    """Load all SAR detections once, cache result."""
    if 'all_det' in _CACHE:
        return _CACHE['all_det']

    t0 = time()
    det_dir = os.path.join(ROOT, 'radar', 'detections')
    files = sorted([f for f in os.listdir(det_dir) if f.endswith('.csv') and '(1)' not in f])
    pr(f"Loading {len(files)} SAR detection files...")

    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['cell_ll_lat', 'cell_ll_lon', 'eez_id', 'iso_sov'])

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
        if (fi + 1) % 30 == 0:
            pr(f"  {fi+1}/{len(files)} ({time()-t0:.0f}s)")

    all_det = pd.concat(parts, ignore_index=True)
    all_det['cell_ll_lat'] = np.floor(all_det['lat'] * 10) / 10
    all_det['cell_ll_lon'] = np.floor(all_det['lon'] * 10) / 10
    all_det = all_det.merge(eez_lk, on=['cell_ll_lat', 'cell_ll_lon'], how='left')

    all_det['matched'] = (all_det['matching_score'].notna() &
                          (all_det['matching_score'] >= 0.01) &
                          all_det['mmsi'].notna())
    all_det['fishing'] = (all_det['fishing_score'].notna() &
                          (all_det['fishing_score'] >= 0.5))
    all_det['dark_fishing'] = ~all_det['matched'] & all_det['fishing']

    pr(f"  Total: {len(all_det):,} det, {all_det['dark_fishing'].sum():,} dark fishing ({time()-t0:.0f}s)")
    _CACHE['all_det'] = all_det
    return all_det


def load_sar_coverage():
    """Load SAR scene counts per cell-month."""
    if 'coverage' in _CACHE:
        return _CACHE['coverage']

    sar_dir = os.path.join(ROOT, 'sar_monthly_grid')
    parts = []
    for f in sorted(os.listdir(sar_dir)):
        if not f.endswith('.parquet'):
            continue
        yyyymm = int(f.replace('sar_cell_month_', '').replace('.parquet', ''))
        s = pd.read_parquet(os.path.join(sar_dir, f), columns=['cell_ll_lat', 'cell_ll_lon', 'n_scenes'])
        s['yyyymm'] = yyyymm
        parts.append(s)
    coverage = pd.concat(parts, ignore_index=True)
    _CACHE['coverage'] = coverage
    return coverage


def load_ais():
    """Load AIS fishing hours at EEZ-month level."""
    if 'ais' in _CACHE:
        return _CACHE['ais']
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)
    _CACHE['ais'] = ais
    return ais


def load_sau():
    """Load SAU species panel for price channel."""
    if 'sau' in _CACHE:
        return _CACHE['sau']
    sau_path = os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet')
    if not os.path.exists(sau_path):
        return None
    _CACHE['sau'] = pd.read_parquet(sau_path)
    return _CACHE['sau']


def load_enforcement():
    """Load enforcement panel."""
    if 'enforcement' in _CACHE:
        return _CACHE['enforcement']
    cp_path = os.path.join(ROOT, 'enforcement', 'country_enforcement_panel.parquet')
    if not os.path.exists(cp_path):
        return None
    _CACHE['enforcement'] = pd.read_parquet(cp_path)
    return _CACHE['enforcement']


# ============================================================
# Panel builder for a given length threshold
# ============================================================
def build_eez_panel(all_det, min_length):
    """Build EEZ-month panel from dark fishing detections >= min_length."""
    dark = all_det[all_det['dark_fishing'] & all_det['eez_id'].notna() &
                   (all_det['length_m'] >= min_length)].copy()

    if len(dark) == 0:
        return None

    # Cell-month aggregation
    cell_month = (dark.groupby(['cell_ll_lat', 'cell_ll_lon', 'eez_id', 'iso_sov',
                                'year', 'month', 'yyyymm'])
                  .agg(n_dark=('lat', 'count'))
                  .reset_index())

    # Join SAR coverage
    coverage = load_sar_coverage()
    cell_month = cell_month.merge(coverage, on=['cell_ll_lat', 'cell_ll_lon', 'yyyymm'], how='left')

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

    return eez_month


# ============================================================
# Test 1: Displacement
# ============================================================
def test_displacement(eez_month):
    """Returns dict with t-stats for surge lag1/2/3 and continuous lag2."""
    ais = load_ais()
    p = eez_month.merge(ais[['eez_id', 'yyyymm', 'ais_fishing_hours']],
                        on=['eez_id', 'yyyymm'], how='left')
    p = p.sort_values(['eez_id', 'yyyymm'])
    p['log_ais'] = np.log1p(p['ais_fishing_hours'].fillna(0))

    medians = p.groupby('eez_id')['dfi_mean'].transform('median')
    p['surge'] = (p['dfi_mean'] > medians).astype(float)
    p['surge'] = p['surge'].where(p['dfi_mean'].notna(), np.nan)
    p['d_log_ais'] = p.groupby('eez_id')['log_ais'].diff()

    results = {}

    # Surge lags 1-3
    for lag in [1, 2, 3]:
        p[f'surge_lag{lag}'] = p.groupby('eez_id')['surge'].shift(lag)
        sub = p.dropna(subset=['d_log_ais', f'surge_lag{lag}']).copy()
        if len(sub) < 100:
            continue
        y = fe_demean(sub, 'd_log_ais', ['eez_id', 'month'])
        x = fe_demean(sub, f'surge_lag{lag}', ['eez_id', 'month'])
        eez = sub['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x])
        r = ols_cluster(y, X, eez)
        if r:
            results[f'surge_lag{lag}'] = {'beta': r['beta'][1], 't': r['t'][1],
                                           'se': r['se'][1], 'n': r['n'], 'G': r['G']}

    # Continuous lag 2
    p['dark_lag2'] = p.groupby('eez_id')['dfi_mean'].shift(2)
    sub = p.dropna(subset=['d_log_ais', 'dark_lag2']).copy()
    if len(sub) >= 100:
        y = fe_demean(sub, 'd_log_ais', ['eez_id', 'month'])
        x = fe_demean(sub, 'dark_lag2', ['eez_id', 'month'])
        eez = sub['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x])
        r = ols_cluster(y, X, eez)
        if r:
            results['cont_lag2'] = {'beta': r['beta'][1], 't': r['t'][1],
                                     'se': r['se'][1], 'n': r['n'], 'G': r['G']}

    return results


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


def test_price_channel(eez_month):
    """Returns dict with t-stats for catch, price, revenue (Developed sample)."""
    sau = load_sau()
    if sau is None:
        return {}

    # Annual dark fishing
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
    merged['log_catch'] = np.log1p(merged['catch_tonnes'].clip(lower=0))
    merged['log_price'] = np.log(merged['price_usd_per_tonne'].clip(lower=0.01))
    merged['log_revenue'] = np.log1p(merged['landed_value_usd'].clip(lower=0))

    results = {}
    # Developed sample only (where price data is reliable)
    sub = merged[merged['is_developed']].copy()
    n_eez = sub['MRGID'].nunique()
    if n_eez < 3:
        return {}

    for olabel, ocol in [('catch', 'log_catch'), ('price', 'log_price'),
                          ('revenue', 'log_revenue')]:
        df = sub.dropna(subset=[ocol, 'dfi', 'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            continue

        dwf = df['is_iuu_target'].astype(float).values
        dark = df['dfi'].values.astype(float)
        y = df[ocol].values.astype(float)
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction = dwf * dark

        # Iterative FWL demeaning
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
            results[olabel] = {'beta': r['beta'][2], 't': r['t'][2],
                                'se': r['se'][2], 'n': r['n'], 'G': r['G']}

    return results


# ============================================================
# Test 3: Institutions > Spending
# ============================================================
def test_institutions(eez_month):
    """Returns dict with t-stats for CoC and spending."""
    cp = load_enforcement()
    if cp is None:
        return {}

    country_dark = (eez_month.groupby('iso_sov')
                    .agg(dark_mean=('dfi_mean', 'mean'),
                         sar_rate=('sar_rate_mean', 'mean'),
                         n_eez_months=('eez_id', 'size'))
                    .reset_index()
                    .rename(columns={'iso_sov': 'iso3'}))

    merged = cp.merge(country_dark, on='iso3', how='inner')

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
    sub = merged.dropna(subset=['dark_mean', 'control_of_corruption']).copy()
    n = len(sub)
    if n < 15:
        return {}

    y = sub['dark_mean'].values.astype(float)
    coc = sub['control_of_corruption'].values.astype(float)
    geo_x = sub[['log_eez_cells', 'abs_lat', 'dist_china']].values.astype(float)

    # CoC + geography
    X1 = np.column_stack([np.ones(n), coc, geo_x])
    r1 = ols_hc1(y, X1)
    if r1:
        results['coc'] = {'beta': r1['beta'][1], 't': r1['t'][1], 'n': r1['n']}

    # Spending + geography
    sub_spend = sub.dropna(subset=['log_enf_usd']).copy()
    n_s = len(sub_spend)
    if n_s >= 15:
        y_s = sub_spend['dark_mean'].values.astype(float)
        spend = sub_spend['log_enf_usd'].values.astype(float)
        geo_s = sub_spend[['log_eez_cells', 'abs_lat', 'dist_china']].values.astype(float)

        X2 = np.column_stack([np.ones(n_s), spend, geo_s])
        r2 = ols_hc1(y_s, X2)
        if r2:
            results['spend'] = {'beta': r2['beta'][1], 't': r2['t'][1], 'n': r2['n']}

        # Horse race
        coc_s = sub_spend['control_of_corruption'].values.astype(float)
        X3 = np.column_stack([np.ones(n_s), coc_s, spend, geo_s])
        r3 = ols_hc1(y_s, X3)
        if r3:
            results['coc_horserace'] = {'beta': r3['beta'][1], 't': r3['t'][1]}
            results['spend_horserace'] = {'beta': r3['beta'][2], 't': r3['t'][2]}

    return results


# ============================================================
# Main sweep
# ============================================================
def main():
    t_start = time()
    os.makedirs(OUT_DIR, exist_ok=True)

    all_det = load_all_sar()

    # Summary stats
    dark = all_det[all_det['dark_fishing']]
    matched = all_det[all_det['matched']]
    pr(f"\nDark fishing: {len(dark):,} detections")
    pr(f"  length_m: mean={dark['length_m'].mean():.1f}, median={dark['length_m'].median():.1f}")
    pr(f"Matched: {len(matched):,} detections")
    pr(f"  length_m: mean={matched['length_m'].mean():.1f}, median={matched['length_m'].median():.1f}")
    pr(f"  IMO AIS mandate (>=24m): {(dark['length_m'] >= 24).mean():.1%} of dark, "
       f"{(matched['length_m'] >= 24).mean():.1%} of matched")

    # Thresholds to test
    thresholds = [24, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]

    rows = []
    for thresh in thresholds:
        n_dark = (dark['length_m'] >= thresh).sum()
        pct = n_dark / len(dark)
        pr(f"\n{'='*70}")
        pr(f"THRESHOLD: >= {thresh}m  ({n_dark:,} dark detections, {pct:.1%} of total)")
        pr(f"{'='*70}")

        if n_dark < 500:
            pr(f"  Too few detections, skipping")
            continue

        eez_month = build_eez_panel(all_det, thresh)
        if eez_month is None:
            continue

        n_eez = eez_month['eez_id'].nunique()
        pr(f"  EEZ-months: {len(eez_month):,}, EEZs: {n_eez}")

        # Run all three tests
        disp = test_displacement(eez_month)
        price = test_price_channel(eez_month)
        inst = test_institutions(eez_month)

        row = {
            'threshold_m': thresh,
            'n_dark_det': n_dark,
            'pct_of_total': pct,
            'n_eez': n_eez,
        }

        # Displacement: best available
        for k in ['surge_lag1', 'surge_lag2', 'surge_lag3', 'cont_lag2']:
            if k in disp:
                row[f'disp_{k}_beta'] = disp[k]['beta']
                row[f'disp_{k}_t'] = disp[k]['t']

        # Price channel
        for k in ['catch', 'price', 'revenue']:
            if k in price:
                row[f'price_{k}_beta'] = price[k]['beta']
                row[f'price_{k}_t'] = price[k]['t']

        # Institutions
        for k in ['coc', 'spend', 'coc_horserace', 'spend_horserace']:
            if k in inst:
                row[f'inst_{k}_beta'] = inst[k]['beta']
                row[f'inst_{k}_t'] = inst[k]['t']

        rows.append(row)

        # Print summary for this threshold
        best_disp = '--'
        for k in ['cont_lag2', 'surge_lag3', 'surge_lag2', 'surge_lag1']:
            if k in disp and abs(disp[k]['t']) > 1.64:
                best_disp = f"{k}: t={disp[k]['t']:+.2f}{sig(disp[k]['t'])}"
                break
        if best_disp == '--':
            for k in ['cont_lag2', 'surge_lag3', 'surge_lag2', 'surge_lag1']:
                if k in disp:
                    best_disp = f"{k}: t={disp[k]['t']:+.2f}"
                    break

        catch_t = price.get('catch', {}).get('t', np.nan)
        price_t = price.get('price', {}).get('t', np.nan)
        rev_t = price.get('revenue', {}).get('t', np.nan)
        coc_t = inst.get('coc', {}).get('t', np.nan)
        spend_t = inst.get('spend', {}).get('t', np.nan)

        pr(f"\n  SUMMARY >= {thresh}m:")
        pr(f"    Displacement: {best_disp}")
        if np.isfinite(catch_t):
            pr(f"    Catch:  t={catch_t:+.2f}{sig(catch_t)}")
        if np.isfinite(price_t):
            pr(f"    Price:  t={price_t:+.2f}{sig(price_t)}")
        if np.isfinite(rev_t):
            pr(f"    Revenue: t={rev_t:+.2f}{sig(rev_t)}")
        if np.isfinite(coc_t):
            pr(f"    CoC:    t={coc_t:+.2f}{sig(coc_t)}")
        if np.isfinite(spend_t):
            pr(f"    Spend:  t={spend_t:+.2f}{sig(spend_t)}")

        # All-three check
        disp_ok = any(abs(disp.get(k, {}).get('t', 0)) > 1.64
                      for k in ['surge_lag1', 'surge_lag2', 'surge_lag3', 'cont_lag2'])
        price_ok = (abs(catch_t) > 1.96 if np.isfinite(catch_t) else False) and \
                   (abs(price_t) > 1.96 if np.isfinite(price_t) else False)
        inst_ok = (abs(coc_t) > 1.96 if np.isfinite(coc_t) else False) and \
                  (abs(spend_t) < 1.96 if np.isfinite(spend_t) else True)

        if disp_ok and price_ok and inst_ok:
            pr(f"    >>> ALL THREE REPLICATE <<<")
        else:
            missing = []
            if not disp_ok: missing.append('displacement')
            if not price_ok: missing.append('price')
            if not inst_ok: missing.append('institutions')
            pr("    Missing: " + ", ".join(missing))

    # Save results
    results_df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, 'sar_length_sweep.parquet')
    results_df.to_parquet(out_path, index=False)
    pr(f"\nSaved: {out_path}")

    # Final summary table
    pr(f"\n\n{'='*120}")
    pr("GRAND SUMMARY: Length Threshold Sweep")
    pr(f"{'='*120}")
    pr(f"{'Thresh':>6} {'N det':>8} {'%':>5} {'EEZs':>5} | "
       f"{'Disp best':>12} | {'Catch t':>8} {'Price t':>8} {'Rev t':>8} | "
       f"{'CoC t':>8} {'Spend t':>8} | {'All 3?':>6}")
    pr("-" * 120)

    for _, row in results_df.iterrows():
        thresh = int(row['threshold_m'])
        n_det = int(row['n_dark_det'])
        pct = row['pct_of_total']
        n_eez = int(row['n_eez'])

        # Best displacement
        best_dt = 0
        best_dk = '--'
        for k in ['cont_lag2', 'surge_lag3', 'surge_lag2', 'surge_lag1']:
            col = f'disp_{k}_t'
            if col in row and np.isfinite(row[col]) and abs(row[col]) > abs(best_dt):
                best_dt = row[col]
                best_dk = k

        catch_t = row.get('price_catch_t', np.nan)
        price_t = row.get('price_price_t', np.nan)
        rev_t = row.get('price_revenue_t', np.nan)
        coc_t = row.get('inst_coc_t', np.nan)
        spend_t = row.get('inst_spend_t', np.nan)

        disp_ok = abs(best_dt) > 1.64
        price_ok = (abs(catch_t) > 1.96 if np.isfinite(catch_t) else False) and \
                   (abs(price_t) > 1.96 if np.isfinite(price_t) else False)
        inst_ok = (abs(coc_t) > 1.96 if np.isfinite(coc_t) else False) and \
                  (abs(spend_t) < 1.96 if np.isfinite(spend_t) else True)

        all3 = 'YES' if (disp_ok and price_ok and inst_ok) else ''

        def ft(t):
            if isinstance(t, float) and np.isfinite(t):
                return f"{t:+.2f}{sig(t)}"
            return '--'

        disp_str = f"{ft(best_dt)}" if best_dk != '--' else '--'
        pr(f"{thresh:>4}m {n_det:>8,} {pct:>4.1%} {n_eez:>5} | "
           f"{disp_str:>12} | {ft(catch_t):>8} {ft(price_t):>8} {ft(rev_t):>8} | "
           f"{ft(coc_t):>8} {ft(spend_t):>8} | {all3:>6}")

    pr(f"\nTotal time: {time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
