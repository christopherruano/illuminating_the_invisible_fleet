#!/usr/bin/env python3
"""
Table 14: Headline results under SAR vessel length restrictions.

Approach: same DFI pipeline, just filter SAR detections by vessel length.
VIIRS, S2, weights, z-scoring all identical to main spec.

Memory-optimized: ~1.3 GB peak via float32 arrays + sequential processing.
One streaming pass through cell_indices for both filtered thresholds.
Baseline displacement hardcoded from Table 1; baseline welfare/enforcement from existing parquet.

Usage: python3 analysis/table14_length_robustness.py
"""
import os, sys, gc
import numpy as np
import pandas as pd
from time import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(ROOT, 'cell_indices_month')
AIS_FILE = os.path.join(ROOT, 'ais_cell_month_displacement.parquet')
SAU_FILE = os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet')
ENF_FILE = os.path.join(ROOT, 'enforcement', 'country_enforcement_panel.parquet')
EEZ_FILE = os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet')
OFFSHORE_DFI = os.path.join(ROOT, 'dfi_v2_offshore_eez_month.parquet')

TIER1_ISO3 = {
    'AUT','BEL','BGR','HRV','CYP','CZE','DNK','EST','FIN','FRA','DEU','GRC',
    'HUN','IRL','ITA','LVA','LTU','LUX','MLT','NLD','POL','PRT','ROU','SVK',
    'SVN','ESP','SWE','NOR','ISL','GBR','USA','CAN','JPN','KOR','AUS','NZL',
}

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''


# ============================================================
# OLS helpers
# ============================================================
def ols_cluster(y, X, clusters):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2: return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    uids = np.unique(cv); G = len(uids)
    if G < 2: return None
    meat = np.zeros((k, k))
    for g in uids:
        m = cv == g; score = Xv[m].T @ e[m]; meat += np.outer(score, score)
    V = (G/(G-1)) * ((n-1)/(n-k)) * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V)); t = beta / se
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G}

def ols_hc3(y, X):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2: return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    H = np.einsum('ij,jk,ik->i', Xv, XtX_inv, Xv)
    H = np.clip(H, 0, 0.99)
    e_hc3 = e / (1 - H)
    V = XtX_inv @ (Xv.T @ (Xv * (e_hc3**2)[:, None])) @ XtX_inv
    se = np.sqrt(np.diag(V)); t = beta / se
    return {'beta': beta, 'se': se, 't': t, 'n': n}


# ============================================================
# Step 1: Pre-filter SAR detections by length → cell-month counts
# ============================================================
def load_filtered_sar_counts(thresholds):
    """Returns dict: threshold → dict of (i_lat*10000+i_lon, yyyymm) → n_dark."""
    t0 = time()
    det_dir = os.path.join(ROOT, 'radar', 'detections')
    files = sorted(f for f in os.listdir(det_dir) if f.endswith('.csv') and '(1)' not in f)
    pr(f"Loading {len(files)} SAR detection files...")

    parts = []
    for fi, f in enumerate(files):
        yyyymm = f.split('_')[-1].replace('.csv', '')
        if len(yyyymm) != 6: continue
        df = pd.read_csv(os.path.join(det_dir, f),
                         usecols=['lat', 'lon', 'length_m', 'matching_score', 'mmsi', 'fishing_score'])
        df['yyyymm'] = int(yyyymm)
        parts.append(df)
        if (fi+1) % 30 == 0: pr(f"  {fi+1}/{len(files)} ({time()-t0:.0f}s)")

    all_det = pd.concat(parts, ignore_index=True)
    del parts; gc.collect()

    all_det['i_lat'] = (np.floor(all_det['lat'].values * 10)).astype(np.int32)
    all_det['i_lon'] = (np.floor(all_det['lon'].values * 10)).astype(np.int32)
    all_det['matched'] = (all_det['matching_score'].notna() &
                          (all_det['matching_score'] >= 0.01) &
                          all_det['mmsi'].notna())
    all_det['fishing'] = (all_det['fishing_score'].notna() &
                          (all_det['fishing_score'] >= 0.5))
    all_det['dark_fishing'] = ~all_det['matched'] & all_det['fishing']
    dark = all_det[all_det['dark_fishing']].copy()
    del all_det; gc.collect()
    pr(f"  Dark fishing: {len(dark):,} ({time()-t0:.0f}s)")

    result = {}
    for thresh in thresholds:
        sub = dark[dark['length_m'] >= thresh]
        counts = (sub.groupby(['i_lat', 'i_lon', 'yyyymm'])
                  .size().reset_index(name='n_dark'))
        # Build lookup: (cell_key, yyyymm) → count
        ck = counts['i_lat'].values.astype(np.int64) * 10000 + counts['i_lon'].values.astype(np.int64)
        key = ck * 1000000 + counts['yyyymm'].values  # unique key
        lookup = dict(zip(key, counts['n_dark'].values))
        result[thresh] = lookup
        pr(f"  ≥{thresh}m: {len(sub):,} det → {len(lookup):,} cell-months with detections")

    del dark; gc.collect()
    pr(f"SAR done ({time()-t0:.0f}s)")
    return result


# ============================================================
# Step 2: Preprocess AIS (vectorized)
# ============================================================
def preprocess_ais():
    """Returns ais DataFrame + cell index mapping."""
    pr("Preprocessing AIS...")
    t0 = time()
    ais = pd.read_parquet(AIS_FILE)
    ais['yyyymm'] = ais['yyyymm'].astype(int) if ais['yyyymm'].dtype == object else ais['yyyymm']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # Offshore filter
    if os.path.exists('/tmp/offshore_cells.parquet'):
        off = pd.read_parquet('/tmp/offshore_cells.parquet')
    else:
        ci0 = pd.read_parquet(os.path.join(INDEX_DIR, 'cell_indices_201701.parquet'),
                              columns=['i_lat', 'i_lon', 'shore_band'])
        off = ci0[ci0['shore_band'] == '100km+'][['i_lat', 'i_lon']].drop_duplicates()
    off_keys = set(off['i_lat'].values.astype(np.int64) * 10000 + off['i_lon'].values.astype(np.int64))
    ais = ais[ais['cell_key'].isin(off_keys)].copy()
    del off, off_keys; gc.collect()

    # EEZ filter: ≥24 months, ≥50 cells
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id')['cell_key'].nunique()
    good = set(eez_mos[eez_mos >= 24].index) & set(eez_cls[eez_cls >= 50].index)
    ais = ais[ais['eez_id'].isin(good)].copy()
    pr(f"  Offshore: {len(ais):,} rows, {ais['cell_key'].nunique():,} cells, {len(good)} EEZs ({time()-t0:.0f}s)")

    # Within-cell z-score → deseasonalize → first-difference
    ais['log_ais'] = np.log1p(ais['ais_fishing_hours'].fillna(0).values)
    g = ais.groupby('cell_key')['log_ais']
    ais['ais_z'] = (ais['log_ais'] - g.transform('mean')) / g.transform('std').clip(lower=0.01)
    ais['ais_deseas'] = ais['ais_z'] - ais.groupby(['cell_key', 'month'])['ais_z'].transform('mean')
    ais = ais.sort_values(['cell_key', 'yyyymm'])
    ais['d_ais'] = ais.groupby('cell_key')['ais_deseas'].diff()

    ais = ais[['cell_key', 'yyyymm', 'eez_id', 'd_ais']].dropna(subset=['d_ais']).copy()
    ais_cells = set(ais['cell_key'].unique())
    ais_eezs = set(ais['eez_id'].unique())
    pr(f"  Final: {len(ais):,} rows, {len(ais_cells):,} cells ({time()-t0:.0f}s)")
    gc.collect()
    return ais, ais_cells, ais_eezs


# ============================================================
# Step 3: Stream cell_indices → compute DFI at filtered thresholds
# ============================================================
def stream_dfi(sar_lookups, ais_cells, ais_eezs, thresholds):
    """
    Stream cell_indices. For each filtered threshold, replace SAR counts
    and run compute_v2_for_month. Store cell-level DFI (float32) + EEZ aggregates.

    Returns: dict thresh → {cell_dfi: dict(cell_key → dict(ym → dfi)), eez_parts: list}
    """
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    pr(f"Streaming {len(files)} months...")
    t0 = time()
    ais_cell_arr = np.array(list(ais_cells))

    out = {t: {'cell_dfi': {}, 'eez_parts': []} for t in thresholds}

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(ais_eezs)].copy()
        if len(df) == 0: continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        yr = int(df['year'].iloc[0])
        ck = df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64)
        in_ais = np.isin(ck, ais_cell_arr)
        orig_ndf = df['n_detect_dark_fishing'].values.copy()

        for thresh in thresholds:
            # Replace SAR dark fishing counts with filtered counts
            lookup = sar_lookups[thresh]
            keys = ck * 1000000 + ym
            new_ndf = np.array([lookup.get(int(k), 0) for k in keys], dtype=float)
            df['n_detect_dark_fishing'] = new_ndf

            # Run standard V2 pipeline
            v = compute_v2_for_month(df)

            # Store cell-level DFI for AIS cells
            for j in np.where(in_ais)[0]:
                key = int(ck[j])
                dfi_val = float(v['dfi_v2'][j])
                if key not in out[thresh]['cell_dfi']:
                    out[thresh]['cell_dfi'][key] = {}
                out[thresh]['cell_dfi'][key][ym] = dfi_val

            # EEZ-month aggregates (offshore only)
            shore = df['shore_band'].values
            offshore = np.array([s == '100km+' for s in shore])
            dfi_off = v['dfi_v2'][offshore]
            sar_off = v['sar_rate_raw'][offshore]
            eez_off = df['eez_id'].values[offshore]
            for eid in np.unique(eez_off[np.isfinite(eez_off)]):
                em = eez_off == eid
                d = dfi_off[em]; s = sar_off[em]
                out[thresh]['eez_parts'].append({
                    'eez_id': int(eid), 'year': yr, 'yyyymm': ym,
                    'dfi_mean': float(np.nanmean(d)) if np.isfinite(d).any() else np.nan,
                    'sar_rate_mean': float(np.nanmean(s)) if np.isfinite(s).any() else np.nan,
                })

            # Restore original counts for next threshold
            df['n_detect_dark_fishing'] = orig_ndf

        del df
        if (i+1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    pr(f"Streaming done ({time()-t0:.0f}s)")
    return out


# ============================================================
# Panel A: Displacement (cell-level distributed lag)
# ============================================================
def run_displacement(ais_panel, cell_dfi):
    """Section 4 spec: ΔAIS ~ Σ β_k * surge(t-k) + AR(1), cell FE absorbed."""
    t0 = time()

    # Build surge indicators per cell: DFI > within-cell median
    # Merge DFI onto AIS panel
    ais_panel = ais_panel.copy()
    ais_panel['dfi'] = np.nan
    for ck, ym_dfi in cell_dfi.items():
        mask = ais_panel['cell_key'] == ck
        if not mask.any(): continue
        yms = ais_panel.loc[mask, 'yyyymm'].values
        ais_panel.loc[mask, 'dfi'] = [ym_dfi.get(int(ym), np.nan) for ym in yms]

    # Within-cell median → surge
    med = ais_panel.groupby('cell_key')['dfi'].transform('median')
    ais_panel['surge'] = np.where(ais_panel['dfi'].notna(), (ais_panel['dfi'] > med).astype(float), np.nan)

    n_surge = int(ais_panel['surge'].sum())
    n_obs = int(ais_panel['surge'].notna().sum())
    pr(f"  Surge events: {n_surge:,} / {n_obs:,} ({n_surge/max(n_obs,1)*100:.1f}%)")

    # Lag/lead indicators
    ais_panel = ais_panel.sort_values(['cell_key', 'yyyymm'])
    for name, shift in [('lead2',-2),('lead1',-1),('surge_k0',0),('lag1',1),('lag2',2),('lag3',3)]:
        ais_panel[name] = ais_panel['surge'] if shift == 0 else ais_panel.groupby('cell_key')['surge'].shift(shift)

    # AR(1)
    ais_panel['d_ais_lag1'] = ais_panel.groupby('cell_key')['d_ais'].shift(1)

    # Drop incomplete rows
    cols = ['lead2','lead1','surge_k0','lag1','lag2','lag3','d_ais_lag1','d_ais','eez_id']
    panel = ais_panel.dropna(subset=cols)
    pr(f"  Regression panel: {len(panel):,} rows, {panel['cell_key'].nunique():,} cells, "
       f"{panel['eez_id'].nunique()} EEZs")

    if len(panel) < 1000: return {}

    y = panel['d_ais'].values
    X = np.column_stack([
        np.ones(len(y)),
        panel['lead2'].values, panel['lead1'].values,
        panel['surge_k0'].values, panel['lag1'].values,
        panel['lag2'].values, panel['lag3'].values,
        panel['d_ais_lag1'].values,
    ])
    eez = panel['eez_id'].values.astype(float)
    r = ols_cluster(y, X, eez)

    if r is None: return {}
    labels = ['const','k=-2','k=-1','k=0','k=1','k=2','k=3','ar1']
    results = {lab: {'beta': r['beta'][i], 'se': r['se'][i], 't': r['t'][i]}
               for i, lab in enumerate(labels)}
    pr(f"  Surge(k=0): β={r['beta'][3]:.4f} (t={r['t'][3]:.2f}{sig(r['t'][3])}), "
       f"Lag1: β={r['beta'][4]:.4f} (t={r['t'][4]:.2f}{sig(r['t'][4])}), "
       f"n={r['n']:,}, G={r['G']} ({time()-t0:.0f}s)")
    return results


# ============================================================
# Panel B: Welfare (species-level DD)
# ============================================================
def run_welfare(eez_year_dfi):
    sau = pd.read_parquet(SAU_FILE)
    merged = sau.merge(eez_year_dfi, left_on=['MRGID','year'], right_on=['eez_id','year'], how='inner')
    merged = merged.dropna(subset=['dfi'])
    eez_lk = pd.read_parquet(EEZ_FILE, columns=['eez_id','iso_sov']).drop_duplicates('eez_id')
    merged = merged.merge(eez_lk.rename(columns={'eez_id':'mrgid_eez','iso_sov':'iso3'}),
                          left_on='MRGID', right_on='mrgid_eez', how='left')
    sub = merged[merged['iso3'].str[:3].isin(TIER1_ISO3)].copy()
    n_eez = sub['MRGID'].nunique()
    pr(f"  Welfare: {len(sub):,} obs, {n_eez} EEZs")
    if n_eez < 3: return {}

    results = {}
    for olabel, ocol in [('catch','catch_tonnes'),('price','price_usd_per_tonne'),('revenue','landed_value_usd')]:
        df = sub.dropna(subset=[ocol,'dfi','is_iuu_target']).copy()
        if olabel == 'price':
            df = df[df[ocol] > 0].copy(); df['log_y'] = np.log(df[ocol])
        else:
            df['log_y'] = np.log1p(df[ocol].clip(lower=0))
        if len(df) < 100: continue

        y = df['log_y'].values.astype(float)
        dwf = df['is_iuu_target'].astype(float).values
        dark = df['dfi'].values.astype(float)
        interaction = dwf * dark
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)

        for _ in range(10):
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
            results[olabel] = {'beta': r['beta'][2], 'se': r['se'][2], 't': r['t'][2], 'n': r['n'], 'G': r['G']}
            pr(f"    {olabel}: β₃={r['beta'][2]:.3f} (t={r['t'][2]:.2f}{sig(r['t'][2])})")
    return results


# ============================================================
# Panel C: Enforcement
# ============================================================
def run_enforcement(eez_year_sar):
    if not os.path.exists(ENF_FILE):
        pr("  Enforcement panel not found"); return {}
    cp = pd.read_parquet(ENF_FILE)
    eez_lk = pd.read_parquet(EEZ_FILE, columns=['eez_id','iso_sov']).drop_duplicates('eez_id')
    ep = eez_year_sar.merge(eez_lk, on='eez_id', how='left')
    country = ep.groupby('iso_sov')['sar_rate'].mean().reset_index().rename(columns={'iso_sov':'iso3'})
    valid = country['sar_rate'].notna()
    country.loc[valid, 'rank_sar'] = country.loc[valid, 'sar_rate'].rank(pct=True)
    merged = cp.merge(country[['iso3','rank_sar']], on='iso3', how='inner')
    geo = (pd.read_parquet(EEZ_FILE, columns=['eez_id','iso_sov','cell_ll_lat'])
           .groupby('iso_sov')['cell_ll_lat'].mean().abs().reset_index()
           .rename(columns={'iso_sov':'iso3','cell_ll_lat':'abs_lat'}))
    merged = merged.merge(geo, on='iso3', how='left')
    sub = merged.dropna(subset=['rank_sar','abs_lat'])

    results = {}
    for label, col in [('rol','rule_of_law'),('coc','control_of_corruption')]:
        if col not in sub.columns: continue
        s = sub.dropna(subset=[col])
        if len(s) < 15: continue
        y = s['rank_sar'].values
        X = np.column_stack([np.ones(len(y)), s[col].values, s['abs_lat'].values])
        r = ols_hc3(y, X)
        if r:
            results[label] = {'beta': r['beta'][1], 'se': r['se'][1], 't': r['t'][1], 'n': r['n']}
            pr(f"    {label}: β={r['beta'][1]:.3f} (t={r['t'][1]:.2f}{sig(r['t'][1])})")
    spend_col = next((c for c in ['log_enf_usd','enforcement_spending_log'] if c in sub.columns), None)
    if spend_col:
        s = sub.dropna(subset=[spend_col])
        if len(s) >= 15:
            y = s['rank_sar'].values
            X = np.column_stack([np.ones(len(y)), s[spend_col].values, s['abs_lat'].values])
            r = ols_hc3(y, X)
            if r:
                results['spend'] = {'beta': r['beta'][1], 'se': r['se'][1], 't': r['t'][1], 'n': r['n']}
                pr(f"    spend: β={r['beta'][1]:.3f} (t={r['t'][1]:.2f}{sig(r['t'][1])})")
    return results


# ============================================================
# Main
# ============================================================
def main():
    t_start = time()

    # === BASELINE: use existing data ===
    pr("=" * 60)
    pr("BASELINE (3-sensor DFI) — from existing data")
    pr("=" * 60)

    baseline_disp = {
        'k=0': {'beta': -0.022, 'se': 0.003, 't': -7.33},
        'k=1': {'beta': -0.019, 'se': 0.002, 't': -9.50},
    }
    pr("  Displacement: from Table 1")

    off_dfi = pd.read_parquet(OFFSHORE_DFI)
    off_annual = (off_dfi[off_dfi['year'].isin([2017,2018,2019])]
                  .groupby(['eez_id','year']).agg(dfi=('dfi_v2_mean','mean')).reset_index())
    baseline_welfare = run_welfare(off_annual)

    off_sar = off_dfi.groupby(['eez_id','year']).agg(sar_rate=('sar_rate_mean','mean')).reset_index()
    baseline_enf = run_enforcement(off_sar)
    del off_dfi, off_annual, off_sar; gc.collect()

    # === FILTERED THRESHOLDS ===
    thresholds = [24, 100]
    sar_lookups = load_filtered_sar_counts(thresholds)
    ais_panel, ais_cells, ais_eezs = preprocess_ais()

    # Stream cell_indices → rebuild DFI with filtered SAR
    streamed = stream_dfi(sar_lookups, ais_cells, ais_eezs, thresholds)
    del sar_lookups; gc.collect()

    # Run regressions per threshold (sequentially to save memory)
    filtered_results = {}
    for thresh in thresholds:
        pr(f"\n{'=' * 60}")
        pr(f"SAR ≥ {thresh}m — regressions")
        pr(f"{'=' * 60}")

        data = streamed[thresh]

        # Panel A: displacement
        disp = run_displacement(ais_panel, data['cell_dfi'])

        # Panel B: welfare
        eez_df = pd.DataFrame(data['eez_parts'])
        eez_annual = (eez_df[eez_df['year'].isin([2017,2018,2019])]
                      .groupby(['eez_id','year']).agg(dfi=('dfi_mean','mean')).reset_index())
        welfare = run_welfare(eez_annual)

        # Panel C: enforcement
        eez_sar = eez_df.groupby(['eez_id','year']).agg(sar_rate=('sar_rate_mean','mean')).reset_index()
        enforcement = run_enforcement(eez_sar)

        filtered_results[thresh] = {'disp': disp, 'welfare': welfare, 'enforcement': enforcement}

        # Free this threshold's cell-level data
        del data['cell_dfi']; gc.collect()

    del ais_panel, streamed; gc.collect()

    # === PRINT TABLE ===
    all_results = {
        0: {'disp': baseline_disp, 'welfare': baseline_welfare, 'enforcement': baseline_enf},
        24: filtered_results[24], 100: filtered_results[100],
    }

    pr(f"\n\n{'=' * 80}")
    pr("TABLE 14: Headline Results Under SAR Vessel Length Restrictions")
    pr(f"{'=' * 80}")

    def fmt(r, key):
        if not r or key not in r: return '  ---  ', '       '
        b, se, t = r[key]['beta'], r[key]['se'], r[key]['t']
        return f"{b:+.3f}{sig(t):3s}", f"({se:.3f})"

    pr(f"\n{'':30s} {'Baseline (DFI)':>16s} {'SAR >= 24m':>16s} {'SAR >= 100m':>16s}")
    pr("-" * 80)
    pr("Panel A: Displacement")
    for lab, key in [('  Surge (k=0)', 'k=0'), ('  Lag 1 (k=1)', 'k=1')]:
        row = f"{lab:30s}"
        for t in [0, 24, 100]:
            b, _ = fmt(all_results[t]['disp'], key); row += f" {b:>16s}"
        pr(row)
        row2 = f"{'':30s}"
        for t in [0, 24, 100]:
            _, se = fmt(all_results[t]['disp'], key); row2 += f" {se:>16s}"
        pr(row2)

    pr("\nPanel B: Welfare (beta_3)")
    for lab, key in [('  log(Catch)', 'catch'), ('  log(Price)', 'price'), ('  log(Revenue)', 'revenue')]:
        row = f"{lab:30s}"
        for t in [0, 24, 100]:
            b, _ = fmt(all_results[t]['welfare'], key); row += f" {b:>16s}"
        pr(row)
        row2 = f"{'':30s}"
        for t in [0, 24, 100]:
            _, se = fmt(all_results[t]['welfare'], key); row2 += f" {se:>16s}"
        pr(row2)

    pr("\nPanel C: Enforcement")
    for lab, key in [('  Rule of Law', 'rol'), ('  Ctrl Corruption', 'coc'), ('  Spending', 'spend')]:
        row = f"{lab:30s}"
        for t in [0, 24, 100]:
            b, _ = fmt(all_results[t]['enforcement'], key); row += f" {b:>16s}"
        pr(row)
        row2 = f"{'':30s}"
        for t in [0, 24, 100]:
            _, se = fmt(all_results[t]['enforcement'], key); row2 += f" {se:>16s}"
        pr(row2)

    pr(f"\nTotal time: {time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
