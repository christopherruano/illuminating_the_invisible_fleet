#!/usr/bin/env python3
"""
Offshore ≥100km robustness — CORRECT specifications:
  1. Cell-level displacement (matching original 599K-cell spec)
  2. Price channel with SAR rate (matching SAR-only triple-star spec)
  3. Moratorium with SAR rate (matching original spec)
"""
import pandas as pd
import numpy as np
import os, sys
from time import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def pr(*a, **kw): print(*a, **kw, flush=True)


# ── OLS helpers ──────────────────────────────────────────────
def ols_cluster(y, X, clusters):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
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
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n, 'G': G}


def ols_hc1(y, X):
    """OLS with HC1 robust SE."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    S = Xv.T @ (Xv * (e**2)[:, None])
    V = (n / (n - k)) * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n}


def sig(t):
    return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''


# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════
t0 = time()
pr("Loading data...")

# Cell-level displacement data (pre-computed surge lags + AIS z-scores)
cell = pd.read_parquet(os.path.join(ROOT, 'cell_ais_dfi_merged.parquet'))
pr(f"  Cell data: {cell.shape}, {cell['eez_id'].nunique()} EEZs")

# Shore distance lookup — offset encoding: i_lat = round(lat*10) + 900, i_lon = round(lon*10) + 1800
shore = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_distance_to_shore.parquet'))
shore['i_lat'] = (shore['cell_ll_lat'] * 10).round(0).astype(int) + 900
shore['i_lon'] = (shore['cell_ll_lon'] * 10).round(0).astype(int) + 1800
shore_lk = shore[['i_lat', 'i_lon', 'distance_to_shore_km']].drop_duplicates(['i_lat', 'i_lon'])
pr(f"  Shore lookup: {len(shore_lk):,} cells")

# Join shore distance to cell data
cell = cell.merge(shore_lk, on=['i_lat', 'i_lon'], how='left')
pr(f"  Shore join: {cell['distance_to_shore_km'].notna().sum():,} / {len(cell):,} matched")
pr(f"  ≥100km cells: {(cell['distance_to_shore_km'] >= 100).sum():,} rows")

# EEZ-month panels (all cells + offshore)
off = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_offshore_eez_month.parquet'))
allp = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
for col_old, col_new in [('dfi_v2_fixed_mean', 'dfi_v2_mean'), ('sar_rate_raw_mean', 'sar_rate_mean')]:
    if col_old in allp.columns and col_new not in allp.columns:
        allp = allp.rename(columns={col_old: col_new})

ais_eez = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'),
                           columns=['eez_id', 'year', 'month', 'ais_fishing_hours'])
ais_eez = ais_eez.rename(columns={'ais_fishing_hours': 'ais_hours'})
ais_eez['eez_id'] = ais_eez['eez_id'].astype(float)
ais_eez['yyyymm'] = ais_eez['year'].astype(int) * 100 + ais_eez['month'].astype(int)

pr(f"  Loaded in {time()-t0:.1f}s\n")


# ══════════════════════════════════════════════════════════════
# HEADLINE 1: CELL-LEVEL DISPLACEMENT
# ══════════════════════════════════════════════════════════════
pr("═"*72)
pr("HEADLINE 1: CELL-LEVEL DISPLACEMENT  (Δais_z ~ surge_lag{k}_bin)")
pr("═"*72)

def run_cell_displacement(df, label, max_lag=5):
    """Matches original: OLS with intercept, surge_lag{k}_bin, HC1 SE."""
    pr(f"\n  {label}")
    pr(f"  Cells: {df[['i_lat','i_lon']].drop_duplicates().shape[0]:,}, "
       f"Rows: {len(df):,}, EEZs: {df['eez_id'].nunique()}")
    pr(f"  {'Lag':>5} {'β':>10} {'SE(HC1)':>10} {'t':>10} {'n':>12}")
    pr(f"  {'-'*50}")
    results = []
    for lag in range(1, max_lag + 1):
        scol = f'surge_lag{lag}'
        bcol = scol + '_bin' if scol + '_bin' in df.columns else scol
        if bcol not in df.columns:
            # Compute bin from raw: above EEZ median
            if scol in df.columns:
                eez_med = df.groupby('eez_id')[scol].median().to_dict()
                df[bcol + '_bin'] = (df[scol] > df['eez_id'].map(eez_med)).astype(float)
                df.loc[df[scol].isna(), bcol + '_bin'] = np.nan
                bcol = bcol + '_bin'
            else:
                continue

        valid = df[['d_ais_z', bcol]].dropna()
        if len(valid) < 100:
            continue
        y = valid['d_ais_z'].values
        x = valid[bcol].values
        X = np.column_stack([x, np.ones(len(x))])
        r = ols_hc1(y, X)
        b, se, t = r['beta'][0], r['se'][0], r['t'][0]
        pr(f"  {lag:>5} {b:>+10.5f} {se:>10.5f} {t:>+10.2f}{sig(t)} {r['n']:>12,}")
        results.append({'lag': lag, 'beta': b, 'se': se, 't': t, 'n': r['n']})
    return results

# All cells
r_all = run_cell_displacement(cell, "ALL CELLS")

# ≥100km only
cell_off = cell[cell['distance_to_shore_km'] >= 100].copy()
r_off = run_cell_displacement(cell_off, "OFFSHORE (≥100km)")

# Also try ≥50km to see the gradient
cell_50 = cell[cell['distance_to_shore_km'] >= 50].copy()
r_50 = run_cell_displacement(cell_50, "≥50km")


# ══════════════════════════════════════════════════════════════
# HEADLINE 2: PRICE CHANNEL — SAR RATE (not DFI V2)
# ══════════════════════════════════════════════════════════════
pr("\n" + "═"*72)
pr("HEADLINE 2: PRICE CHANNEL  (DD with SAR rate, Tier 1)")
pr("═"*72)

def run_price_sar(panel, label, dark_col='sar_rate_mean'):
    """DD: log(Y) = β₁DWF + β₂Dark + β₃(DWF×Dark) + EEZ_FE + Year_FE.
    Uses SAR rate as dark measure (matching SAR-only robustness spec)."""
    v2_ann = panel[panel['year'].isin([2017, 2018, 2019])].copy()
    annual = v2_ann.groupby(['eez_id', 'year']).agg(
        dark_measure=(dark_col, 'mean'),
        dfi_v2_mean=('dfi_v2_mean', 'mean'),
        n_cells=('n_cells', 'mean'),
    ).reset_index()

    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    mg = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                   how='left', suffixes=('', '_panel'))

    TIER1 = {
        'AUT','BEL','BGR','HRV','CYP','CZE','DNK','EST','FIN','FRA','DEU',
        'GRC','HUN','IRL','ITA','LVA','LTU','LUX','MLT','NLD','POL','PRT',
        'ROU','SVK','SVN','ESP','SWE','NOR','ISL','GBR','USA','CAN','JPN',
        'KOR','AUS','NZL',
    }
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    mg = mg.merge(eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
                  left_on='MRGID', right_on='eez_lk', how='left')
    tier1 = mg[mg['iso3'].str[:3].isin(TIER1)].copy()

    pr(f"\n  {label}")
    pr(f"  {'Outcome':<10} {'β₃':>10} {'SE':>10} {'t':>10} {'n':>8} {'G':>5}")
    pr(f"  {'-'*50}")

    results = {}
    for out_col, out_label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        df = tier1.dropna(subset=[out_col, 'dark_measure', 'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            pr(f"  {out_label:<10} INSUFFICIENT DATA ({len(df)} rows)")
            continue

        dwf = df['is_iuu_target'].astype(float).values.copy()
        dark = df['dark_measure'].values.astype(float).copy()
        y = df[out_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction = dwf * dark

        for _ in range(5):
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
            b3, se3, t3 = r['beta'][2], r['se'][2], r['t'][2]
            pr(f"  {out_label:<10} {b3:>+10.4f} {se3:>10.4f} {t3:>+10.2f}{sig(t3)} {r['n']:>8,} {r['G']:>5}")
            results[out_label] = {'beta': b3, 'se': se3, 't': t3, 'n': r['n'], 'G': r['G']}
    return results

# DFI V2 (composite) — all cells vs offshore
pr("\n  --- DFI V2 (composite) ---")
pc_v2_all = run_price_sar(allp, "ALL CELLS, DFI V2", dark_col='dfi_v2_mean')
pc_v2_off = run_price_sar(off, "OFFSHORE, DFI V2", dark_col='dfi_v2_mean')

# SAR rate — all cells vs offshore
pr("\n  --- SAR rate (single sensor) ---")
# Need to ensure sar_rate_mean exists and is non-null
allp_sar = allp.dropna(subset=['sar_rate_mean'])
off_sar = off.dropna(subset=['sar_rate_mean'])
pc_sar_all = run_price_sar(allp_sar, "ALL CELLS, SAR rate", dark_col='sar_rate_mean')
pc_sar_off = run_price_sar(off_sar, "OFFSHORE, SAR rate", dark_col='sar_rate_mean')

# z_sar (z-scored SAR) if available
if 'z_sar_mean' in allp.columns:
    pr("\n  --- SAR z-score ---")
    allp_zs = allp.dropna(subset=['z_sar_mean'])
    off_zs = off.dropna(subset=['z_sar_mean'])
    pc_zs_all = run_price_sar(allp_zs, "ALL CELLS, z_SAR", dark_col='z_sar_mean')
    pc_zs_off = run_price_sar(off_zs, "OFFSHORE, z_SAR", dark_col='z_sar_mean')


# ══════════════════════════════════════════════════════════════
# HEADLINE 3: MORATORIUM — SAR rate at ≥100km
# ══════════════════════════════════════════════════════════════
pr("\n" + "═"*72)
pr("HEADLINE 3: MORATORIUM SPILLOVER (SAR rate)")
pr("═"*72)

SCS_NEIGHBORS = [8484, 8322, 8483, 8492]

def run_moratorium_sar(panel, ais_df, label):
    """Within-SCS: SAR_rate ~ moratorium, EEZ+year FE, HC1 SE.
    Also DD: SCS×mora vs world."""
    scs = panel[panel['eez_id'].isin(SCS_NEIGHBORS)].copy()
    scs = scs.dropna(subset=['sar_rate_mean'])
    scs['moratorium'] = scs['month'].isin([6, 7, 8]).astype(float)

    if len(scs) == 0:
        pr(f"  {label}: NO SCS DATA")
        return None

    pr(f"\n  {label}")
    pr(f"  SCS panel: {len(scs)} rows, {scs['eez_id'].nunique()} EEZs")

    # Within-SCS, EEZ + year FE
    y = scs['sar_rate_mean'].values.copy()
    x = scs['moratorium'].values.copy()
    eez = scs['eez_id'].values
    yrs = scs['year'].values

    for _ in range(5):
        for eid in np.unique(eez):
            m = eez == eid
            y[m] -= y[m].mean(); x[m] -= x[m].mean()
        for yr in np.unique(yrs):
            m = yrs == yr
            y[m] -= y[m].mean(); x[m] -= x[m].mean()

    r_hc1 = ols_hc1(y, x.reshape(-1, 1))
    b, t = r_hc1['beta'][0], r_hc1['t'][0]
    pr(f"  SAR ~ mora (HC1):  β={b:+.6f}  t={t:+.2f}{sig(t)}  n={r_hc1['n']}")

    # Cluster-robust (4 EEZs — note: likely underpowered)
    r_cl = ols_cluster(y, x.reshape(-1, 1), eez)
    if r_cl:
        b, t = r_cl['beta'][0], r_cl['t'][0]
        pr(f"  SAR ~ mora (cl):   β={b:+.6f}  t={t:+.2f}{sig(t)}  G={r_cl['G']}")

    # AIS ~ moratorium
    scs_ais = scs.merge(ais_df[['eez_id', 'yyyymm', 'ais_hours']],
                        on=['eez_id', 'yyyymm'], how='inner')
    scs_ais['log_ais'] = np.log1p(scs_ais['ais_hours'].clip(lower=0))
    y_a = scs_ais['log_ais'].values.copy()
    x_a = scs_ais['moratorium'].values.copy()
    eez_a = scs_ais['eez_id'].values
    yrs_a = scs_ais['year'].values
    for _ in range(5):
        for eid in np.unique(eez_a):
            m = eez_a == eid
            y_a[m] -= y_a[m].mean(); x_a[m] -= x_a[m].mean()
        for yr in np.unique(yrs_a):
            m = yrs_a == yr
            y_a[m] -= y_a[m].mean(); x_a[m] -= x_a[m].mean()
    r_ais = ols_hc1(y_a, x_a.reshape(-1, 1))
    b, t = r_ais['beta'][0], r_ais['t'][0]
    pr(f"  AIS ~ mora (HC1):  β={b:+.5f}  t={t:+.2f}{sig(t)}  n={r_ais['n']}")

    # DD: SCS × moratorium vs world
    full = panel.dropna(subset=['sar_rate_mean']).copy()
    full['moratorium'] = full['month'].isin([6, 7, 8]).astype(float)
    full['is_scs'] = full['eez_id'].isin(SCS_NEIGHBORS).astype(float)
    full['scs_x_mora'] = full['is_scs'] * full['moratorium']

    y_dd = full['sar_rate_mean'].values.copy()
    mora_dd = full['moratorium'].values.copy()
    sxm_dd = full['scs_x_mora'].values.copy()
    eez_dd = full['eez_id'].values
    ym_dd = full['yyyymm'].values

    # EEZ + year-month FE
    for _ in range(5):
        for eid in np.unique(eez_dd):
            m = eez_dd == eid
            y_dd[m] -= y_dd[m].mean(); mora_dd[m] -= mora_dd[m].mean()
            sxm_dd[m] -= sxm_dd[m].mean()
        for ym in np.unique(ym_dd):
            m = ym_dd == ym
            y_dd[m] -= y_dd[m].mean(); mora_dd[m] -= mora_dd[m].mean()
            sxm_dd[m] -= sxm_dd[m].mean()

    X_dd = np.column_stack([sxm_dd, mora_dd])
    r_dd_hc1 = ols_hc1(y_dd, X_dd)
    b, t = r_dd_hc1['beta'][0], r_dd_hc1['t'][0]
    pr(f"  DD SAR ~ SCS×mora (HC1):  β={b:+.6f}  t={t:+.2f}{sig(t)}  n={r_dd_hc1['n']}")
    r_dd_cl = ols_cluster(y_dd, X_dd, eez_dd)
    if r_dd_cl:
        b, t = r_dd_cl['beta'][0], r_dd_cl['t'][0]
        pr(f"  DD SAR ~ SCS×mora (cl):   β={b:+.6f}  t={t:+.2f}{sig(t)}  G={r_dd_cl['G']}")

    return r_hc1

m_all = run_moratorium_sar(allp, ais_eez, "ALL CELLS")
m_off = run_moratorium_sar(off, ais_eez, "OFFSHORE (≥100km)")


# ══════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════
pr("\n\n" + "═"*72)
pr("SUMMARY: CORRECT SPECIFICATIONS, ALL vs ≥100km")
pr("═"*72)

pr("\n1. DISPLACEMENT (cell-level, lag 2):")
if len(r_all) >= 2 and len(r_off) >= 2:
    pr(f"   All:   β={r_all[1]['beta']:+.5f}  t={r_all[1]['t']:+.2f}{sig(r_all[1]['t'])}  n={r_all[1]['n']:,}")
    pr(f"   ≥100km: β={r_off[1]['beta']:+.5f}  t={r_off[1]['t']:+.2f}{sig(r_off[1]['t'])}  n={r_off[1]['n']:,}")

pr("\n2. PRICE CHANNEL (SAR rate, Tier 1):")
for out in ['Catch', 'Price', 'Revenue']:
    a = pc_sar_all.get(out, {})
    o = pc_sar_off.get(out, {})
    pr(f"   {out:<10} All: t={a.get('t',0):+.2f}{sig(a.get('t',0))}  "
       f"≥100km: t={o.get('t',0):+.2f}{sig(o.get('t',0))}")

pr(f"\nTotal time: {time()-t0:.0f}s")
