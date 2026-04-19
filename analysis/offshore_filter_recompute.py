#!/usr/bin/env python3
"""
Recompute DFI, displacement, and revenue using only cells >100km from shore.

Rationale: near-shore dark detections may capture local/artisanal fishing
(small boats that never carry AIS). Restricting to >100km ensures we
measure genuinely distant-water / industrial dark fishing only.

Outputs:
  - dfi_v2_offshore_eez_month.parquet (EEZ-month panel, >100km cells only)
  - Displacement regression comparison (all cells vs offshore)
  - Price channel comparison (all cells vs offshore)
  - Revenue impact comparison
"""
import pandas as pd
import numpy as np
import os, sys
from time import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'analysis', 'output')
os.makedirs(OUT, exist_ok=True)

def pr(*a, **kw): print(*a, **kw, flush=True)


# ===========================================================
# 1. Build offshore-only EEZ-month panel
# ===========================================================
def build_offshore_panel():
    """Stream cell indices, filter to shore_band=='100km+', compute V2, aggregate."""
    idx_dir = os.path.join(ROOT, 'cell_indices_month')
    files = sorted(f for f in os.listdir(idx_dir) if f.endswith('.parquet'))
    pr(f"Building OFFSHORE (>100km) EEZ-month panel from {len(files)} months...")
    t0 = time()
    parts = []
    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(idx_dir, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].notna()].copy()
        # --- OFFSHORE FILTER ---
        df = df[df['shore_band'] == '100km+'].copy()
        if len(df) == 0:
            continue
        v = compute_v2_for_month(df)
        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])
        tmp = pd.DataFrame({
            'eez_id': df['eez_id'].values,
            'v2': v['dfi_v2'],
            'sr': v['sar_rate_raw'],
            'zs': v['z_sar'],
        })
        agg = tmp.groupby('eez_id', sort=False).agg(
            dfi_v2_mean=('v2', 'mean'),
            sar_rate_mean=('sr', 'mean'),
            z_sar_mean=('zs', 'mean'),
            n_cells=('eez_id', 'size'),
        ).reset_index()
        agg['year'] = year
        agg['month'] = month
        agg['yyyymm'] = year * 100 + month
        parts.append(agg)
        del df, v, tmp, agg
        if (i + 1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    panel = pd.concat(parts, ignore_index=True)
    pr(f"Offshore panel: {panel.shape} ({panel['eez_id'].nunique()} EEZs, "
       f"{panel['yyyymm'].nunique()} months, {time()-t0:.0f}s)")
    return panel


# ===========================================================
# 2. Displacement regression (TWFE with alternating demeaning)
# ===========================================================
def twfe_ols(y, X, eez_ids, year_months):
    """Two-way FE via iterative projection, HC1 + clustered SE."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid].copy(), X[valid].copy()
    eez_v, ym_v = eez_ids[valid], year_months[valid]
    n, k = Xv.shape

    # Alternating demeaning (5 iterations)
    for _ in range(5):
        for eid in np.unique(eez_v):
            m = eez_v == eid
            yv[m] -= yv[m].mean()
            Xv[m] -= Xv[m].mean(axis=0)
        for ym in np.unique(ym_v):
            m = ym_v == ym
            yv[m] -= yv[m].mean()
            Xv[m] -= Xv[m].mean(axis=0)

    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)

    # HC1
    s2 = (e**2).sum() / (n - k)
    se_hc1 = np.sqrt(np.diag(XtX_inv) * s2 * n / (n - k))

    # Cluster-robust (EEZ)
    uids = np.unique(eez_v)
    G = len(uids)
    meat = np.zeros((k, k))
    for g in uids:
        m = eez_v == g
        score = Xv[m].T @ e[m]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V_cl = scale * XtX_inv @ meat @ XtX_inv
    se_cl = np.sqrt(np.diag(V_cl))

    return {'beta': beta, 'se_hc1': se_hc1, 'se_cl': se_cl,
            't_hc1': beta / se_hc1, 't_cl': beta / se_cl,
            'n': n, 'G': G}


def run_displacement(v2_panel, label=""):
    """Headline displacement: ΔAIS ~ surge_lag2 with TWFE."""
    # Load AIS from dedicated AIS panel
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'),
                          columns=['eez_id', 'year', 'month', 'ais_fishing_hours'])
    ais = ais.rename(columns={'ais_fishing_hours': 'ais_hours'})
    ais['eez_id'] = ais['eez_id'].astype(float)
    ais['yyyymm'] = ais['year'].astype(int) * 100 + ais['month'].astype(int)

    # Merge with V2 panel
    mg = v2_panel.merge(ais[['eez_id', 'yyyymm', 'ais_hours']],
                        on=['eez_id', 'yyyymm'], how='inner')
    mg = mg.sort_values(['eez_id', 'yyyymm']).copy()

    # Log AIS
    mg['log_ais'] = np.log1p(mg['ais_hours'].clip(lower=0))

    # Lag 2 surge: SAR rate > p50 at t-2
    mg['sar_rate_lag2'] = mg.groupby('eez_id')['sar_rate_mean'].shift(2)
    p50 = mg['sar_rate_mean'].quantile(0.5)
    mg['surge_lag2'] = (mg['sar_rate_lag2'] > p50).astype(float)

    # First difference
    mg['dlog_ais'] = mg.groupby('eez_id')['log_ais'].diff()

    mg = mg.dropna(subset=['dlog_ais', 'surge_lag2']).copy()

    y = mg['dlog_ais'].values
    X = mg['surge_lag2'].values.reshape(-1, 1)
    eez = mg['eez_id'].values
    ym = mg['yyyymm'].values

    r = twfe_ols(y, X, eez, ym)
    pr(f"\n{label} Displacement:")
    pr(f"  surge_lag2: β={r['beta'][0]:.4f}, t(cl)={r['t_cl'][0]:.2f}, "
       f"n={r['n']:,}, G={r['G']}")
    return r


# ===========================================================
# 3. Price channel (DD: DWF × Dark interaction)
# ===========================================================
def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE."""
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
    se[se == 0] = np.inf  # prevent division by zero
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n, 'G': G}


def run_price_channel(v2_offshore_panel, label=""):
    """DD: log(Y) = β₁·DWF + β₂·Dark + β₃·(DWF×Dark) + EEZ_FE + Year_FE."""
    # Build annual V2 from offshore panel (2017-2019 only for SAU)
    v2_ann = v2_offshore_panel[v2_offshore_panel['year'].isin([2017, 2018, 2019])].copy()
    annual = v2_ann.groupby(['eez_id', 'year']).agg(
        dfi_v2_mean=('dfi_v2_mean', 'mean'),
        sar_rate_mean=('sar_rate_mean', 'mean'),
        n_cells=('n_cells', 'mean'),
    ).reset_index()

    # Load SAU species panel
    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    panel = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                      how='left', suffixes=('_sau', '_off'))

    # Also load raw dark detection counts (not filtered) for SAR dark count
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    dd = dd[dd['year'].isin([2017, 2018, 2019])].copy()
    dd_ann = dd.groupby(['eez_id', 'year']).agg(
        sar_dark_annual=('sar_detect_dark_fishing', 'sum'),
    ).reset_index()
    panel = panel.merge(dd_ann, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                        how='left', suffixes=('', '_dd'))
    panel['log_sar_dark'] = np.log1p(panel['sar_dark_annual'].fillna(0))

    # Tier 1 filter — join EEZ lookup for ISO codes
    TIER1_ISO3 = {
        'AUT','BEL','BGR','HRV','CYP','CZE','DNK','EST','FIN','FRA','DEU',
        'GRC','HUN','IRL','ITA','LVA','LTU','LUX','MLT','NLD','POL','PRT',
        'ROU','SVK','SVN','ESP','SWE','NOR','ISL','GBR','USA','CAN','JPN',
        'KOR','AUS','NZL',
    }
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    panel = panel.merge(eez_lk.rename(columns={'eez_id': 'eez_lk_id', 'iso_sov': 'iso3_eez'}),
                        left_on='MRGID', right_on='eez_lk_id', how='left')
    panel['tier1'] = panel['iso3_eez'].str[:3].isin(TIER1_ISO3)

    outcomes = [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]

    # Run on Tier 1 with offshore DFI V2
    pr(f"\n{label} Price Channel (Tier 1, Offshore DFI V2):")
    pr(f"  {'Outcome':<10} {'β₃':>10} {'SE':>10} {'t':>10} {'n':>8} {'G':>5}")
    pr(f"  {'-'*50}")
    results = {}
    tier1 = panel[panel['tier1'] == True].copy()
    for out_col, out_label in outcomes:
        df = tier1.dropna(subset=[out_col, 'dfi_v2_mean', 'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            pr(f"  {out_label:<10} INSUFFICIENT DATA")
            continue
        dwf = df['is_iuu_target'].astype(float).values
        dark = df['dfi_v2_mean'].values.astype(float)
        y = df[out_col].values.astype(float)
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
            sig = '***' if abs(t3)>3.29 else '**' if abs(t3)>2.58 else '*' if abs(t3)>1.96 else ''
            pr(f"  {out_label:<10} {b3:>+10.4f} {se3:>10.4f} {t3:>+10.2f}{sig} {r['n']:>8,} {r['G']:>5}")
            results[out_label] = {'beta': b3, 'se': se3, 't': t3, 'n': r['n'], 'G': r['G']}
    return results


# ===========================================================
# 4. Revenue impact with offshore DFI
# ===========================================================
def compute_revenue_impact(price_results, v2_offshore_panel):
    """
    Revenue impact using offshore DFI, same methodology as price_channel.py.
    Uses β₃ from Tier 1 catch regression × SAU catch baseline.
    """
    if 'Catch' not in price_results:
        pr("  No catch coefficient — skipping revenue impact.")
        return

    beta_catch = price_results['Catch']['beta']
    se_catch = price_results['Catch']['se']

    # SAU catch + revenue by EEZ (annual average 2017-2019)
    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    # Get total catch and revenue by EEZ-year
    # SAU uses landed_value_usd, compute revenue from catch * price
    sau['revenue_usd'] = sau['catch_tonnes'] * sau['price_usd_per_tonne']
    eez_yr = sau.groupby(['MRGID', 'year']).agg(
        total_catch=('catch_tonnes', 'sum'),
        total_revenue=('revenue_usd', 'sum'),
    ).reset_index()
    eez_avg = eez_yr.groupby('MRGID').agg(
        catch_baseline=('total_catch', 'mean'),
        rev_baseline=('total_revenue', 'mean'),
    ).reset_index()

    # Mean offshore DFI by EEZ
    v2_mean = v2_offshore_panel.groupby('eez_id')['dfi_v2_mean'].mean().reset_index()
    v2_mean.columns = ['eez_id', 'offshore_dfi_mean']

    eez_avg = eez_avg.merge(v2_mean, left_on='MRGID', right_on='eez_id', how='left')

    # Revenue impact per EEZ: pct_change = exp(β₃ × DFI) - 1
    eez_avg['pct_change_catch'] = np.exp(beta_catch * eez_avg['offshore_dfi_mean'].fillna(0)) - 1
    eez_avg['catch_loss_annual'] = eez_avg['catch_baseline'] * eez_avg['pct_change_catch']
    # Use revenue proportional to catch change
    eez_avg['rev_loss_annual'] = eez_avg['rev_baseline'] * eez_avg['pct_change_catch']

    total_catch_loss = eez_avg['catch_loss_annual'].sum()
    total_rev_loss = eez_avg['rev_loss_annual'].sum()

    pr(f"\n  OFFSHORE Revenue Impact (β₃={beta_catch:.3f} ± {se_catch:.3f}):")
    pr(f"  Total catch impact: {total_catch_loss/1e6:+.2f}M tonnes/yr")
    pr(f"  Total revenue impact: ${total_rev_loss/1e9:+.2f}B/yr")

    # Range with ±1 SE
    for mult, label in [(beta_catch - se_catch, 'Lower (β-1SE)'),
                         (beta_catch + se_catch, 'Upper (β+1SE)')]:
        pct = np.exp(mult * eez_avg['offshore_dfi_mean'].fillna(0)) - 1
        rev = (eez_avg['rev_baseline'] * pct).sum()
        pr(f"    {label}: ${rev/1e9:+.2f}B/yr")

    return eez_avg


# ===========================================================
# MAIN
# ===========================================================
if __name__ == '__main__':
    t0 = time()

    # 1. Build offshore panel
    offshore_path = os.path.join(ROOT, 'dfi_v2_offshore_eez_month.parquet')
    if os.path.exists(offshore_path):
        pr(f"Loading cached offshore panel: {offshore_path}")
        off = pd.read_parquet(offshore_path)
        pr(f"  {off.shape}, {off['eez_id'].nunique()} EEZs, {off['yyyymm'].nunique()} months")
    else:
        off = build_offshore_panel()
        off.to_parquet(offshore_path, index=False)
        pr(f"  Saved: {offshore_path}")

    # Also load the all-cells panel for comparison
    all_path = os.path.join(ROOT, 'dfi_v2_eez_month.parquet')
    allp = pd.read_parquet(all_path)
    # Standardize column names to match offshore panel
    if 'dfi_v2_fixed_mean' in allp.columns and 'dfi_v2_mean' not in allp.columns:
        allp = allp.rename(columns={'dfi_v2_fixed_mean': 'dfi_v2_mean',
                                     'sar_rate_raw_mean': 'sar_rate_mean'})

    # 2. Displacement comparison
    pr("\n" + "=" * 70)
    pr("DISPLACEMENT: All Cells vs Offshore (>100km)")
    pr("=" * 70)
    r_all = run_displacement(allp, label="ALL CELLS")
    r_off = run_displacement(off, label="OFFSHORE")

    pr(f"\n  Comparison:")
    pr(f"  All cells:  β={r_all['beta'][0]:.4f}, t(cl)={r_all['t_cl'][0]:.2f}, n={r_all['n']:,}")
    pr(f"  Offshore:   β={r_off['beta'][0]:.4f}, t(cl)={r_off['t_cl'][0]:.2f}, n={r_off['n']:,}")

    # 3. Price channel comparison
    pr("\n" + "=" * 70)
    pr("PRICE CHANNEL: All Cells vs Offshore (>100km)")
    pr("=" * 70)
    price_off = run_price_channel(off, label="OFFSHORE")

    # 4. Revenue impact
    pr("\n" + "=" * 70)
    pr("REVENUE IMPACT: Offshore DFI")
    pr("=" * 70)
    rev_off = compute_revenue_impact(price_off, off)

    pr(f"\nTotal time: {time()-t0:.0f}s")
