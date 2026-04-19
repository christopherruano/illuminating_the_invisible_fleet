#!/usr/bin/env python3
"""
Strong-sensor headline replication.

Reruns all headline analyses using the strong-sensor DFI V2 panel
(pure-VIIRS cells → NaN) and compares with original V2 results.

Console output only — diagnostic comparison, no figures or saved parquets.

Sections:
  1. Price channel (main DD, Tier 1, non-Tier 1, dose response, placebo,
     developed/developing, shore-band)
  2. EEZ-month displacement (confirmation)
  3. Moratorium spillover (SCS neighbors)
  4. Revenue impacts (recalculated with strong-sensor coefficients)
  5. Causal identification (lag profile + permutation)
"""
import pandas as pd
import numpy as np
import os
from time import time
from scipy import stats as sp_stats
import warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pr(*a, **kw):
    print(*a, **kw, flush=True)


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# =====================================================================
# Helpers — OLS, DD, dose-response, placebo, TWFE
# =====================================================================

def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE (Cameron-Miller sandwich)."""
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


def run_dd(panel, dark_col, outcome_col, label=''):
    """
    DD interaction: log(Y) = b1*DWF + b2*Dark + b3*(DWF*Dark) + EEZ_FE + Year_FE.

    Returns dict with b3 (the interaction coefficient of interest).
    """
    df = panel.dropna(subset=[outcome_col, dark_col, 'is_iuu_target', 'MRGID']).copy()
    if len(df) < 100:
        return None
    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)
    # Form interaction from RAW variables BEFORE demeaning (FWL)
    interaction = dwf * dark
    for _ in range(5):
        for eid in np.unique(eez):
            m = eez == eid
            y[m] -= y[m].mean()
            dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean()
            interaction[m] -= interaction[m].mean()
        for yv in np.unique(yr):
            m = yr == yv
            y[m] -= y[m].mean()
            dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean()
            interaction[m] -= interaction[m].mean()
    X = np.column_stack([dwf, dark, interaction])
    r = ols_cluster(y, X, eez)
    if r is None:
        return None
    return {
        'label': label,
        'beta': r['beta'][2], 't': r['t'][2], 'se': r['se'][2],
        'n': r['n'], 'G': r['G'],
    }


def dose_response(panel, dark_cont_col, outcome_col,
                  percentiles=(50, 60, 70, 75, 80, 90, 95)):
    """Threshold sweep: DWF x I(Dark > percentile)."""
    results = []
    df = panel.dropna(subset=[outcome_col, dark_cont_col,
                               'is_iuu_target', 'MRGID']).copy()
    for pct in percentiles:
        threshold = np.nanpercentile(df[dark_cont_col].values, pct)
        dark_binary = (df[dark_cont_col] > threshold).astype(float).values
        dwf = df['is_iuu_target'].astype(float).values.copy()
        y = df[outcome_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        db = dark_binary.copy()
        interaction = dwf * db
        for _ in range(5):
            for eid in np.unique(eez):
                m = eez == eid
                y[m] -= y[m].mean()
                dwf[m] -= dwf[m].mean()
                db[m] -= db[m].mean()
                interaction[m] -= interaction[m].mean()
            for yv in np.unique(yr):
                m = yr == yv
                y[m] -= y[m].mean()
                dwf[m] -= dwf[m].mean()
                db[m] -= db[m].mean()
                interaction[m] -= interaction[m].mean()
        X = np.column_stack([dwf, db, interaction])
        r = ols_cluster(y, X, eez)
        if r:
            results.append({'pct': pct, 'beta': r['beta'][2], 't': r['t'][2],
                            'se': r['se'][2], 'n': r['n']})
    return results


def placebo_test(panel, dark_col, outcome_col):
    """DWF vs non-DWF species within DWF EEZs."""
    dwf_eezs = panel.loc[panel['is_iuu_target'] == True, 'MRGID'].unique()
    sub = panel[panel['MRGID'].isin(dwf_eezs)].copy()
    results = {}
    for label, mask in [('DWF species', sub['is_iuu_target'] == True),
                        ('Non-DWF species', sub['is_iuu_target'] == False)]:
        df = sub[mask].dropna(subset=[outcome_col, dark_col, 'MRGID']).copy()
        if len(df) < 50:
            continue
        y = df[outcome_col].values.astype(float).copy()
        dark = df[dark_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        for _ in range(5):
            for eid in np.unique(eez):
                m = eez == eid
                y[m] -= y[m].mean()
                dark[m] -= dark[m].mean()
            for yv in np.unique(yr):
                m = yr == yv
                y[m] -= y[m].mean()
                dark[m] -= dark[m].mean()
        X = dark.reshape(-1, 1)
        r = ols_cluster(y, X, eez)
        if r:
            results[label] = {'beta': r['beta'][0], 't': r['t'][0],
                              'se': r['se'][0], 'n': r['n'], 'G': r['G']}
    return results


def demean_twfe(y, fe1, fe2, n_iter=20):
    """Alternating demeaning for two-way FE."""
    y = y.copy().astype(float)
    for _ in range(n_iter):
        m1 = pd.Series(y).groupby(fe1).transform('mean').values
        y -= m1
        m2 = pd.Series(y).groupby(fe2).transform('mean').values
        y -= m2
    return y


def twfe_ols(df, y_col, x_cols, fe1_col='eez_id', fe2_col='year',
             cluster_col='eez_id'):
    """Two-way FE OLS with clustered SEs."""
    work = df.dropna(subset=[y_col] + x_cols).copy()
    n = len(work)
    if n < 20:
        return None
    fe1 = work[fe1_col].values
    fe2 = work[fe2_col].values
    cluster = work[cluster_col].values
    y_dm = demean_twfe(work[y_col].values, fe1, fe2)
    X_dm = np.column_stack([demean_twfe(work[x].values, fe1, fe2)
                            for x in x_cols])
    betas = np.linalg.lstsq(X_dm, y_dm, rcond=None)[0]
    resid = y_dm - X_dm @ betas
    k = len(x_cols)
    XtX = X_dm.T @ X_dm
    try:
        bread = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        bread = np.linalg.pinv(XtX)
    clusters_unique = np.unique(cluster)
    G = len(clusters_unique)
    meat = np.zeros((k, k))
    for c in clusters_unique:
        m = cluster == c
        score = X_dm[m].T @ resid[m]
        meat += np.outer(score, score)
    dfc = (G / (G - 1)) * ((n - 1) / (n - k))
    V_cl = dfc * bread @ meat @ bread
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 0))
    results = {}
    for i, xc in enumerate(x_cols):
        t_cl = betas[i] / se_cl[i] if se_cl[i] > 1e-15 else np.nan
        p_cl = 2 * sp_stats.t.sf(abs(t_cl), df=max(G - 1, 1))
        results[xc] = {'beta': betas[i], 'se_cl': se_cl[i], 't_cl': t_cl,
                        'p_cl': p_cl, 'n': n, 'G': G}
    return results


# =====================================================================
# Tier 1 + development classification
# =====================================================================

TIER1 = {
    'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA',
    'DEU', 'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD',
    'POL', 'PRT', 'ROU', 'SVK', 'SVN', 'ESP', 'SWE',
    'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN', 'KOR', 'AUS', 'NZL',
}

DEVELOPED_ISO3 = {
    'AUS', 'AUT', 'BEL', 'CAN', 'CHE', 'CHL', 'CZE', 'DEU', 'DNK', 'ESP',
    'EST', 'FIN', 'FRA', 'GBR', 'GRC', 'HRV', 'HUN', 'IRL', 'ISL', 'ISR',
    'ITA', 'JPN', 'KOR', 'LTU', 'LUX', 'LVA', 'NLD', 'NOR', 'NZL', 'POL',
    'PRT', 'SVK', 'SVN', 'SWE', 'USA', 'URY', 'TWN', 'SGP', 'HKG', 'MAC',
    'BRN', 'KWT', 'QAT', 'SAU', 'ARE', 'BHR', 'OMN', 'TTO', 'PAN', 'CRI',
    'ANT', 'ABW', 'BMU', 'CYM', 'VGB', 'GUM', 'PRI', 'NCL', 'PYF', 'GRL',
}


# =====================================================================
# Panel builders
# =====================================================================

def build_v2_annual(panel_path, dd_path, label='strong'):
    """Load EEZ-month panel, merge dark counts, aggregate to annual 2017-2019."""
    v2 = pd.read_parquet(panel_path)
    v2 = v2[v2['year'].isin([2017, 2018, 2019])].copy()
    pr(f"  {label} monthly (2017-19): {v2.shape}")

    dd = pd.read_parquet(dd_path)
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    dd = dd[dd['year'].isin([2017, 2018, 2019])].copy()

    v2_dd = v2.merge(
        dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing',
            'total_dark_detections']],
        on=['eez_id', 'yyyymm'], how='left',
    )

    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in v2_dd.columns
               else 'dfi_v2_mean')
    sar_col = ('sar_rate_raw_mean' if 'sar_rate_raw_mean' in v2_dd.columns
               else 'sar_rate_mean')

    annual = v2_dd.groupby(['eez_id', 'year']).agg(
        dfi_v2_mean=(dfi_col, 'mean'),
        sar_rate_v2_mean=(sar_col, 'mean'),
        sar_dark_v2_annual=('sar_detect_dark_fishing', 'sum'),
        total_dark_v2_annual=('total_dark_detections', 'sum'),
        n_cells_v2=('n_cells', 'mean'),
    ).reset_index()

    annual['log_v2'] = np.log1p(annual['dfi_v2_mean'].clip(lower=0))
    annual['log_sar_dark_v2'] = np.log1p(annual['sar_dark_v2_annual'])
    annual['log_total_dark_v2'] = np.log1p(annual['total_dark_v2_annual'])

    pr(f"  {label} annual: {annual.shape}, {annual['eez_id'].nunique()} EEZs")
    return annual


def build_price_panel(panel_path, dd_path, label='strong'):
    """Build SAU species panel merged with V2 annual dark measures."""
    sau = pd.read_parquet(os.path.join(ROOT, 'prices',
                                        'sau_dfi_species_panel.parquet'))
    v2_ann = build_v2_annual(panel_path, dd_path, label=label)

    panel = sau.merge(v2_ann, left_on=['MRGID', 'year'],
                      right_on=['eez_id', 'year'],
                      how='left', suffixes=('_sau', '_v2'))

    # ISO3 for Tier 1 / development filtering
    eez_lk = pd.read_parquet(
        os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
        columns=['eez_id', 'iso_sov'],
    ).drop_duplicates('eez_id')
    panel = panel.merge(
        eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
        left_on='MRGID', right_on='eez_lk', how='left',
    )
    panel['is_tier1'] = panel['iso3'].str[:3].isin(TIER1)
    panel['is_developed'] = panel['iso3'].str[:3].isin(DEVELOPED_ISO3)

    pr(f"  Panel: {panel.shape}, {panel['MRGID'].nunique()} EEZs, "
       f"DWF obs: {panel['is_iuu_target'].sum()}, "
       f"V2 matched: {panel['dfi_v2_mean'].notna().sum()}")
    return panel


def build_displacement_panel(v2_path, ais_df):
    """Build EEZ-month panel with AIS z-scores, SAR surge, and DFI V2 lags."""
    v2 = pd.read_parquet(v2_path)
    v2['eez_id'] = v2['eez_id'].astype(float)

    pnl = v2.merge(ais_df[['eez_id', 'year', 'month', 'ais_fishing_hours']],
                    on=['eez_id', 'year', 'month'], how='inner')

    # AIS z-score within EEZ
    stats = pnl.groupby('eez_id')['ais_fishing_hours'].agg(['mean', 'std'])
    stats.columns = ['ais_mean', 'ais_std']
    stats['ais_std'] = stats['ais_std'].replace(0, np.nan)
    pnl = pnl.merge(stats, on='eez_id', how='left')
    pnl['ais_z'] = (pnl['ais_fishing_hours'] - pnl['ais_mean']) / pnl['ais_std']

    # SAR rate
    sar_col = ('sar_rate_raw_mean' if 'sar_rate_raw_mean' in pnl.columns
               else 'sar_rate_mean')
    pnl['sar_rate'] = pnl[sar_col]

    # DFI V2
    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in pnl.columns
               else 'dfi_v2_mean')
    pnl['dfi_v2'] = pnl[dfi_col]

    # Surge indicator (SAR rate above within-EEZ median)
    eez_sar_med = pnl.groupby('eez_id')['sar_rate'].median().to_dict()
    pnl['surge'] = (pnl['sar_rate'] > pnl['eez_id'].map(eez_sar_med)).astype(float)

    # First-difference AIS and lags
    pnl.sort_values(['eez_id', 'year', 'month'], inplace=True)
    pnl['d_ais_z'] = pnl.groupby('eez_id')['ais_z'].diff()
    pnl['d_ais_z_lag1'] = pnl.groupby('eez_id')['d_ais_z'].shift(1)
    for lag in [1, 2, 3]:
        pnl[f'surge_lag{lag}'] = pnl.groupby('eez_id')['surge'].shift(lag)
        pnl[f'sar_rate_lag{lag}'] = pnl.groupby('eez_id')['sar_rate'].shift(lag)
        pnl[f'dfi_v2_lag{lag}'] = pnl.groupby('eez_id')['dfi_v2'].shift(lag)
    pnl['surge_lead1'] = pnl.groupby('eez_id')['surge'].shift(-1)
    pnl['surge_lead2'] = pnl.groupby('eez_id')['surge'].shift(-2)
    pnl['dfi_v2_lead1'] = pnl.groupby('eez_id')['dfi_v2'].shift(-1)
    pnl['dfi_v2_lead2'] = pnl.groupby('eez_id')['dfi_v2'].shift(-2)

    return pnl


# =====================================================================
# Formatting helpers
# =====================================================================

def dd_row(pname, dlabel, olabel, r):
    """Format one DD result row."""
    if r is None:
        return f"{pname:<10} {dlabel:<16} {olabel:<8} {'FAILED':>10}"
    return (f"{pname:<10} {dlabel:<16} {olabel:<8} "
            f"{r['beta']:>+10.4f} {r['t']:>+8.2f}{sig(r['t']):<3} "
            f"{r['n']:>8,} {r['G']:>5}")


DD_HEADER = (f"{'Panel':<10} {'Measure':<16} {'Outcome':<8} "
             f"{'b3':>10} {'t':>8}    {'n':>8} {'G':>5}")
DD_SEP = "-" * 68


# =====================================================================
# Main
# =====================================================================

def main():
    t_start = time()

    strong_path = os.path.join(ROOT, 'dfi_v2_strong_eez_month.parquet')
    strong_off_path = os.path.join(ROOT, 'dfi_v2_strong_offshore_eez_month.parquet')
    orig_path = os.path.join(ROOT, 'dfi_v2_eez_month.parquet')
    dd_path = os.path.join(ROOT, 'dark_detections_eez_month.parquet')
    ais_path = os.path.join(ROOT, 'ais_eez_month.parquet')

    # Load AIS once (reused across sections)
    ais = pd.read_parquet(ais_path)
    ais['eez_id'] = ais['eez_id'].astype(float)

    # =================================================================
    # SECTION 1: PRICE CHANNEL
    # =================================================================
    pr("\n" + "=" * 80)
    pr("SECTION 1: PRICE CHANNEL — Strong-Sensor vs Original")
    pr("=" * 80)

    pr("\nBuilding price panels...")
    panel_strong = build_price_panel(strong_path, dd_path, 'strong')
    panel_orig = build_price_panel(orig_path, dd_path, 'original')

    outcomes = [('log_catch', 'Catch'), ('log_price', 'Price'),
                ('log_revenue', 'Revenue')]
    dark_measures = [
        ('dfi_v2_mean', 'DFI V2'),
        ('log_total_dark_v2', 'log(TotalDark)'),
        ('log_sar_dark_v2', 'log(SAR)'),
    ]

    # --- 1a. Main DD: Full sample ---
    pr("\n--- 1a. Main DD: Full Sample ---")
    pr(DD_HEADER)
    pr(DD_SEP)
    for pname, pnl in [('Strong', panel_strong), ('Original', panel_orig)]:
        for dark_col, dl in dark_measures:
            for out_col, ol in outcomes:
                r = run_dd(pnl, dark_col, out_col)
                pr(dd_row(pname, dl, ol, r))

    # --- 1b. Tier 1 ---
    pr("\n--- 1b. DD: Tier 1 (Mandatory Price Reporting) ---")
    pr(DD_HEADER)
    pr(DD_SEP)
    tier1_results = {}  # store strong DFI V2 results for revenue section
    for pname, pnl in [('Strong', panel_strong), ('Original', panel_orig)]:
        t1 = pnl[pnl['is_tier1']].copy()
        pr(f"  [{pname} Tier 1: {t1['MRGID'].nunique()} EEZs]")
        for dark_col, dl in dark_measures:
            for out_col, ol in outcomes:
                r = run_dd(t1, dark_col, out_col)
                pr(dd_row(pname, dl, ol, r))
                if pname == 'Strong' and dl == 'DFI V2' and r is not None:
                    tier1_results[ol] = r

    # --- 1c. Non-Tier 1 ---
    pr("\n--- 1c. DD: Non-Tier 1 ---")
    pr(DD_HEADER)
    pr(DD_SEP)
    for pname, pnl in [('Strong', panel_strong), ('Original', panel_orig)]:
        nt1 = pnl[~pnl['is_tier1']].copy()
        for out_col, ol in outcomes:
            r = run_dd(nt1, 'dfi_v2_mean', out_col)
            pr(dd_row(pname, 'DFI V2', ol, r))

    # --- 1d. Dose response ---
    pr("\n--- 1d. Dose Response (Tier 1, Strong Panel) ---")
    t1_strong = panel_strong[panel_strong['is_tier1']].copy()
    dr_col = 'total_dark_v2_annual'
    if dr_col not in t1_strong.columns or t1_strong[dr_col].isna().all():
        dr_col = 'sar_dark_v2_annual'
    pr(f"  Dark measure: {dr_col}")
    catch_dr = dose_response(t1_strong, dr_col, 'log_catch')
    rev_dr = dose_response(t1_strong, dr_col, 'log_revenue')
    price_dr = dose_response(t1_strong, dr_col, 'log_price')
    pr(f"\n{'Pct':>5} {'Catch b3':>12} {'t':>8}    "
       f"{'Price b3':>12} {'t':>8}    {'Rev b3':>12} {'t':>8}")
    pr("-" * 78)
    for c, p, r in zip(catch_dr, price_dr, rev_dr):
        pr(f"p{c['pct']:<4} {c['beta']:>+12.4f} {c['t']:>+8.2f}{sig(c['t']):<3} "
           f"{p['beta']:>+12.4f} {p['t']:>+8.2f}{sig(p['t']):<3} "
           f"{r['beta']:>+12.4f} {r['t']:>+8.2f}{sig(r['t'])}")

    # --- 1e. Placebo ---
    pr("\n--- 1e. Placebo (DWF vs Non-DWF Species) ---")
    for pname, pnl in [('Strong', panel_strong), ('Original', panel_orig)]:
        for dcol, dl in [('dfi_v2_mean', 'DFI V2'),
                         ('log_sar_dark_v2', 'log(SAR)')]:
            plc = placebo_test(pnl, dcol, 'log_catch')
            for label, r in plc.items():
                pr(f"  {pname} {dl} | {label}: "
                   f"b={r['beta']:+.4f} t={r['t']:+.2f}{sig(r['t'])} "
                   f"n={r['n']:,} G={r['G']}")

    # --- 1f. Developed vs Developing ---
    pr("\n--- 1f. Developed vs Developing (Strong Panel) ---")
    for dev_label, dev_mask in [('Developed', panel_strong['is_developed']),
                                ('Developing', ~panel_strong['is_developed'])]:
        sub = panel_strong[dev_mask].copy()
        n_eez = sub['MRGID'].nunique()
        n_dwf = sub.loc[sub['is_iuu_target'] == True, 'MRGID'].nunique()
        pr(f"  {dev_label}: {n_eez} EEZs, {n_dwf} with DWF exposure")
        for out_col, ol in outcomes:
            r = run_dd(sub, 'dfi_v2_mean', out_col)
            if r:
                pr(f"    {ol:<8} b3={r['beta']:+.4f} t={r['t']:+.2f}"
                   f"{sig(r['t'])} n={r['n']:,} G={r['G']}")

    # --- 1g. Shore-band: all-cells strong vs offshore strong ---
    pr("\n--- 1g. Shore-Band Comparison (Tier 1, Strong Panel) ---")
    panel_offshore = build_price_panel(strong_off_path, dd_path,
                                       'offshore-strong')
    for pname, pnl, note in [('All-cells', panel_strong, 'strong'),
                              ('Offshore', panel_offshore, 'strong offshore')]:
        t1 = pnl[pnl['is_tier1']].copy()
        pr(f"  {pname} ({note}) Tier 1: {t1['MRGID'].nunique()} EEZs")
        for out_col, ol in outcomes:
            r = run_dd(t1, 'dfi_v2_mean', out_col)
            if r:
                pr(f"    {ol:<8} b3={r['beta']:+.4f} t={r['t']:+.2f}"
                   f"{sig(r['t'])} n={r['n']:,} G={r['G']}")

    # =================================================================
    # SECTION 2: DISPLACEMENT (EEZ-month confirmation)
    # =================================================================
    pr("\n" + "=" * 80)
    pr("SECTION 2: DISPLACEMENT — EEZ-Month Confirmation")
    pr("=" * 80)

    for pname, ppath in [('Strong', strong_path), ('Original', orig_path)]:
        pnl = build_displacement_panel(ppath, ais)
        pr(f"\n  {pname}: {pnl.shape[0]:,} obs, {pnl['eez_id'].nunique()} EEZs")

        # SAR-based surge lag profile
        pr(f"\n  SAR surge lag profile:")
        pr(f"  {'Lag':<6} {'beta':>10} {'t(cl)':>10}")
        pr("  " + "-" * 30)
        for lag in range(0, 4):
            lag_col = 'surge' if lag == 0 else f'surge_lag{lag}'
            r = twfe_ols(
                pnl.dropna(subset=[lag_col, 'd_ais_z', 'd_ais_z_lag1']),
                'd_ais_z', [lag_col, 'd_ais_z_lag1'],
            )
            if r:
                o = r[lag_col]
                pr(f"  Lag {lag:<3} {o['beta']:>+10.4f} "
                   f"{o['t_cl']:>+10.2f}{sig(o['t_cl'])}")

        # Continuous SAR rate lag profile
        pr(f"\n  Continuous SAR rate lag profile:")
        pr(f"  {'Lag':<6} {'beta':>10} {'t(cl)':>10}")
        pr("  " + "-" * 30)
        for lag in range(0, 4):
            lag_col = 'sar_rate' if lag == 0 else f'sar_rate_lag{lag}'
            r = twfe_ols(
                pnl.dropna(subset=[lag_col, 'd_ais_z', 'd_ais_z_lag1']),
                'd_ais_z', [lag_col, 'd_ais_z_lag1'],
            )
            if r:
                o = r[lag_col]
                pr(f"  Lag {lag:<3} {o['beta']:>+10.4f} "
                   f"{o['t_cl']:>+10.2f}{sig(o['t_cl'])}")

    # =================================================================
    # SECTION 3: MORATORIUM SPILLOVER
    # =================================================================
    pr("\n" + "=" * 80)
    pr("SECTION 3: MORATORIUM SPILLOVER — SCS Neighbors")
    pr("=" * 80)

    SCS_NEIGHBORS = [8484, 8322, 8483, 8492]  # VNM, PHL, MYS, IDN
    scs_float = [float(e) for e in SCS_NEIGHBORS]

    for pname, ppath in [('Strong', strong_path), ('Original', orig_path)]:
        pnl = build_displacement_panel(ppath, ais)
        pnl['moratorium'] = pnl['month'].isin([6, 7, 8]).astype(float)
        pnl['scs'] = pnl['eez_id'].isin(scs_float).astype(float)
        pnl['scs_x_mora'] = pnl['scs'] * pnl['moratorium']

        pr(f"\n  {pname}: {pnl.shape[0]:,} obs, "
           f"SCS obs: {int(pnl['scs'].sum())}")

        # Within-SCS TWFE
        scs = pnl[pnl['scs'] == 1].copy()
        for y_col, y_label in [('sar_rate', 'SAR rate'),
                                ('dfi_v2', 'DFI V2'),
                                ('ais_fishing_hours', 'AIS hours')]:
            r = twfe_ols(scs, y_col, ['moratorium'])
            if r:
                o = r['moratorium']
                pr(f"  Within-SCS {y_label:>12} ~ moratorium: "
                   f"b={o['beta']:+.4f} t={o['t_cl']:+.2f}"
                   f"{sig(o['t_cl'])} n={o['n']:,} G={o['G']}")

        # Global DD: SCS x moratorium
        for y_col, y_label in [('sar_rate', 'SAR rate'),
                                ('dfi_v2', 'DFI V2'),
                                ('ais_fishing_hours', 'AIS hours')]:
            r = twfe_ols(pnl, y_col, ['scs_x_mora'])
            if r:
                o = r['scs_x_mora']
                pr(f"  Global DD {y_label:>12} ~ SCS*mora: "
                   f"b={o['beta']:+.4f} t={o['t_cl']:+.2f}"
                   f"{sig(o['t_cl'])} n={o['n']:,} G={o['G']}")

    # =================================================================
    # SECTION 4: REVENUE IMPACTS
    # =================================================================
    pr("\n" + "=" * 80)
    pr("SECTION 4: REVENUE IMPACTS — Strong-Sensor Coefficients")
    pr("=" * 80)

    if 'Catch' in tier1_results:
        b3 = tier1_results['Catch']['beta']
        se = tier1_results['Catch']['se']

        sau = pd.read_parquet(os.path.join(ROOT, 'prices',
                                            'sau_dfi_species_panel.parquet'))
        sau['revenue_usd'] = sau['catch_tonnes'] * sau['price_usd_per_tonne']
        eez_avg = sau.groupby('MRGID').agg(
            catch=('catch_tonnes', 'mean'),
            rev=('revenue_usd', 'mean'),
        ).reset_index()

        # Strong all-cells DFI mean by EEZ (full time series)
        v2_strong = pd.read_parquet(strong_path)
        v2m = v2_strong.groupby('eez_id')['dfi_v2_mean'].mean().reset_index()
        eez_avg = eez_avg.merge(v2m, left_on='MRGID', right_on='eez_id',
                                how='left')
        eez_avg['pct'] = np.exp(
            b3 * eez_avg['dfi_v2_mean'].fillna(0)
        ) - 1
        eez_avg['catch_loss'] = eez_avg['catch'] * eez_avg['pct']
        eez_avg['rev_loss'] = eez_avg['rev'] * eez_avg['pct']

        total_catch = eez_avg['catch_loss'].sum()
        total_rev = eez_avg['rev_loss'].sum()

        pr(f"\n  Tier 1 catch coefficient: b3={b3:+.4f} +/- {se:.4f}")
        pr(f"  Global catch impact:   {total_catch / 1e6:+.2f}M tonnes/yr")
        pr(f"  Global revenue impact: ${total_rev / 1e9:+.2f}B/yr")

        lo_pct = np.exp((b3 - se) * eez_avg['dfi_v2_mean'].fillna(0)) - 1
        hi_pct = np.exp((b3 + se) * eez_avg['dfi_v2_mean'].fillna(0)) - 1
        pr(f"  Range (+/-1 SE): "
           f"${(eez_avg['rev'] * lo_pct).sum() / 1e9:+.2f}B to "
           f"${(eez_avg['rev'] * hi_pct).sum() / 1e9:+.2f}B")

        # Top EEZs
        eez_lk = pd.read_parquet(
            os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
            columns=['eez_id', 'iso_sov'],
        ).drop_duplicates('eez_id')
        eez_avg = eez_avg.merge(
            eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
            left_on='MRGID', right_on='eez_lk', how='left',
        )
        top = eez_avg.nlargest(10, 'rev_loss', keep='first')
        pr(f"\n  Top 10 EEZs by revenue impact:")
        pr(f"  {'MRGID':>8} {'ISO3':<6} {'Catch (kt)':>12} {'Rev ($M)':>12}")
        pr("  " + "-" * 42)
        for _, row in top.iterrows():
            iso = str(row.get('iso3', ''))[:3]
            pr(f"  {int(row['MRGID']):>8} {iso:<6} "
               f"{row['catch_loss'] / 1e3:>+12.1f} "
               f"{row['rev_loss'] / 1e6:>+12.1f}")
    else:
        pr("  No Tier 1 catch coefficient available — skipping.")

    # =================================================================
    # SECTION 5: CAUSAL IDENTIFICATION (lag profile + permutation)
    # =================================================================
    pr("\n" + "=" * 80)
    pr("SECTION 5: CAUSAL IDENTIFICATION — Lag Profile + Permutation")
    pr("=" * 80)

    for pname, ppath in [('Strong', strong_path), ('Original', orig_path)]:
        pnl = build_displacement_panel(ppath, ais)
        pr(f"\n  {pname}: {pnl['eez_id'].nunique()} EEZs, "
           f"{pnl.shape[0]:,} obs")

        # --- A. SAR surge lag profile with leads ---
        pr(f"\n  A. SAR surge lag profile (binary):")
        pr(f"  {'Term':<12} {'beta':>10} {'t(cl)':>10}")
        pr("  " + "-" * 35)
        for col, label in [('surge_lead2', 'Lead 2'),
                            ('surge_lead1', 'Lead 1'),
                            ('surge', 'Contemp'),
                            ('surge_lag1', 'Lag 1'),
                            ('surge_lag2', 'Lag 2'),
                            ('surge_lag3', 'Lag 3')]:
            r = twfe_ols(
                pnl.dropna(subset=[col, 'd_ais_z', 'd_ais_z_lag1']),
                'd_ais_z', [col, 'd_ais_z_lag1'],
            )
            if r:
                o = r[col]
                pr(f"  {label:<12} {o['beta']:>+10.4f} "
                   f"{o['t_cl']:>+10.2f}{sig(o['t_cl'])}")

        # --- B. DFI V2 continuous lag profile ---
        pr(f"\n  B. DFI V2 continuous lag profile:")
        pr(f"  {'Term':<12} {'beta':>10} {'t(cl)':>10}")
        pr("  " + "-" * 35)
        for col, label in [('dfi_v2_lead2', 'Lead 2'),
                            ('dfi_v2_lead1', 'Lead 1'),
                            ('dfi_v2', 'Contemp'),
                            ('dfi_v2_lag1', 'Lag 1'),
                            ('dfi_v2_lag2', 'Lag 2'),
                            ('dfi_v2_lag3', 'Lag 3')]:
            r = twfe_ols(
                pnl.dropna(subset=[col, 'd_ais_z', 'd_ais_z_lag1']),
                'd_ais_z', [col, 'd_ais_z_lag1'],
            )
            if r:
                o = r[col]
                pr(f"  {label:<12} {o['beta']:>+10.4f} "
                   f"{o['t_cl']:>+10.2f}{sig(o['t_cl'])}")

        # --- C. Permutation test (SAR surge lag 2) ---
        pr(f"\n  C. Permutation test (n=500, SAR surge lag 2):")
        np.random.seed(42)
        n_perms = 500
        work = pnl.dropna(subset=['surge_lag2', 'd_ais_z',
                                   'd_ais_z_lag1']).copy()
        real_r = twfe_ols(work, 'd_ais_z', ['surge_lag2', 'd_ais_z_lag1'])
        if real_r:
            real_t = real_r['surge_lag2']['t_cl']
            perm_ts = []
            for i in range(n_perms):
                work['surge_lag2_perm'] = work.groupby('eez_id')[
                    'surge_lag2'
                ].transform(
                    lambda x, seed=42 + i: x.sample(
                        frac=1, random_state=seed
                    ).values
                )
                pr_r = twfe_ols(work, 'd_ais_z',
                                ['surge_lag2_perm', 'd_ais_z_lag1'])
                if pr_r:
                    perm_ts.append(pr_r['surge_lag2_perm']['t_cl'])
            perm_ts = np.array(perm_ts)
            p_perm = np.mean(np.abs(perm_ts) >= abs(real_t))
            pr(f"  Real t = {real_t:.3f}, "
               f"perm p = {p_perm:.4f}, "
               f"null SD = {perm_ts.std():.2f}, "
               f"null mean = {perm_ts.mean():.3f}")

    # =================================================================
    # SUMMARY
    # =================================================================
    pr("\n" + "=" * 80)
    pr("SUMMARY")
    pr("=" * 80)

    pr("\nKey comparisons (Strong vs Original, Tier 1 DFI V2):")
    for ol in ['Catch', 'Price', 'Revenue']:
        if ol in tier1_results:
            r = tier1_results[ol]
            pr(f"  {ol:<8} b3={r['beta']:+.4f} t={r['t']:+.2f}{sig(r['t'])} "
               f"(n={r['n']:,}, G={r['G']})")

    pr(f"\nTotal time: {time() - t_start:.0f}s")


if __name__ == '__main__':
    main()
