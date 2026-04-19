#!/usr/bin/env python3
"""
DFI without residualization: test whether a simpler DFI works everywhere.

Pipeline: Bayesian smooth → log → z-score (SKIP residualization) → weight → combine

Tests all three headline results:
  1. Displacement (distributed lag)
  2. Price channel (DD)
  3. Enforcement (horse race + legal origin IV)

If this works, we can use ONE index across all sections.
"""
import numpy as np
import pandas as pd
import os, sys, gc
from time import time
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import statsmodels.api as sm
except ImportError:
    sm = None

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

W_SAR, W_VIIRS, W_S2 = 0.5, 0.3, 0.2

NEEDED_COLS = [
    'i_lat', 'i_lon', 'year', 'month', 'eez_id',
    'n_detect_sum', 'cvg_sum',
    'n_detect_dark_fishing', 'n_scenes',
    's2_detect_dark_vessel', 's2_effective_cov',
    'dfi_combined',
]


def _zscore(arr):
    f = np.isfinite(arr)
    if f.sum() < 2:
        return np.full_like(arr, np.nan)
    m, s = arr[f].mean(), arr[f].std(ddof=1)
    if s < 1e-10:
        s = 1.0
    out = np.full_like(arr, np.nan)
    out[f] = (arr[f] - m) / s
    return out


def compute_dfi_no_resid(df):
    """
    Compute DFI WITHOUT residualization.
    Bayesian smooth → log → global z-score → weighted combination.
    """
    n = len(df)
    ns = np.nan_to_num(df['n_scenes'].values)
    cv = np.nan_to_num(df['cvg_sum'].values)
    s2c = np.nan_to_num(df['s2_effective_cov'].values)
    has_sar = ns > 0
    has_viirs = cv > 0
    has_s2 = s2c > 0

    ndf = np.nan_to_num(df['n_detect_dark_fishing'].values)
    nds = np.nan_to_num(df['n_detect_sum'].values)
    s2d = np.nan_to_num(df['s2_detect_dark_vessel'].values)

    # Bayesian smoothed rates
    sar_rate = np.full(n, np.nan)
    viirs_rate = np.full(n, np.nan)
    s2_rate = np.full(n, np.nan)
    if has_sar.any():
        sar_rate[has_sar] = (ndf[has_sar] + 1) / (ns[has_sar] + 1)
    if has_viirs.any():
        viirs_rate[has_viirs] = (nds[has_viirs] + 1) / (cv[has_viirs] + 1)
    if has_s2.any():
        s2_rate[has_s2] = (s2d[has_s2] + 1) / (s2c[has_s2] + 1)

    # Log transform
    log_sar = np.where(has_sar, np.log(sar_rate), np.nan)
    log_viirs = np.where(has_viirs, np.log(viirs_rate), np.nan)
    log_s2 = np.where(has_s2, np.log(s2_rate), np.nan)

    # Z-score directly (NO residualization)
    z_sar = _zscore(log_sar)
    z_viirs = _zscore(log_viirs)
    z_s2 = _zscore(log_s2)

    # Weighted combination
    ws = np.where(np.isfinite(z_sar), W_SAR, 0.0)
    wv = np.where(np.isfinite(z_viirs), W_VIIRS, 0.0)
    w2 = np.where(np.isfinite(z_s2), W_S2, 0.0)
    wt = ws + wv + w2
    dfi = np.where(
        wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
        np.nan
    )

    sar_raw = np.full(n, np.nan)
    if has_sar.any():
        sar_raw[has_sar] = ndf[has_sar] / ns[has_sar]

    return {
        'dfi': dfi, 'z_sar': z_sar, 'z_viirs': z_viirs, 'z_s2': z_s2,
        'sar_rate_raw': sar_raw,
    }


# ============================================================
# STEP 1: Build EEZ-month panel (no residualization)
# ============================================================
def build_panel_no_resid():
    pr("=== Building EEZ-month panel (NO residualization) ===")
    t0 = time()
    index_dir = ROOT / 'cell_indices_month'
    files = sorted(f for f in os.listdir(index_dir) if f.endswith('.parquet'))
    pr(f"  {len(files)} months")

    parts = []
    for i, fname in enumerate(files):
        df = pd.read_parquet(index_dir / fname, columns=NEEDED_COLS)
        df = df[df['eez_id'].notna()].copy()
        if len(df) == 0:
            continue

        v = compute_dfi_no_resid(df)
        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])

        tmp = pd.DataFrame({
            'eez_id': df['eez_id'].values,
            'dfi_nr': v['dfi'],
            'z_sar_nr': v['z_sar'],
            'z_viirs_nr': v['z_viirs'],
            'z_s2_nr': v['z_s2'],
            'sar_raw': v['sar_rate_raw'],
        })
        agg = tmp.groupby('eez_id', sort=False).agg(
            dfi_nr_mean=('dfi_nr', 'mean'),
            z_sar_nr_mean=('z_sar_nr', 'mean'),
            z_viirs_nr_mean=('z_viirs_nr', 'mean'),
            z_s2_nr_mean=('z_s2_nr', 'mean'),
            sar_rate_mean=('sar_raw', 'mean'),
            n_cells=('eez_id', 'size'),
        ).reset_index()
        agg['year'] = year
        agg['month'] = month
        agg['yyyymm'] = year * 100 + month
        parts.append(agg)

        if (i + 1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    panel = pd.concat(parts, ignore_index=True)
    pr(f"  Panel: {panel.shape} ({panel['eez_id'].nunique()} EEZs, {time()-t0:.0f}s)")
    return panel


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


def ols_simple(y, X):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    r = yv - Xv @ beta
    s2 = (r @ r) / (n - k)
    try:
        cov = s2 * np.linalg.inv(Xv.T @ Xv)
        se = np.sqrt(np.diag(cov))
    except:
        return None
    t = beta / se
    return {'beta': beta, 't': t, 'se': se, 'n': n}


# ============================================================
# TEST 1: Displacement
# ============================================================
def test_displacement(panel_nr):
    pr("\n=== TEST 1: DISPLACEMENT (distributed lag, p50) ===")
    t0 = time()

    ais = pd.read_parquet(ROOT / 'ais_cell_month_displacement.parquet')
    pr(f"  AIS: {ais.shape}")

    # Merge no-resid DFI with AIS at EEZ-month level
    eez_lk = pd.read_parquet(ROOT / 'eezs' / 'cell_eez_lookup.parquet',
                              columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')

    # EEZ-month DFI
    panel_nr['yyyymm'] = panel_nr['year'] * 100 + panel_nr['month']

    # For displacement we need cell-level data, but we only have EEZ-level no-resid DFI.
    # Use EEZ-level test: surge defined at EEZ level, displacement at EEZ level.
    ais_eez = pd.read_parquet(ROOT / 'ais_eez_month.parquet')
    if 'yyyymm' not in ais_eez.columns:
        ais_eez['yyyymm'] = ais_eez['year'] * 100 + ais_eez['month']
    else:
        ais_eez['yyyymm'] = ais_eez['yyyymm'].astype(int)

    merged = panel_nr.merge(ais_eez[['eez_id', 'yyyymm', 'ais_fishing_hours']],
                            on=['eez_id', 'yyyymm'], how='inner')
    merged.sort_values(['eez_id', 'yyyymm'], inplace=True)

    # AIS z-score within EEZ
    merged['log_ais'] = np.log1p(merged['ais_fishing_hours'].fillna(0))
    g = merged.groupby('eez_id')['log_ais']
    merged['ais_z'] = (merged['log_ais'] - g.transform('mean')) / g.transform('std').replace(0, 1)
    merged['d_ais_z'] = merged.groupby('eez_id')['ais_z'].diff()

    # Surge: above per-EEZ median
    medians = merged.groupby('eez_id')['dfi_nr_mean'].transform('median')
    merged['surge'] = (merged['dfi_nr_mean'] > medians).astype(float)
    merged['surge'] = merged['surge'].where(merged['dfi_nr_mean'].notna(), np.nan)

    # Lagged surges
    lags = [-2, -1, 0, 1, 2, 3]
    for lag in lags:
        merged[f'surge_lag{lag}'] = merged.groupby('eez_id')['surge'].shift(lag)

    # Vectorized regression with EEZ FE (demeaning)
    sub = merged.dropna(subset=['d_ais_z'] + [f'surge_lag{l}' for l in lags]).copy()
    pr(f"  Regression sample: {len(sub):,} obs, {sub['eez_id'].nunique()} EEZs")

    # Demean by EEZ
    y = sub['d_ais_z'].values.astype(float)
    X_cols = [sub[f'surge_lag{l}'].values.astype(float) for l in lags]
    # AR(1) term
    sub['d_ais_z_lag1'] = sub.groupby('eez_id')['d_ais_z'].shift(1)
    sub_clean = sub.dropna(subset=['d_ais_z_lag1'])
    y = sub_clean['d_ais_z'].values.astype(float)
    X_cols = [sub_clean[f'surge_lag{l}'].values.astype(float) for l in lags]
    X_cols.append(sub_clean['d_ais_z_lag1'].values.astype(float))

    eez_arr = sub_clean['eez_id'].values.astype(float)

    # Demean
    for eid in np.unique(eez_arr):
        m = eez_arr == eid
        y[m] -= y[m].mean()
        for xc in X_cols:
            xc[m] -= xc[m].mean()

    X = np.column_stack(X_cols)
    r = ols_cluster(y, X, eez_arr)

    results = {}
    if r:
        for i, lag in enumerate(lags):
            lab = f"Lead{-lag}" if lag < 0 else f"Lag{lag}" if lag > 0 else "Surge"
            pr(f"  {lab}: β={r['beta'][i]:+.4f} t={r['t'][i]:+.2f}{sig(r['t'][i])}")
            results[lab] = {'beta': r['beta'][i], 't': r['t'][i]}
        pr(f"  AR(1): β={r['beta'][-1]:+.4f} t={r['t'][-1]:+.2f}")
        pr(f"  n={r['n']:,} G={r['G']} ({time()-t0:.0f}s)")

    return results


# ============================================================
# TEST 2: Price Channel
# ============================================================
def test_price_channel(panel_nr):
    pr("\n=== TEST 2: PRICE CHANNEL (DD, Tier 1) ===")

    # Annual DFI (2017-2019)
    sub = panel_nr[panel_nr['year'].isin([2017, 2018, 2019])].copy()
    annual = sub.groupby(['eez_id', 'year'])['dfi_nr_mean'].mean().reset_index()
    annual.rename(columns={'dfi_nr_mean': 'dfi_nr'}, inplace=True)

    # EEZ -> MRGID crosswalk
    eez_lk = pd.read_parquet(ROOT / 'eezs' / 'cell_eez_lookup.parquet',
                              columns=['eez_id', 'MRGID']).drop_duplicates('eez_id')
    annual = annual.merge(eez_lk, on='eez_id', how='left')

    # SAU panel
    sau = pd.read_parquet(ROOT / 'prices' / 'sau_dfi_species_panel.parquet')

    # Tier 1 identification
    eu_stems = ['Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Cyprus', 'Czech',
        'Denmark', 'Estonia', 'Finland', 'France', 'Germany', 'Greece',
        'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania', 'Luxembourg',
        'Malta', 'Netherlands', 'Poland', 'Portugal', 'Romania', 'Slovakia',
        'Slovenia', 'Spain', 'Sweden']
    extra = ['Norway', 'Iceland', 'United Kingdom', 'USA', 'United States',
             'Canada', 'Japan', 'Korea', 'Australia', 'New Zealand']
    all_stems = eu_stems + extra

    def is_tier1(name):
        if pd.isna(name): return False
        for s in all_stems:
            if s.lower() in name.lower(): return True
        return False

    sau['is_tier1'] = sau['country_name'].apply(is_tier1)

    # Merge
    sau = sau.merge(annual[['MRGID', 'year', 'dfi_nr']], on=['MRGID', 'year'], how='left')
    sau = sau.dropna(subset=['dfi_nr'])

    results = {}
    for sample_name, mask in [('Tier 1', sau['is_tier1']), ('Full', pd.Series(True, index=sau.index))]:
        sub = sau[mask].copy()
        pr(f"\n  {sample_name}: {len(sub):,} obs, {sub['MRGID'].nunique()} EEZs")

        for outcome_col, outcome_name in [
            ('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')
        ]:
            if outcome_col not in sub.columns:
                continue
            df = sub.dropna(subset=[outcome_col, 'dfi_nr', 'is_iuu_target', 'MRGID']).copy()
            if len(df) < 100:
                continue

            dwf = df['is_iuu_target'].astype(float).values
            dark = df['dfi_nr'].values.astype(float)
            y = df[outcome_col].values.astype(float)
            eez = df['MRGID'].values.astype(float)
            yr = df['year'].values.astype(float)
            interaction = dwf * dark

            # FWL iterative demeaning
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
            if r:
                pr(f"    {outcome_name} β₃={r['beta'][2]:+.4f} t={r['t'][2]:+.2f}{sig(r['t'][2])}")
                results[f'{sample_name}_{outcome_name}'] = {
                    'beta': r['beta'][2], 't': r['t'][2],
                }

    return results


# ============================================================
# TEST 3: Enforcement (horse race + IV)
# ============================================================
GEO_COLS = ["log_eez_cells", "abs_lat", "dist_china"]

LEGAL_ORIGIN = {
    **{k: "common_law" for k in [
        "AUS","BGD","BWA","CAN","GBR","GHA","HKG","IND","IRL","ISR","JAM",
        "KEN","LKA","MYS","NGA","NZL","PAK","PNG","SGP","TTO","TZA","UGA",
        "USA","ZAF","ZWE","SLE","GUY","BLZ","FJI","MUS","NAM","GRD","BRB",
        "BHS","ATG","KNA","VCT","DMA","SLB","WSM","TON","VUT","KIR","MDV",
        "SYC","GMB","CMR","MWI","ZMB","MOZ",
    ]},
    **{k: "french_civil" for k in [
        "FRA","ESP","PRT","ITA","BEL","NLD","TUR","GRC","CYP","MLT",
        "ARG","BOL","BRA","CHL","COL","CRI","CUB","DOM","ECU","SLV",
        "GTM","HTI","HND","MEX","NIC","PAN","PRY","PER","URY","VEN",
        "DZA","MAR","TUN","LBN","EGY","JOR","IRQ","SYR","LBY","SAU",
        "ARE","BHR","KWT","OMN","QAT","YEM","IRN",
        "SEN","CIV","MLI","BFA","NER","TGO","BEN","GIN","GNB","TCD",
        "CAF","COG","GAB","MDG","COM","DJI","MRT","COD",
        "IDN","VNM","THA","LAO","KHM","PHL",
    ]},
    **{k: "german_civil" for k in ["DEU","AUT","CHE","JPN","KOR","TWN"]},
    **{k: "scandinavian" for k in ["NOR","SWE","FIN","DNK","ISL"]},
    **{k: "socialist" for k in [
        "CHN","RUS","UKR","BLR","EST","LTU","LVA","SVN","HRV","SRB","MNE",
        "ALB","MKD","BIH","BGR","ROU","MDA","GEO","ARM","AZE","KAZ","UZB",
        "TKM","TJK","KGZ","MNG","PRK","CUB","LAO","KHM","MMR",
    ]},
}


def test_enforcement(panel_nr):
    pr("\n=== TEST 3: ENFORCEMENT ===")

    eez_lk = pd.read_parquet(ROOT / 'eezs' / 'cell_eez_lookup.parquet',
                              columns=['eez_id', 'iso_sov', 'cell_ll_lat', 'cell_ll_lon'])
    eez_meta = eez_lk.drop_duplicates('eez_id')

    # Country-level DFI (no resid)
    panel_nr_c = panel_nr.merge(eez_meta[['eez_id', 'iso_sov']], on='eez_id', how='left')
    country = panel_nr_c.groupby('iso_sov').agg(
        dfi_mean=('dfi_nr_mean', 'mean'),
        z_sar_mean=('z_sar_nr_mean', 'mean'),
        sar_rate_mean=('sar_rate_mean', 'mean'),
    ).reset_index().rename(columns={'iso_sov': 'iso3'})
    country['rank_dfi'] = country['dfi_mean'].rank(pct=True)

    # Geography
    geo = eez_lk.groupby('iso_sov').agg(
        n_cells=('cell_ll_lat', 'count'),
        centroid_lat=('cell_ll_lat', 'mean'),
        centroid_lon=('cell_ll_lon', 'mean'),
    ).reset_index().rename(columns={'iso_sov': 'iso3'})
    geo['log_eez_cells'] = np.log(geo['n_cells'])
    geo['abs_lat'] = np.abs(geo['centroid_lat'])
    geo['dist_china'] = np.sqrt(
        (geo['centroid_lat'] - 29.9)**2 + (geo['centroid_lon'] - 122.1)**2)

    # Governance
    wb = pd.read_parquet(ROOT / 'enforcement' / 'wb_governance.parquet')
    wb_avg = wb.groupby('iso3')[['rule_of_law', 'control_of_corruption']].mean().reset_index()

    # Legal origin
    country['common_law'] = country['iso3'].map(
        lambda x: 1.0 if LEGAL_ORIGIN.get(x) == 'common_law' else 0.0)

    df = country.merge(geo[['iso3'] + GEO_COLS], on='iso3', how='left')
    df = df.merge(wb_avg, on='iso3', how='left')

    results = {}

    # --- Cross-country diagnostics ---
    cl_yes = df[df['common_law']==1]
    cl_no = df[df['common_law']==0]
    pr(f"\n  Common law (n={len(cl_yes)}): DFI={cl_yes['dfi_mean'].mean():+.4f}  "
       f"SAR={cl_yes['sar_rate_mean'].mean():.4f}")
    pr(f"  Non-CL     (n={len(cl_no)}): DFI={cl_no['dfi_mean'].mean():+.4f}  "
       f"SAR={cl_no['sar_rate_mean'].mean():.4f}")
    r_corr = stats.spearmanr(df['dfi_mean'].dropna(), df['sar_rate_mean'].dropna())[0]
    pr(f"  Spearman(DFI_nr, SAR rate): rho={r_corr:.3f}")

    # --- Horse race (needs OECD panel) ---
    oecd_path = ROOT / 'enforcement' / 'oecd_analysis_panel.parquet'
    if oecd_path.exists() and sm is not None:
        pr("\n  --- Horse Race (OECD) ---")
        oecd = pd.read_parquet(oecd_path)
        oecd_dfi = country[['iso3', 'dfi_mean']].rename(columns={'dfi_mean': 'dfi_nr'})
        oecd = oecd.merge(oecd_dfi, on='iso3', how='left')
        oecd['dfi_mean'] = oecd['dfi_nr']  # replace

        for gc in GEO_COLS:
            if gc not in oecd.columns:
                oecd[gc] = oecd['iso3'].map(geo.set_index('iso3')[gc])
        if 'control_of_corruption' not in oecd.columns:
            oecd['control_of_corruption'] = oecd['iso3'].map(wb_avg.set_index('iso3')['control_of_corruption'])
        if 'log_enforcement' not in oecd.columns and 'enforcement' in oecd.columns:
            oecd['log_enforcement'] = np.log(oecd['enforcement'].clip(lower=1))

        for spec_name, x_cols in [
            ('CoC only', ['control_of_corruption']),
            ('Spend only', ['log_enforcement']),
            ('Horse race', ['control_of_corruption', 'log_enforcement']),
        ]:
            all_x = x_cols + GEO_COLS
            valid = oecd[['dfi_mean'] + all_x].dropna()
            if len(valid) < 8:
                continue
            X = sm.add_constant(valid[all_x])
            model = sm.OLS(valid['dfi_mean'], X).fit(cov_type='HC1')
            for var in x_cols:
                s = sig(model.tvalues[var])
                pr(f"    {spec_name}: {var}  β={model.params[var]:+.4f}  "
                   f"t={model.tvalues[var]:+.2f}{s}  (n={int(model.nobs)})")
                results[f'hr_{spec_name}_{var}'] = {
                    'beta': model.params[var], 't': model.tvalues[var],
                }

    # --- Legal origin IV ---
    pr("\n  --- Legal Origin IV ---")
    instruments = ['common_law']
    endog = 'rule_of_law'
    controls = ['abs_lat']

    for outcome, out_label in [('rank_dfi', 'rank(DFI)'), ('dfi_mean', 'raw DFI')]:
        all_vars = [outcome, endog] + instruments + controls
        valid = df[all_vars].dropna()
        n = len(valid)
        if n < 20:
            continue

        # First stage
        Z = sm.add_constant(valid[instruments + controls])
        fs = sm.OLS(valid[endog], Z).fit(cov_type='HC1')
        fs_t = fs.tvalues['common_law']
        fs_f = fs_t**2

        # Reduced form
        X_rf = sm.add_constant(valid[instruments + controls])
        rf = sm.OLS(valid[outcome], X_rf).fit(cov_type='HC1')
        rf_beta = rf.params['common_law']
        rf_t = rf.tvalues['common_law']

        # AR test
        ar_model = sm.OLS(valid[outcome].values, X_rf).fit(cov_type='HC1')
        ar_idx = list(ar_model.params.index).index('common_law')
        R = np.zeros((1, len(ar_model.params)))
        R[0, ar_idx] = 1.0
        wald = ar_model.wald_test(R, use_f=True)
        ar_p = float(np.asarray(wald.pvalue).flat[0])

        pr(f"    {out_label}: 1st F={fs_f:.1f}  RF β={rf_beta:+.4f} t={rf_t:+.2f}{sig(rf_t)}  AR p={ar_p:.4f}")
        results[f'iv_{out_label}'] = {
            'beta': rf_beta, 't': rf_t, 'ar_p': ar_p, 'f': fs_f,
        }

    return results


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    t_start = time()

    # Build panel
    panel_nr = build_panel_no_resid()

    # Compare with residualized version
    v2 = pd.read_parquet(ROOT / 'dfi_v2_eez_month.parquet')
    dfi_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in v2.columns else 'dfi_v2_mean'
    merged_check = panel_nr.merge(v2[['eez_id', 'yyyymm', dfi_col]],
                                   on=['eez_id', 'yyyymm'], how='inner')
    r_check = stats.spearmanr(merged_check['dfi_nr_mean'].dropna(),
                               merged_check[dfi_col].dropna())[0]
    pr(f"\nSpearman(DFI_no_resid, DFI_resid) at EEZ-month: rho={r_check:.3f}")

    # Test 1: Displacement
    disp = test_displacement(panel_nr)

    # Test 2: Price channel
    price = test_price_channel(panel_nr)

    # Test 3: Enforcement
    enf = test_enforcement(panel_nr)

    # ── SUMMARY ──
    pr("\n" + "="*70)
    pr("SUMMARY: DFI WITHOUT RESIDUALIZATION")
    pr("="*70)
    pr(f"\nEEZ-month corr with residualized DFI: rho={r_check:.3f}")

    pr("\n  DISPLACEMENT (EEZ-level, p50, clustered):")
    for k, v in disp.items():
        pr(f"    {k}: β={v['beta']:+.4f} t={v['t']:+.2f}{sig(v['t'])}")

    pr("\n  PRICE CHANNEL (β₃ = DWF × DFI interaction):")
    for k, v in price.items():
        pr(f"    {k}: β={v['beta']:+.4f} t={v['t']:+.2f}{sig(v['t'])}")

    pr("\n  ENFORCEMENT:")
    for k, v in enf.items():
        if 'ar_p' in v:
            pr(f"    {k}: RF β={v['beta']:+.4f} t={v['t']:+.2f}{sig(v['t'])} AR p={v['ar_p']:.4f}")
        else:
            pr(f"    {k}: β={v['beta']:+.4f} t={v['t']:+.2f}{sig(v['t'])}")

    # Save panel
    out_path = ROOT / 'analysis' / 'output' / 'dfi_no_resid_eez_month.parquet'
    panel_nr.to_parquet(out_path, index=False)
    pr(f"\nSaved: {out_path} ({panel_nr.shape})")
    pr(f"Total time: {time()-t_start:.0f}s")
