#!/usr/bin/env python3
"""
Robustness check: re-run ALL three headline results restricting
dark-fishing surges/events to cells ≥100 km from shore.

Headline 1: Displacement (ΔAIS ~ surge_lag2)
Headline 2: Price channel (DWF × Dark → catch/price/revenue)
Headline 3: Chinese moratorium spillover (SCS neighbors, Jun-Aug)

Uses cached dfi_v2_offshore_eez_month.parquet (already built).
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


def twfe_demean(y, X, eez_ids, year_months, iters=5):
    """Alternating demeaning for two-way FE."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid].copy(), X[valid].copy()
    eez_v, ym_v = eez_ids[valid], year_months[valid]
    for _ in range(iters):
        for eid in np.unique(eez_v):
            m = eez_v == eid
            yv[m] -= yv[m].mean()
            Xv[m] -= Xv[m].mean(axis=0)
        for ym in np.unique(ym_v):
            m = ym_v == ym
            yv[m] -= yv[m].mean()
            Xv[m] -= Xv[m].mean(axis=0)
    return yv, Xv, eez_v, ym_v


def twfe_ols(y, X, eez_ids, year_months):
    """TWFE via iterative demeaning + cluster-robust SE."""
    yv, Xv, eez_v, ym_v = twfe_demean(y, X, eez_ids, year_months)
    n, k = Xv.shape
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta

    # HC1
    s2 = (e**2).sum() / (n - k)
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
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
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 0))

    return {'beta': beta, 'se_hc1': se_hc1, 'se_cl': se_cl,
            't_hc1': beta / se_hc1, 't_cl': beta / se_cl,
            'n': n, 'G': G}


def sig(t):
    return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''


# ── Load panels ──────────────────────────────────────────────
t0 = time()

pr("Loading panels...")
off = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_offshore_eez_month.parquet'))
allp = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))

# Standardize column names
if 'dfi_v2_fixed_mean' in allp.columns and 'dfi_v2_mean' not in allp.columns:
    allp = allp.rename(columns={'dfi_v2_fixed_mean': 'dfi_v2_mean'})
for col_old, col_new in [('sar_rate_raw_mean', 'sar_rate_mean')]:
    if col_old in allp.columns and col_new not in allp.columns:
        allp = allp.rename(columns={col_old: col_new})

ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'),
                      columns=['eez_id', 'year', 'month', 'ais_fishing_hours'])
ais = ais.rename(columns={'ais_fishing_hours': 'ais_hours'})
ais['eez_id'] = ais['eez_id'].astype(float)
ais['yyyymm'] = ais['year'].astype(int) * 100 + ais['month'].astype(int)

pr(f"  All-cells: {allp.shape}, {allp['eez_id'].nunique()} EEZs")
pr(f"  Offshore:  {off.shape}, {off['eez_id'].nunique()} EEZs")
pr(f"  AIS:       {ais.shape}, {ais['eez_id'].nunique()} EEZs")


# ══════════════════════════════════════════════════════════════
# HEADLINE 1: DISPLACEMENT (ΔAIS ~ surge_lag2)
# ══════════════════════════════════════════════════════════════
pr("\n" + "═"*72)
pr("HEADLINE 1: DISPLACEMENT  (Δlog(AIS) ~ surge_lag2, TWFE)")
pr("═"*72)

def run_displacement(panel, ais_df, label):
    mg = panel.merge(ais_df[['eez_id', 'yyyymm', 'ais_hours']],
                     on=['eez_id', 'yyyymm'], how='inner')
    mg = mg.sort_values(['eez_id', 'yyyymm']).copy()
    mg['log_ais'] = np.log1p(mg['ais_hours'].clip(lower=0))
    mg['sar_rate_lag2'] = mg.groupby('eez_id')['sar_rate_mean'].shift(2)
    p50 = mg['sar_rate_mean'].quantile(0.5)
    mg['surge_lag2'] = (mg['sar_rate_lag2'] > p50).astype(float)
    mg['dlog_ais'] = mg.groupby('eez_id')['log_ais'].diff()
    mg = mg.dropna(subset=['dlog_ais', 'surge_lag2']).copy()

    r = twfe_ols(mg['dlog_ais'].values,
                 mg['surge_lag2'].values.reshape(-1, 1),
                 mg['eez_id'].values, mg['yyyymm'].values)
    b, t = r['beta'][0], r['t_cl'][0]
    pr(f"  {label:<14} β={b:+.5f}  t(cl)={t:+.2f}{sig(t)}  n={r['n']:,}  G={r['G']}")
    return {'beta': b, 't': t, 'n': r['n'], 'G': r['G']}

d_all = run_displacement(allp, ais, "All cells")
d_off = run_displacement(off, ais, "≥100km only")

# Also test multiple lag structure (lags 1-3)
pr("\n  Distributed lags (offshore):")
mg = off.merge(ais[['eez_id', 'yyyymm', 'ais_hours']],
               on=['eez_id', 'yyyymm'], how='inner')
mg = mg.sort_values(['eez_id', 'yyyymm']).copy()
mg['log_ais'] = np.log1p(mg['ais_hours'].clip(lower=0))
mg['dlog_ais'] = mg.groupby('eez_id')['log_ais'].diff()
p50_off = mg['sar_rate_mean'].quantile(0.5)
for lag in [1, 2, 3]:
    mg[f'surge_lag{lag}'] = (mg.groupby('eez_id')['sar_rate_mean'].shift(lag) > p50_off).astype(float)
mg_clean = mg.dropna(subset=['dlog_ais', 'surge_lag1', 'surge_lag2', 'surge_lag3'])
X_lags = mg_clean[['surge_lag1', 'surge_lag2', 'surge_lag3']].values
r_lags = twfe_ols(mg_clean['dlog_ais'].values, X_lags,
                  mg_clean['eez_id'].values, mg_clean['yyyymm'].values)
for i, lag in enumerate([1, 2, 3]):
    b, t = r_lags['beta'][i], r_lags['t_cl'][i]
    pr(f"    Lag {lag}: β={b:+.5f}  t(cl)={t:+.2f}{sig(t)}")


# ══════════════════════════════════════════════════════════════
# HEADLINE 2: PRICE CHANNEL (DWF × Dark → catch/price/revenue)
# ══════════════════════════════════════════════════════════════
pr("\n" + "═"*72)
pr("HEADLINE 2: PRICE CHANNEL  (DD: DWF × Dark, Tier 1, EEZ+Year FE)")
pr("═"*72)

def run_price_channel(panel, label):
    """Tier 1 DD regression: log(Y) = β₁DWF + β₂Dark + β₃(DWF×Dark) + FE."""
    v2_ann = panel[panel['year'].isin([2017, 2018, 2019])].copy()
    annual = v2_ann.groupby(['eez_id', 'year']).agg(
        dfi_v2_mean=('dfi_v2_mean', 'mean'),
        sar_rate_mean=('sar_rate_mean', 'mean'),
        n_cells=('n_cells', 'mean'),
    ).reset_index()

    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    mg = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                   how='left', suffixes=('_sau', '_off'))

    # Tier 1 filter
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

    results = {}
    pr(f"\n  {label}")
    pr(f"  {'Outcome':<10} {'β₃':>10} {'SE':>10} {'t':>10} {'n':>8} {'G':>5}")
    pr(f"  {'-'*50}")
    for out_col, out_label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        df = tier1.dropna(subset=[out_col, 'dfi_v2_mean', 'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            pr(f"  {out_label:<10} INSUFFICIENT DATA ({len(df)} rows)")
            continue

        dwf = df['is_iuu_target'].astype(float).values.copy()
        dark = df['dfi_v2_mean'].values.astype(float).copy()
        y = df[out_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction = dwf * dark

        # FWL demeaning (EEZ + Year)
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

pc_all = run_price_channel(allp, "ALL CELLS — Tier 1")
pc_off = run_price_channel(off, "OFFSHORE (≥100km) — Tier 1")


# ══════════════════════════════════════════════════════════════
# HEADLINE 3: CHINESE MORATORIUM SPILLOVER (SCS neighbors)
# ══════════════════════════════════════════════════════════════
pr("\n" + "═"*72)
pr("HEADLINE 3: CHINESE MORATORIUM SPILLOVER")
pr("═"*72)

SCS_NEIGHBORS = [8484, 8322, 8483, 8492]  # VNM, PHL, MYS, IDN
SCS_NAMES = {8484: 'VNM', 8322: 'PHL', 8483: 'MYS', 8492: 'IDN'}

def eez_year_ols(y, X, eez_ids, years):
    """OLS with EEZ + year FE (iterative demeaning) + cluster-robust SE.
    Used for within-SCS moratorium where month FE would be collinear."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid].copy(), X[valid].copy()
    ev, yrs = eez_ids[valid], years[valid]
    for _ in range(5):
        for eid in np.unique(ev):
            m = ev == eid
            yv[m] -= yv[m].mean(); Xv[m] -= Xv[m].mean(axis=0)
        for yr in np.unique(yrs):
            m = yrs == yr
            yv[m] -= yv[m].mean(); Xv[m] -= Xv[m].mean(axis=0)
    n, k = Xv.shape
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    uids = np.unique(ev)
    G = len(uids)
    meat = np.zeros((k, k))
    for g in uids:
        m = ev == g
        score = Xv[m].T @ e[m]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V_cl = scale * XtX_inv @ meat @ XtX_inv
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 0))
    se_cl[se_cl == 0] = np.inf
    # HC1
    s2 = (e**2).sum() / (n - k)
    se_hc1 = np.sqrt(np.diag(XtX_inv) * s2 * n / (n - k))
    return {'beta': beta, 'se_hc1': se_hc1, 'se_cl': se_cl,
            't_hc1': beta / se_hc1, 't_cl': beta / se_cl,
            'n': n, 'G': G}


def run_moratorium(panel, ais_df, label):
    """
    Test: moratorium (Jun-Aug) → Δ dark fishing in SCS neighbors.
    Within-SCS: EEZ + year FE (NOT month FE — moratorium IS month-based).
    DD: SCS × moratorium vs world with EEZ + year-month FE.
    """
    scs = panel[panel['eez_id'].isin(SCS_NEIGHBORS)].copy()
    scs['moratorium'] = scs['month'].isin([6, 7, 8]).astype(float)

    if len(scs) == 0:
        pr(f"  {label}: NO SCS DATA")
        return None

    pr(f"\n  {label}")
    pr(f"  SCS panel: {len(scs)} rows, {scs['eez_id'].nunique()} EEZs")

    # Within-SCS: EEZ + year FE (moratorium can vary within year)
    r_dfi = eez_year_ols(scs['dfi_v2_mean'].values,
                         scs['moratorium'].values.reshape(-1, 1),
                         scs['eez_id'].values, scs['year'].values)
    b, t = r_dfi['beta'][0], r_dfi['t_cl'][0]
    t_h = r_dfi['t_hc1'][0]
    pr(f"  DFI V2 ~ mora (EEZ+yr FE): β={b:+.5f}  t(cl)={t:+.2f}{sig(t)}  t(HC1)={t_h:+.2f}  n={r_dfi['n']}")

    # SAR rate ~ moratorium (within SCS, EEZ+year FE)
    scs_sar = scs.dropna(subset=['sar_rate_mean'])
    sar_result = None
    if len(scs_sar) > 10:
        r_sar = eez_year_ols(scs_sar['sar_rate_mean'].values,
                             scs_sar['moratorium'].values.reshape(-1, 1),
                             scs_sar['eez_id'].values, scs_sar['year'].values)
        b, t = r_sar['beta'][0], r_sar['t_cl'][0]
        pr(f"  SAR rate ~ mora (EEZ+yr FE): β={b:+.6f}  t(cl)={t:+.2f}{sig(t)}  n={r_sar['n']}")
        sar_result = r_sar

    # AIS ~ moratorium (should be null — IUU-specific)
    scs_ais = scs.merge(ais_df[['eez_id', 'yyyymm', 'ais_hours']],
                        on=['eez_id', 'yyyymm'], how='inner')
    scs_ais['log_ais'] = np.log1p(scs_ais['ais_hours'].clip(lower=0))
    r_ais = eez_year_ols(scs_ais['log_ais'].values,
                         scs_ais['moratorium'].values.reshape(-1, 1),
                         scs_ais['eez_id'].values, scs_ais['year'].values)
    b, t = r_ais['beta'][0], r_ais['t_cl'][0]
    pr(f"  log(AIS) ~ mora (EEZ+yr FE): β={b:+.5f}  t(cl)={t:+.2f}{sig(t)}  n={r_ais['n']}")

    # DD: SCS × moratorium vs rest of world (EEZ + year-month FE)
    pr(f"\n  DD specification: SCS × moratorium vs rest of world (TWFE)")
    full = panel.copy()
    full = full.merge(ais_df[['eez_id', 'yyyymm', 'ais_hours']],
                      on=['eez_id', 'yyyymm'], how='left')
    full['moratorium'] = full['month'].isin([6, 7, 8]).astype(float)
    full['is_scs'] = full['eez_id'].isin(SCS_NEIGHBORS).astype(float)
    full['scs_x_mora'] = full['is_scs'] * full['moratorium']

    # DFI V2 ~ scs_x_mora + moratorium (EEZ + yyyymm FE)
    full_v = full.dropna(subset=['dfi_v2_mean', 'scs_x_mora'])
    X_dd = full_v[['scs_x_mora', 'moratorium']].values
    r_dd = twfe_ols(full_v['dfi_v2_mean'].values, X_dd,
                    full_v['eez_id'].values, full_v['yyyymm'].values)
    b, t = r_dd['beta'][0], r_dd['t_cl'][0]
    pr(f"  DFI ~ SCS×mora (TWFE):  β={b:+.5f}  t(cl)={t:+.2f}{sig(t)}  n={r_dd['n']}, G={r_dd['G']}")

    # SAR rate ~ scs_x_mora (EEZ + yyyymm FE)
    full_s = full.dropna(subset=['sar_rate_mean', 'scs_x_mora'])
    X_dd_s = full_s[['scs_x_mora', 'moratorium']].values
    r_dd_s = twfe_ols(full_s['sar_rate_mean'].values, X_dd_s,
                      full_s['eez_id'].values, full_s['yyyymm'].values)
    b, t = r_dd_s['beta'][0], r_dd_s['t_cl'][0]
    pr(f"  SAR ~ SCS×mora (TWFE):  β={b:+.6f}  t(cl)={t:+.2f}{sig(t)}  n={r_dd_s['n']}, G={r_dd_s['G']}")

    return {
        'dfi_mora_beta': r_dfi['beta'][0], 'dfi_mora_t': r_dfi['t_cl'][0],
        'dfi_mora_t_hc1': r_dfi['t_hc1'][0],
        'dd_dfi_beta': r_dd['beta'][0], 'dd_dfi_t': r_dd['t_cl'][0],
        'ais_mora_beta': r_ais['beta'][0], 'ais_mora_t': r_ais['t_cl'][0],
    }

m_all = run_moratorium(allp, ais, "ALL CELLS")
m_off = run_moratorium(off, ais, "OFFSHORE (≥100km)")


# ══════════════════════════════════════════════════════════════
# REVENUE IMPACT
# ══════════════════════════════════════════════════════════════
pr("\n" + "═"*72)
pr("REVENUE IMPACT COMPARISON")
pr("═"*72)

def compute_revenue(price_results, panel, label):
    if 'Catch' not in price_results or price_results['Catch'] is None:
        pr(f"  {label}: no catch coefficient")
        return
    b3 = price_results['Catch']['beta']
    se = price_results['Catch']['se']

    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    sau['revenue_usd'] = sau['catch_tonnes'] * sau['price_usd_per_tonne']
    eez_avg = sau.groupby('MRGID').agg(
        catch=('catch_tonnes', 'mean'),
        rev=('revenue_usd', 'mean'),
    ).reset_index()

    v2m = panel.groupby('eez_id')['dfi_v2_mean'].mean().reset_index()
    eez_avg = eez_avg.merge(v2m, left_on='MRGID', right_on='eez_id', how='left')
    eez_avg['pct'] = np.exp(b3 * eez_avg['dfi_v2_mean'].fillna(0)) - 1
    eez_avg['catch_loss'] = eez_avg['catch'] * eez_avg['pct']
    eez_avg['rev_loss'] = eez_avg['rev'] * eez_avg['pct']

    pr(f"\n  {label} (β₃={b3:.3f} ± {se:.3f}):")
    pr(f"    Catch impact:   {eez_avg['catch_loss'].sum()/1e6:+.2f}M t/yr")
    pr(f"    Revenue impact: ${eez_avg['rev_loss'].sum()/1e9:+.2f}B/yr")
    lo = np.exp((b3-se) * eez_avg['dfi_v2_mean'].fillna(0)) - 1
    hi = np.exp((b3+se) * eez_avg['dfi_v2_mean'].fillna(0)) - 1
    pr(f"    Range (±1SE):   ${(eez_avg['rev']*lo).sum()/1e9:+.2f}B to "
       f"${(eez_avg['rev']*hi).sum()/1e9:+.2f}B")

compute_revenue(pc_all, allp, "All cells")
compute_revenue(pc_off, off, "Offshore (≥100km)")


# ══════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ══════════════════════════════════════════════════════════════
pr("\n\n" + "═"*72)
pr("SUMMARY: ALL CELLS vs OFFSHORE (≥100km)")
pr("═"*72)

pr(f"\n{'Test':<35} {'All cells':>20} {'≥100km':>20} {'Change':>12}")
pr(f"{'-'*87}")

# Displacement
pr(f"{'Displacement β':<35} {d_all['beta']:>+20.5f} {d_off['beta']:>+20.5f} "
   f"{'stronger' if abs(d_off['beta'])>abs(d_all['beta']) else 'weaker':>12}")
pr(f"{'Displacement t(cl)':<35} {d_all['t']:>+20.2f} {d_off['t']:>+20.2f}")

# Price channel
for out in ['Catch', 'Price', 'Revenue']:
    b_a = pc_all.get(out, {}).get('beta', np.nan)
    b_o = pc_off.get(out, {}).get('beta', np.nan)
    t_a = pc_all.get(out, {}).get('t', np.nan)
    t_o = pc_off.get(out, {}).get('t', np.nan)
    pr(f"{'Price: '+out+' β₃':<35} {b_a:>+20.4f} {b_o:>+20.4f} "
       f"{'stronger' if abs(b_o)>abs(b_a) else 'weaker':>12}")
    pr(f"{'Price: '+out+' t':<35} {t_a:>+20.2f} {t_o:>+20.2f} "
       f"{'→ sig' if abs(t_o)>1.96 else '→ NULL':>12}")

# Moratorium
if m_all and m_off:
    pr(f"{'Moratorium DFI β (within SCS)':<35} {m_all['dfi_mora_beta']:>+20.5f} "
       f"{m_off['dfi_mora_beta']:>+20.5f}")
    pr(f"{'Moratorium DFI t (within SCS)':<35} {m_all['dfi_mora_t']:>+20.2f} "
       f"{m_off['dfi_mora_t']:>+20.2f}")
    pr(f"{'DD: SCS×mora β':<35} {m_all['dd_dfi_beta']:>+20.5f} "
       f"{m_off['dd_dfi_beta']:>+20.5f}")
    pr(f"{'DD: SCS×mora t':<35} {m_all['dd_dfi_t']:>+20.2f} "
       f"{m_off['dd_dfi_t']:>+20.2f}")

pr(f"\nTotal time: {time()-t0:.0f}s")
