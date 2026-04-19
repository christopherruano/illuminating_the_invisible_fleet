#!/usr/bin/env python3
"""
VMS subtraction experiment: Does removing known legal fleet from VIIRS
change the displacement mediation result?

In 10 VMS countries, VIIRS detects cooperative vessels alongside dark ones.
Subtracting VMS vessel-days from VIIRS detections should yield a cleaner
dark fishing signal. If the mediation result barely changes, VIIRS
contamination by legal fleet is not driving our results.

Approach:
  1. Compute VMS share of VIIRS detections per EEZ-month
  2. Scale z_viirs down by (1 - VMS_share) to remove legal-fleet contribution
  3. Recompute DFI with adjusted VIIRS (SAR/S2 unchanged)
  4. Compare Baron-Kenny mediation: baseline vs VMS-adjusted
  5. Also compare VMS home EEZs vs non-VMS EEZs

Caveat: This is an EEZ-level approximation. The z-score adjustment is
linear scaling, not a full cell-level rebuild. Directionally valid for
a quick test; a proper version would reload cell_indices_month and
subtract VMS vessel-days from n_detect_sum at each cell.
"""

import numpy as np
import pandas as pd
import os, sys
from time import time

ROOT = "/Users/chrisruano/Research/Thesis_redux"
sys.path.insert(0, ROOT)


def pr(*a, **kw):
    print(*a, **kw, flush=True)


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# ── OLS with EEZ-clustered SE ──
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
        return None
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
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'k': k, 'G': G}


def demean_fe(arrays, eez, yr, n_iter=5):
    out = [a.copy().astype(float) for a in arrays]
    for _ in range(n_iter):
        for eid in np.unique(eez):
            m = eez == eid
            for a in out:
                a[m] -= a[m].mean()
        for yv in np.unique(yr):
            m = yr == yv
            for a in out:
                a[m] -= a[m].mean()
    return out


def run_mediation(panel, dark_col, mediator_col, outcome_col, label=''):
    """Baron-Kenny mediation with EEZ+year FE and clustered SE."""
    df = panel.dropna(subset=[outcome_col, dark_col, mediator_col,
                               'is_iuu_target', 'MRGID']).copy()
    if len(df) < 100:
        pr(f"  SKIP {label}: only {len(df)} obs")
        return None

    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    mediator = df[mediator_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)
    int_td = dwf * dark
    int_tm = dwf * mediator

    # Step 1: Total effect — Y ~ DWF + Dark + DWF×Dark
    y1, dwf1, dark1, int1 = demean_fe([y, dwf, dark, int_td], eez, yr)
    r1 = ols_cluster(y1, np.column_stack([dwf1, dark1, int1]), eez)

    # Step 2: First stage — M ~ DWF + Dark + DWF×Dark
    m2, dwf2, dark2, int2 = demean_fe([mediator, dwf, dark, int_td], eez, yr)
    r2 = ols_cluster(m2, np.column_stack([dwf2, dark2, int2]), eez)

    # Step 3: Mediation — Y ~ DWF + Dark + DWF×Dark + M + DWF×M
    y3, dwf3, dark3, int3, med3, intm3 = demean_fe(
        [y, dwf, dark, int_td, mediator, int_tm], eez, yr)
    r3 = ols_cluster(y3, np.column_stack([dwf3, dark3, int3, med3, intm3]), eez)

    if r1 is None or r2 is None or r3 is None:
        return None

    total = r1['beta'][2]
    direct = r3['beta'][2]
    first_stage = r2['beta'][2]
    med_beta = r3['beta'][3]
    med_frac = (total - direct) / total if abs(total) > 1e-10 else np.nan
    indirect = first_stage * med_beta
    sob_se = np.sqrt(first_stage**2 * r3['se'][3]**2 + med_beta**2 * r2['se'][2]**2)
    sob_t = indirect / sob_se if sob_se > 1e-10 else np.nan

    return {
        'label': label, 'n': r1['n'], 'G': r1['G'],
        'total_beta': total, 'total_se': r1['se'][2], 'total_t': r1['t'][2],
        'first_stage': first_stage, 'first_stage_t': r2['t'][2],
        'direct_beta': direct, 'direct_se': r3['se'][2], 'direct_t': r3['t'][2],
        'mediator_beta': med_beta, 'mediator_t': r3['t'][3],
        'mediation_frac': med_frac,
        'indirect': indirect, 'sobel_t': sob_t,
    }


def main():
    t0 = time()

    # ═════════════════════════════════════════════════════════════════════
    # 1. LOAD DATA
    # ═════════════════════════════════════════════════════════════════════
    pr("Loading data...")
    dfi = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    vms = pd.read_parquet(os.path.join(ROOT, 'vms/vms_eez_month.parquet'))
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))

    # VMS country home EEZ IDs (from sovereignty in cell_eez_lookup)
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs/cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov'])
    vms_isos = ['IDN', 'PER', 'CHL', 'ECU', 'PAN', 'CRI', 'BLZ', 'BRA', 'NOR', 'PNG']
    vms_home_eezs = set(eez_lk[eez_lk['iso_sov'].isin(vms_isos)]['eez_id'].unique())
    pr(f"  DFI: {dfi.shape}, VMS: {vms.shape}, VMS home EEZs: {len(vms_home_eezs)}")

    # ═════════════════════════════════════════════════════════════════════
    # 2. COMPUTE VMS SHARE OF VIIRS
    # ═════════════════════════════════════════════════════════════════════
    # Standardize types: eez_id to float, year/month to int64 (avoid int16 overflow)
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['year'] = dd['year'].astype(int)
    dd['month'] = dd['month'].astype(int)
    dfi['year'] = dfi['year'].astype(int)
    dfi['month'] = dfi['month'].astype(int)

    # Aggregate VMS across source countries per EEZ-month
    vms['eez_id_f'] = vms['eez_id'].astype(float)
    vms['year_i'] = vms['year'].astype(int)
    vms['month_i'] = vms['month'].astype(int)
    vms_agg = vms.groupby(['eez_id_f', 'year_i', 'month_i']).agg(
        vms_vessel_days=('vms_vessel_days', 'sum'),
        vms_fishing_hours=('vms_fishing_hours', 'sum'),
    ).reset_index().rename(columns={'eez_id_f': 'eez_id', 'year_i': 'year', 'month_i': 'month'})

    pr(f"  VMS agg: {vms_agg.shape}, {vms_agg['eez_id'].nunique()} EEZs")
    pr(f"  VMS year range: {vms_agg['year'].min()}-{vms_agg['year'].max()}")

    # Merge on (eez_id, year, month) — no yyyymm overflow
    m = dfi.merge(
        dd[['eez_id', 'year', 'month', 'viirs_detections', 'viirs_coverage']],
        on=['eez_id', 'year', 'month'], how='left'
    ).merge(
        vms_agg[['eez_id', 'year', 'month', 'vms_vessel_days', 'vms_fishing_hours']],
        on=['eez_id', 'year', 'month'], how='left'
    )
    m['vms_vessel_days'] = m['vms_vessel_days'].fillna(0)
    m['vms_fishing_hours'] = m['vms_fishing_hours'].fillna(0)
    m['is_home'] = m['eez_id'].isin(vms_home_eezs)

    # VMS share of VIIRS detections
    has_viirs = m['viirs_detections'] > 0
    has_vms = m['vms_vessel_days'] > 0
    both = has_viirs & has_vms

    pr(f"\n{'='*70}")
    pr("VMS SHARE OF VIIRS DETECTIONS")
    pr(f"{'='*70}")

    vms_ratio_raw = m.loc[both, 'vms_vessel_days'] / m.loc[both, 'viirs_detections']
    pr(f"  EEZ-months with both: {both.sum():,}")
    pr(f"  VMS vessel-days / VIIRS detections (uncapped):")
    pr(f"    Mean:   {vms_ratio_raw.mean():.3f}")
    pr(f"    Median: {vms_ratio_raw.median():.3f}")
    pr(f"    p75:    {vms_ratio_raw.quantile(0.75):.3f}")
    pr(f"    p90:    {vms_ratio_raw.quantile(0.90):.3f}")
    pr(f"    >100%:  {(vms_ratio_raw > 1).sum()} EEZ-months "
       f"(VMS vessel-days exceed VIIRS count)")

    # Home EEZs only
    home_both = m['is_home'] & both
    if home_both.any():
        hr = m.loc[home_both, 'vms_vessel_days'] / m.loc[home_both, 'viirs_detections']
        pr(f"\n  HOME EEZs ({home_both.sum()} EEZ-months):")
        pr(f"    Mean VMS/VIIRS:   {hr.mean():.3f}")
        pr(f"    Median:           {hr.median():.3f}")
        pr(f"    >100%:            {(hr > 1).sum()}")

    # Country breakdown
    pr("\n  By VMS country (home EEZ, mean VMS/VIIRS ratio):")
    eez_country = eez_lk[eez_lk['iso_sov'].isin(vms_isos)].drop_duplicates('eez_id')
    m_home = m[m['is_home'] & both].merge(
        eez_country[['eez_id', 'iso_sov']], on='eez_id', how='left')
    if len(m_home) > 0:
        country_stats = m_home.groupby('iso_sov').apply(
            lambda g: pd.Series({
                'mean_ratio': (g['vms_vessel_days'] / g['viirs_detections']).mean(),
                'median_ratio': (g['vms_vessel_days'] / g['viirs_detections']).median(),
                'n_months': len(g),
            })
        ).sort_values('mean_ratio', ascending=False)
        for iso, row in country_stats.iterrows():
            pr(f"    {iso}: mean={row['mean_ratio']:.3f}, "
               f"median={row['median_ratio']:.3f}, n={int(row['n_months'])}")

    # ═════════════════════════════════════════════════════════════════════
    # 3. COMPUTE VMS-ADJUSTED DFI
    # ═════════════════════════════════════════════════════════════════════
    pr(f"\n{'='*70}")
    pr("COMPUTING VMS-ADJUSTED DFI")
    pr(f"{'='*70}")

    # VMS share (capped at 1)
    m['vms_share'] = 0.0
    m.loc[has_viirs, 'vms_share'] = (
        m.loc[has_viirs, 'vms_vessel_days'] / m.loc[has_viirs, 'viirs_detections']
    ).clip(0, 1)

    # Adjust z_viirs: scale by (1 - VMS share)
    # Intuition: if VMS explains 40% of VIIRS detections, only 60% is "dark"
    m['z_viirs_adj'] = m['z_viirs_mean'] * (1 - m['vms_share'])

    # Recompute DFI from sensor z-scores (EEZ-level approximation)
    z_sar = m['z_sar_mean'].values
    z_vir = m['z_viirs_mean'].values
    z_adj = m['z_viirs_adj'].values
    z_s2 = m['z_s2_mean'].values

    ws = np.where(np.isfinite(z_sar), 0.5, 0.0)
    wv = np.where(np.isfinite(z_vir), 0.3, 0.0)
    w2 = np.where(np.isfinite(z_s2), 0.2, 0.0)
    wt = ws + wv + w2

    # Reconstructed DFI (from EEZ-level z-means — approximate)
    dfi_recon = np.where(wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_vir)
         + w2 * np.nan_to_num(z_s2)) / wt, np.nan)
    # Adjusted DFI (VMS removed from VIIRS)
    dfi_adj = np.where(wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_adj)
         + w2 * np.nan_to_num(z_s2)) / wt, np.nan)

    m['dfi_recon'] = dfi_recon
    m['dfi_adj'] = dfi_adj

    # Reconstruction quality check
    ok = np.isfinite(m['dfi_v2_mean'].values) & np.isfinite(dfi_recon)
    corr = np.corrcoef(m.loc[ok, 'dfi_v2_mean'], dfi_recon[ok])[0, 1]
    pr(f"  DFI reconstruction quality: r = {corr:.4f}")
    pr(f"    (EEZ-level z-mean weighted average vs cell-level average)")

    # Adjustment magnitude in VMS home EEZs
    home_ok = m['is_home'] & ok
    delta = m.loc[home_ok, 'dfi_adj'] - m.loc[home_ok, 'dfi_recon']
    pr(f"  DFI adjustment in VMS EEZs:")
    pr(f"    Mean Δ:  {delta.mean():+.4f}")
    pr(f"    Median Δ: {delta.median():+.4f}")
    pr(f"    SD:      {delta.std():.4f}")
    pr(f"    (Negative = DFI goes down when VMS subtracted = less 'dark' signal)")

    # ═════════════════════════════════════════════════════════════════════
    # 4. BUILD MEDIATION PANEL
    # ═════════════════════════════════════════════════════════════════════
    pr(f"\n{'='*70}")
    pr("BUILDING MEDIATION PANEL (EEZ-year, 2017-2019)")
    pr(f"{'='*70}")

    m_yr = m[m['year'].isin([2017, 2018, 2019])].copy()

    annual = m_yr.groupby(['eez_id', 'year']).agg(
        dfi_v2_mean=('dfi_v2_mean', 'mean'),
        dfi_adj_mean=('dfi_adj', 'mean'),
        dfi_recon_mean=('dfi_recon', 'mean'),
        z_viirs_mean=('z_viirs_mean', 'mean'),
        z_viirs_adj_mean=('z_viirs_adj', 'mean'),
        z_sar_mean=('z_sar_mean', 'mean'),
        vms_annual=('vms_vessel_days', 'sum'),
        vms_share_mean=('vms_share', 'mean'),
    ).reset_index()
    annual['log_vms'] = np.log1p(annual['vms_annual'])

    # SAU species panel
    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    pr(f"  SAU: {sau.shape}, {sau['MRGID'].nunique()} EEZs")

    # AIS hours
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_flag_global.parquet'))
    ais_ey = ais.groupby(['eez_id', 'year']).agg(
        ais_hours=('fishing_hours', 'sum'),
    ).reset_index()
    ais_ey['log_ais_hours'] = np.log1p(ais_ey['ais_hours'])

    # Merge
    panel = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                      how='left')
    panel = panel.merge(ais_ey, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                        how='left', suffixes=('', '_ais'))
    panel['is_vms_home'] = panel['MRGID'].isin(vms_home_eezs)

    n_all = panel.dropna(subset=['dfi_v2_mean', 'log_ais_hours', 'log_catch']).shape[0]
    n_vms = panel[panel['is_vms_home']].dropna(
        subset=['dfi_v2_mean', 'log_ais_hours', 'log_catch']).shape[0]
    n_vms_eezs = panel.loc[panel['is_vms_home'] & panel['dfi_v2_mean'].notna(),
                            'MRGID'].nunique()
    pr(f"  Complete cases: all={n_all:,}, VMS home={n_vms:,}")
    pr(f"  VMS EEZs with data: {n_vms_eezs}")

    # ═════════════════════════════════════════════════════════════════════
    # 5. MEDIATION REGRESSIONS
    # ═════════════════════════════════════════════════════════════════════
    pr(f"\n{'='*70}")
    pr("DISPLACEMENT MEDIATION: CATCH CHANNEL")
    pr(f"{'='*70}")
    pr("""
    Question: When we clean VIIRS of known legal fleet (VMS subtraction),
    does the displacement mediation fraction change?

    If barely changes → VIIRS contamination is not driving results.
    If mediation rises → legal fleet noise was masking real displacement.
    If mediation falls → legal fleet was inflating displacement signal.
    """)

    results = []

    # A. Baseline: all EEZs
    r = run_mediation(panel, 'dfi_v2_mean', 'log_ais_hours', 'log_catch',
                      'All EEZs | Baseline')
    if r:
        results.append(r)

    # B. VMS home EEZs: baseline
    vp = panel[panel['is_vms_home']].copy()
    r = run_mediation(vp, 'dfi_v2_mean', 'log_ais_hours', 'log_catch',
                      'VMS EEZs | Baseline')
    if r:
        results.append(r)

    # C. VMS home EEZs: VMS-adjusted DFI
    r = run_mediation(vp, 'dfi_adj_mean', 'log_ais_hours', 'log_catch',
                      'VMS EEZs | VMS-adjusted')
    if r:
        results.append(r)

    # D. VMS home EEZs: recon DFI (sanity — should ≈ baseline)
    r = run_mediation(vp, 'dfi_recon_mean', 'log_ais_hours', 'log_catch',
                      'VMS EEZs | Recon (check)')
    if r:
        results.append(r)

    # E. Non-VMS EEZs: baseline
    nvp = panel[~panel['is_vms_home']].copy()
    r = run_mediation(nvp, 'dfi_v2_mean', 'log_ais_hours', 'log_catch',
                      'Non-VMS EEZs | Baseline')
    if r:
        results.append(r)

    # Print comparison
    pr(f"\n{'Specification':<30} {'Total β₃':>9} {'t':>8} {'Direct β₃':>10} {'t':>8} "
       f"{'Med%':>6} {'n':>7} {'G':>4}")
    pr("-" * 92)
    for r in results:
        pr(f"{r['label']:<30} {r['total_beta']:>+9.4f} {r['total_t']:>+7.2f}{sig(r['total_t']):<1} "
           f"{r['direct_beta']:>+10.4f} {r['direct_t']:>+7.2f}{sig(r['direct_t']):<1} "
           f"{100*r['mediation_frac']:>5.1f}% {r['n']:>7,} {r['G']:>4}")

    # ── Detailed printout for key comparison ──
    baseline = [r for r in results if 'VMS EEZs | Baseline' == r['label']]
    adjusted = [r for r in results if 'VMS EEZs | VMS-adjusted' == r['label']]
    if baseline and adjusted:
        b, a = baseline[0], adjusted[0]
        pr(f"\n  KEY COMPARISON (VMS EEZs only):")
        pr(f"  {'':>25} {'Baseline':>12} {'VMS-adjusted':>12} {'Change':>10}")
        pr(f"  {'-'*60}")
        pr(f"  {'Total effect (β₃)':>25} {b['total_beta']:>+12.4f} {a['total_beta']:>+12.4f} "
           f"{a['total_beta']-b['total_beta']:>+10.4f}")
        pr(f"  {'Total t-stat':>25} {b['total_t']:>+12.2f} {a['total_t']:>+12.2f}")
        pr(f"  {'First stage (α₃)':>25} {b['first_stage']:>+12.4f} {a['first_stage']:>+12.4f}")
        pr(f"  {'First stage t':>25} {b['first_stage_t']:>+12.2f} {a['first_stage_t']:>+12.2f}")
        pr(f"  {'Direct effect (β₃′)':>25} {b['direct_beta']:>+12.4f} {a['direct_beta']:>+12.4f}")
        pr(f"  {'Mediation fraction':>25} {100*b['mediation_frac']:>11.1f}% "
           f"{100*a['mediation_frac']:>11.1f}% "
           f"{100*(a['mediation_frac']-b['mediation_frac']):>+9.1f}pp")

    # ═════════════════════════════════════════════════════════════════════
    # 6. PRICE & REVENUE CHANNELS
    # ═════════════════════════════════════════════════════════════════════
    pr(f"\n{'='*70}")
    pr("PRICE & REVENUE CHANNELS (VMS EEZs)")
    pr(f"{'='*70}")

    for outcome, out_label in [('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        pr(f"\n  {out_label}:")
        for dark_col, dlabel in [('dfi_v2_mean', 'Baseline'),
                                  ('dfi_adj_mean', 'VMS-adj')]:
            r = run_mediation(vp, dark_col, 'log_ais_hours', outcome, dlabel)
            if r:
                pr(f"    {dlabel:<12} Total={r['total_beta']:+.4f} "
                   f"(t={r['total_t']:+.2f}{sig(r['total_t'])})  "
                   f"Direct={r['direct_beta']:+.4f} "
                   f"(t={r['direct_t']:+.2f}{sig(r['direct_t'])})  "
                   f"Med={100*r['mediation_frac']:.1f}%")

    # ═════════════════════════════════════════════════════════════════════
    # 7. VMS AS REGRESSION CONTROL (alternative test)
    # ═════════════════════════════════════════════════════════════════════
    pr(f"\n{'='*70}")
    pr("ALTERNATIVE: VMS AS REGRESSION CONTROL")
    pr(f"{'='*70}")
    pr("  Adding log(VMS hours) as covariate in the total effect regression.")
    pr("  If VMS absorbs part of β₃, it means legal fleet was driving DFI signal.\n")

    df = vp.dropna(subset=['log_catch', 'dfi_v2_mean', 'log_ais_hours',
                            'is_iuu_target', 'MRGID', 'log_vms']).copy()
    if len(df) >= 100:
        dwf = df['is_iuu_target'].astype(float).values
        dark = df['dfi_v2_mean'].values.astype(float)
        y = df['log_catch'].values.astype(float)
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        vms_ctrl = df['log_vms'].values.astype(float)
        int_td = dwf * dark
        int_tv = dwf * vms_ctrl

        # Without VMS control
        y1, dwf1, d1, i1 = demean_fe([y, dwf, dark, int_td], eez, yr)
        r_no = ols_cluster(y1, np.column_stack([dwf1, d1, i1]), eez)

        # With VMS control
        y2, dwf2, d2, i2, v2, iv2 = demean_fe(
            [y, dwf, dark, int_td, vms_ctrl, int_tv], eez, yr)
        r_with = ols_cluster(y2, np.column_stack([dwf2, d2, i2, v2, iv2]), eez)

        if r_no and r_with:
            pr(f"  {'':>20} {'Without VMS':>14} {'With VMS ctrl':>14}")
            pr(f"  {'-'*50}")
            pr(f"  {'DWF×DFI (β₃)':>20} {r_no['beta'][2]:>+14.4f} {r_with['beta'][2]:>+14.4f}")
            pr(f"  {'t-stat':>20} {r_no['t'][2]:>+14.2f} {r_with['t'][2]:>+14.2f}")
            pr(f"  {'n':>20} {r_no['n']:>14,} {r_with['n']:>14,}")
            pr(f"  {'VMS coeff':>20} {'':>14} {r_with['beta'][3]:>+14.4f}")
            pr(f"  {'VMS t-stat':>20} {'':>14} {r_with['t'][3]:>+14.2f}")
            pr(f"  {'DWF×VMS':>20} {'':>14} {r_with['beta'][4]:>+14.4f}")
            pr(f"  {'DWF×VMS t':>20} {'':>14} {r_with['t'][4]:>+14.2f}")

            change = (r_with['beta'][2] - r_no['beta'][2]) / r_no['beta'][2] * 100
            pr(f"\n  β₃ change with VMS control: {change:+.1f}%")
            if abs(change) < 10:
                pr("  → VMS barely changes the DFI effect. Legal fleet noise is not driving results.")
            elif change > 0:
                pr("  → VMS control STRENGTHENS the DFI effect. Legal fleet was attenuating signal.")
            else:
                pr("  → VMS control WEAKENS the DFI effect. Some DFI signal was from legal fleet.")
        elif r_no and not r_with:
            pr("  VMS control regression: singular matrix (too few clusters for 5 regressors)")
            pr(f"  Without VMS: β₃={r_no['beta'][2]:+.4f}, t={r_no['t'][2]:+.2f}, G={r_no['G']}")

    pr(f"\nDone in {time()-t0:.1f}s")


if __name__ == '__main__':
    main()
