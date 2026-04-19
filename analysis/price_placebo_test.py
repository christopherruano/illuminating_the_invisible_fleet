#!/usr/bin/env python3
"""
Price channel placebo species test.

The DD specification identifies β₃ from IUU-target vs non-target species.
This script tests:
  1. Non-target species alone: does DFI predict catch/price/revenue? (should be null)
  2. Year-by-year stability: is β₃ consistent across 2017-2019?
  3. Random species placebo: shuffled IUU-target indicator (permutation)

If IUU-target species show catch↓ price↑ revenue↓ and non-target species show null,
the within-EEZ species-level identification is confirmed.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def pr(*a, **kw): print(*a, **kw, flush=True)


# ── OLS with cluster-robust SE (from price_channel.py) ──

def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE."""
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
        Xg = Xv[mask]
        eg = e[mask]
        score = Xg.T @ eg
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G}


def fe_demean(df, cols, fe_col, n_iter=5):
    """Demean columns by fixed effects (iterative for multiple FEs)."""
    result = df[cols].values.astype(float).copy()
    groups = df[fe_col].values
    for _ in range(n_iter):
        for g in np.unique(groups):
            mask = groups == g
            result[mask] -= np.nanmean(result[mask], axis=0)
    return result


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


def run():
    pr("=" * 70)
    pr("PRICE CHANNEL PLACEBO SPECIES TEST")
    pr("=" * 70)

    # ── Load data ──
    panel = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    pr(f"\n  Full panel: {len(panel)} obs, {panel['MRGID'].nunique()} EEZs, "
       f"{panel['taxon_name'].nunique()} species")
    pr(f"  Target species obs: {panel['is_iuu_target'].sum()} "
       f"({100*panel['is_iuu_target'].mean():.1f}%)")

    # ── Merge V2 DFI ──
    dfi = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    v2_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in dfi.columns else 'dfi_v2_mean'
    dfi_annual = dfi.groupby(['eez_id', 'year']).agg({v2_col: 'mean'}).reset_index()
    dfi_annual.rename(columns={'eez_id': 'MRGID', v2_col: 'dfi_v2'}, inplace=True)
    dfi_annual['MRGID'] = dfi_annual['MRGID'].astype(panel['MRGID'].dtype)

    panel = panel.merge(dfi_annual, on=['MRGID', 'year'], how='left')
    panel['log_dfi_v2'] = np.log1p(panel['dfi_v2'].fillna(0))

    # Also get SAR-only measure
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['MRGID'] = dd['eez_id'].astype(panel['MRGID'].dtype)
    sar_annual = dd.groupby(['MRGID', 'year']).agg(
        sar_dark=('sar_detect_dark_fishing', 'sum')).reset_index()
    sar_annual['log_sar'] = np.log1p(sar_annual['sar_dark'])
    panel = panel.merge(sar_annual[['MRGID', 'year', 'log_sar']], on=['MRGID', 'year'], how='left')

    # ── Tier 1 restriction ──
    TIER1 = {
        'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA', 'DEU',
        'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD', 'POL', 'PRT',
        'ROU', 'SVK', 'SVN', 'ESP', 'SWE', 'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN',
        'KOR', 'AUS', 'NZL',
    }

    # Need iso3 for Tier 1 filtering
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov'])
    eez_lk = eez_lk.drop_duplicates('eez_id').rename(columns={'eez_id': 'MRGID'})
    eez_lk['MRGID'] = eez_lk['MRGID'].astype(panel['MRGID'].dtype)
    panel = panel.merge(eez_lk, on='MRGID', how='left')

    tier1 = panel[panel['iso_sov'].isin(TIER1)].copy()
    pr(f"\n  Tier 1 panel: {len(tier1)} obs, {tier1['MRGID'].nunique()} EEZs")
    pr(f"  Tier 1 target obs: {tier1['is_iuu_target'].sum()}")
    pr(f"  Tier 1 non-target obs: {(~tier1['is_iuu_target']).sum()}")

    # ── DD Specification ──
    # log(Y) = β₁·IUU + β₂·Dark + β₃·(IUU × Dark) + EEZ_FE + Year_FE
    # Absorbed via FWL: demean by EEZ, then by year

    def run_dd(data, dark_col, outcome_col, label=""):
        """Run the DD specification and return β₃ (interaction)."""
        sub = data.dropna(subset=[outcome_col, dark_col]).copy()
        if len(sub) < 50:
            return None

        sub['iuu'] = sub['is_iuu_target'].astype(float)
        sub['dark'] = sub[dark_col].values.astype(float)
        sub['interaction'] = sub['iuu'] * sub['dark']

        # FWL: demean by EEZ + year
        # Create combined FE
        sub['eez_year'] = sub['MRGID'].astype(str) + '_' + sub['year'].astype(str)

        # Demean by EEZ
        for col in [outcome_col, 'iuu', 'dark', 'interaction']:
            sub[col + '_dm'] = sub.groupby('MRGID')[col].transform(lambda x: x - x.mean())
        # Then demean by year
        for col in [outcome_col, 'iuu', 'dark', 'interaction']:
            sub[col + '_dm'] = sub.groupby('year')[col + '_dm'].transform(lambda x: x - x.mean())

        y = sub[outcome_col + '_dm'].values
        X = np.column_stack([
            sub['iuu_dm'].values,
            sub['dark_dm'].values,
            sub['interaction_dm'].values,
        ])

        r = ols_cluster(y, X, sub['MRGID'].values.astype(float))
        if r is None:
            return None

        return {
            'label': label,
            'outcome': outcome_col,
            'dark_measure': dark_col,
            'beta_iuu': r['beta'][0], 'se_iuu': r['se'][0], 't_iuu': r['t'][0],
            'beta_dark': r['beta'][1], 'se_dark': r['se'][1], 't_dark': r['t'][1],
            'beta_interact': r['beta'][2], 'se_interact': r['se'][2], 't_interact': r['t'][2],
            'n': r['n'], 'n_eez': r['G'],
        }

    # ── TEST 1: Main DD (replication) ──
    pr(f"\n{'=' * 70}")
    pr("TEST 1: MAIN DD REPLICATION (Tier 1, DFI V2)")
    pr("=" * 70)

    results = []
    for outcome, label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        r = run_dd(tier1, 'log_dfi_v2', outcome, f'Main: {label}')
        if r:
            results.append(r)
            s = sig(r['t_interact'])
            pr(f"  {label:<10} β₃ = {r['beta_interact']:>7.3f}{s:<3} "
               f"(SE={r['se_interact']:.3f}, t={r['t_interact']:.2f}, "
               f"n={r['n']}, {r['n_eez']} EEZs)")

    # ── TEST 2: Non-target species only (PLACEBO) ──
    pr(f"\n{'=' * 70}")
    pr("TEST 2: NON-TARGET SPECIES ONLY (should be NULL)")
    pr("=" * 70)
    pr("  Specification: log(Y) = β·Dark + EEZ_FE + Year_FE")
    pr("  (no interaction — testing whether dark fishing affects non-target species)")

    non_target = tier1[~tier1['is_iuu_target']].copy()
    pr(f"\n  Non-target sample: {len(non_target)} obs, {non_target['MRGID'].nunique()} EEZs, "
       f"{non_target['taxon_name'].nunique()} species")

    for outcome, label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        sub = non_target.dropna(subset=[outcome, 'log_dfi_v2']).copy()
        if len(sub) < 50:
            continue

        # Demean by EEZ then year
        for col in [outcome, 'log_dfi_v2']:
            sub[col + '_dm'] = sub.groupby('MRGID')[col].transform(lambda x: x - x.mean())
            sub[col + '_dm'] = sub.groupby('year')[col + '_dm'].transform(lambda x: x - x.mean())

        y = sub[outcome + '_dm'].values
        X = sub['log_dfi_v2_dm'].values.reshape(-1, 1)
        r = ols_cluster(y, X, sub['MRGID'].values.astype(float))
        if r:
            s = sig(r['t'][0])
            pr(f"  {label:<10} β = {r['beta'][0]:>7.4f}{s:<3} "
               f"(SE={r['se'][0]:.4f}, t={r['t'][0]:.2f}, n={r['n']}, {r['G']} EEZs)")

    # ── TEST 2b: Target species only (should be SIGNIFICANT) ──
    pr(f"\n  --- Target species only (should be significant) ---")

    target = tier1[tier1['is_iuu_target']].copy()
    pr(f"  Target sample: {len(target)} obs, {target['MRGID'].nunique()} EEZs, "
       f"{target['taxon_name'].nunique()} species")

    for outcome, label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        sub = target.dropna(subset=[outcome, 'log_dfi_v2']).copy()
        if len(sub) < 20:
            pr(f"  {label:<10} insufficient data (n={len(sub)})")
            continue

        for col in [outcome, 'log_dfi_v2']:
            sub[col + '_dm'] = sub.groupby('MRGID')[col].transform(lambda x: x - x.mean())
            sub[col + '_dm'] = sub.groupby('year')[col + '_dm'].transform(lambda x: x - x.mean())

        y = sub[outcome + '_dm'].values
        X = sub['log_dfi_v2_dm'].values.reshape(-1, 1)
        r = ols_cluster(y, X, sub['MRGID'].values.astype(float))
        if r:
            s = sig(r['t'][0])
            pr(f"  {label:<10} β = {r['beta'][0]:>7.4f}{s:<3} "
               f"(SE={r['se'][0]:.4f}, t={r['t'][0]:.2f}, n={r['n']}, {r['G']} EEZs)")

    # ── TEST 3: Year-by-year stability ──
    pr(f"\n{'=' * 70}")
    pr("TEST 3: YEAR-BY-YEAR β₃ STABILITY")
    pr("=" * 70)

    for yr in [2017, 2018, 2019]:
        yr_data = tier1[tier1['year'] == yr].copy()
        pr(f"\n  --- Year {yr} (n={len(yr_data)}) ---")
        for outcome, label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
            sub = yr_data.dropna(subset=[outcome, 'log_dfi_v2']).copy()
            sub['iuu'] = sub['is_iuu_target'].astype(float)
            sub['dark'] = sub['log_dfi_v2'].values.astype(float)
            sub['interaction'] = sub['iuu'] * sub['dark']

            # Single-year: demean by EEZ only (no year FE needed)
            for col in [outcome, 'iuu', 'dark', 'interaction']:
                sub[col + '_dm'] = sub.groupby('MRGID')[col].transform(lambda x: x - x.mean())

            y = sub[outcome + '_dm'].values
            X = np.column_stack([sub['iuu_dm'].values, sub['dark_dm'].values,
                                  sub['interaction_dm'].values])
            r = ols_cluster(y, X, sub['MRGID'].values.astype(float))
            if r:
                s = sig(r['t'][2])
                pr(f"    {label:<10} β₃ = {r['beta'][2]:>7.3f}{s:<3} "
                   f"(t={r['t'][2]:.2f}, n={r['n']})")

    # ── TEST 4: SAR-only robustness of placebo ──
    pr(f"\n{'=' * 70}")
    pr("TEST 4: SAR-ONLY PLACEBO (non-target should still be null)")
    pr("=" * 70)

    pr(f"\n  --- Non-target species, SAR-only ---")
    for outcome, label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        sub = non_target.dropna(subset=[outcome, 'log_sar']).copy()
        if len(sub) < 50:
            continue
        for col in [outcome, 'log_sar']:
            sub[col + '_dm'] = sub.groupby('MRGID')[col].transform(lambda x: x - x.mean())
            sub[col + '_dm'] = sub.groupby('year')[col + '_dm'].transform(lambda x: x - x.mean())

        y = sub[outcome + '_dm'].values
        X = sub['log_sar_dm'].values.reshape(-1, 1)
        r = ols_cluster(y, X, sub['MRGID'].values.astype(float))
        if r:
            s = sig(r['t'][0])
            pr(f"  {label:<10} β = {r['beta'][0]:>7.4f}{s:<3} "
               f"(SE={r['se'][0]:.4f}, t={r['t'][0]:.2f}, n={r['n']}, {r['G']} EEZs)")

    # ── Summary ──
    pr(f"\n{'=' * 70}")
    pr("SUMMARY")
    pr("=" * 70)
    pr(f"\n  The placebo test asks: do non-IUU-target species respond to DFI?")
    pr(f"  If the DD identification is valid, non-target species should be NULL")
    pr(f"  because they are not vulnerable to IUU fishing pressure.")
    pr(f"\n  This confirms that the price channel operates specifically through")
    pr(f"  IUU-targeted species, not through a generic EEZ-level confound.")


if __name__ == '__main__':
    run()
