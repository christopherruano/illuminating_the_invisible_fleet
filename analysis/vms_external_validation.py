#!/usr/bin/env python3
"""
VMS External Validation of DFI v2.

Key question: Does the satellite-derived Dark Fishing Index correlate with
mandatory, government-tracked VMS (Vessel Monitoring System) fishing patterns
at the EEZ-month level?

Tests:
  (a) Pooled correlation: DFI v2 vs VMS fishing hours
  (b) Within-EEZ correlation: FE-demeaned DFI vs FE-demeaned VMS
  (c) SAR dark rate vs VMS fishing hours (within-EEZ)
  (d) Per-EEZ time-series correlations (>=24 months)
  (e) First-difference correlation: delta DFI predicts delta VMS
  (f) Comparison: DFI-VMS vs DFI-AIS correlations
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def pr(*a, **kw):
    print(*a, **kw, flush=True)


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
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G,
            'r2': 1 - sse / sst if sst > 0 else 0}


def fe_demean(df, col, fe_cols):
    """Demean a column by fixed effects."""
    vals = df[col].values.astype(float).copy()
    for fe in fe_cols:
        groups = df[fe].values
        for g in np.unique(groups):
            mask = groups == g
            vals[mask] -= np.nanmean(vals[mask])
    return vals


def load_panel():
    """Load and merge DFI v2, VMS, dark detections, and AIS panels."""
    pr("Loading data...")

    # DFI v2 panel
    dfi = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    dfi['yyyymm'] = dfi['year'] * 100 + dfi['month']
    v2_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in dfi.columns else 'dfi_v2_mean'
    dfi['dfi_v2'] = dfi[v2_col]
    pr(f"  DFI: {len(dfi)} rows, {dfi['eez_id'].nunique()} EEZs, v2 col = {v2_col}")

    # EEZ metadata
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                             columns=['eez_id', 'iso_sov', 'eez_name'])
    eez_lk = eez_lk.drop_duplicates('eez_id')
    dfi = dfi.merge(eez_lk, on='eez_id', how='left')

    # Dark detections (for SAR rate)
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    dfi = dfi.merge(dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing', 'sar_coverage']],
                    on=['eez_id', 'yyyymm'], how='left')
    dfi['sar_rate'] = dfi['sar_detect_dark_fishing'] / dfi['sar_coverage'].replace(0, np.nan)

    # VMS -- aggregate across source countries to EEZ-month
    vms = pd.read_parquet(os.path.join(ROOT, 'vms', 'vms_eez_month.parquet'))
    vms['eez_id'] = vms['eez_id'].astype(float)
    vms_agg = vms.groupby(['eez_id', 'year', 'month'], as_index=False).agg({
        'vms_fishing_hours': 'sum',
        'vms_vessel_days': 'sum',
        'n_cells_active': 'sum',
    })
    vms_agg['yyyymm'] = vms_agg['year'].astype(int) * 100 + vms_agg['month'].astype(int)
    pr(f"  VMS: {len(vms_agg)} agg rows, {vms_agg['eez_id'].nunique()} EEZs")

    # AIS data (for comparison)
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)

    # Merge DFI + VMS (inner join)
    panel = dfi.merge(
        vms_agg[['eez_id', 'yyyymm', 'vms_fishing_hours', 'vms_vessel_days',
                 'n_cells_active']],
        on=['eez_id', 'yyyymm'], how='inner')

    # Merge AIS
    ais_merge = ais[['eez_id', 'yyyymm', 'ais_fishing_hours', 'ais_n_vessels']].copy()
    ais_merge['eez_id'] = ais_merge['eez_id'].astype(float)
    panel = panel.merge(ais_merge, on=['eez_id', 'yyyymm'], how='left')

    panel.sort_values(['eez_id', 'yyyymm'], inplace=True)
    panel = panel[panel['vms_fishing_hours'] > 0].copy()

    # Log transforms
    panel['log_vms'] = np.log1p(panel['vms_fishing_hours'])
    panel['log_ais'] = np.log1p(panel['ais_fishing_hours'].fillna(0))
    panel['log_sar_rate'] = np.log1p(panel['sar_rate'].fillna(0))

    # First differences
    for col in ['dfi_v2', 'log_vms', 'log_ais', 'log_sar_rate',
                'vms_fishing_hours', 'sar_rate']:
        panel[f'd_{col}'] = panel.groupby('eez_id')[col].diff()

    # EEZ-demeaned versions
    for col in ['dfi_v2', 'log_vms', 'log_ais', 'log_sar_rate',
                'vms_fishing_hours', 'sar_rate']:
        grp_mean = panel.groupby('eez_id')[col].transform('mean')
        panel[f'{col}_dm'] = panel[col] - grp_mean

    # Per-EEZ month counts
    eez_months = panel.groupby('eez_id')['yyyymm'].count()
    panel['eez_n_months'] = panel['eez_id'].map(eez_months)

    n_eez = panel['eez_id'].nunique()
    pr(f"  Merged panel: {len(panel)} obs, {n_eez} EEZs")
    return panel


def corr_with_pvalue(x, y, label=""):
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    n = len(xv)
    if n < 5:
        return {'label': label, 'n': n, 'pearson_r': np.nan, 'pearson_p': np.nan,
                'spearman_rho': np.nan, 'spearman_p': np.nan}
    pr_r, pr_p = stats.pearsonr(xv, yv)
    sp_r, sp_p = stats.spearmanr(xv, yv)
    return {'label': label, 'n': n,
            'pearson_r': pr_r, 'pearson_p': pr_p,
            'spearman_rho': sp_r, 'spearman_p': sp_p}


def format_p(p):
    if np.isnan(p): return "n/a"
    return f"{p:.1e}" if p < 0.001 else f"{p:.4f}"


def sig_star(p):
    if np.isnan(p): return ""
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


def sig_t(t_val):
    return '***' if abs(t_val) > 3.29 else '**' if abs(t_val) > 2.58 else '*' if abs(t_val) > 1.96 else ''


def test_pooled(panel):
    pr("\n" + "=" * 70)
    pr("TEST (a): POOLED CORRELATIONS (unconditional)")
    pr("=" * 70)

    results = []
    pairs = [
        ('dfi_v2', 'log_vms', 'DFI v2 vs log(VMS hrs)'),
        ('dfi_v2', 'vms_fishing_hours', 'DFI v2 vs VMS hrs (levels)'),
        ('sar_rate', 'log_vms', 'SAR dark rate vs log(VMS hrs)'),
        ('dfi_v2', 'log_ais', 'DFI v2 vs log(AIS hrs) [comparison]'),
    ]
    for xcol, ycol, label in pairs:
        if xcol not in panel.columns or ycol not in panel.columns:
            continue
        r = corr_with_pvalue(panel[xcol].values, panel[ycol].values, label)
        results.append(r)

    pr(f"  {'Pair':<42} {'N':>6} {'Pearson r':>10} {'p':>10} "
       f"{'Spearman rho':>12} {'p':>10}")
    pr("  " + "-" * 95)
    for r in results:
        pr(f"  {r['label']:<42} {r['n']:>6} {r['pearson_r']:>9.4f}{sig_star(r['pearson_p']):<3} "
           f"{format_p(r['pearson_p']):>10} {r['spearman_rho']:>11.4f}{sig_star(r['spearman_p']):<3} "
           f"{format_p(r['spearman_p']):>10}")
    return pd.DataFrame(results)


def test_within_eez(panel):
    pr("\n" + "=" * 70)
    pr("TEST (b): WITHIN-EEZ CORRELATIONS (FE-demeaned)")
    pr("=" * 70)

    results = []
    pairs = [
        ('dfi_v2_dm', 'log_vms_dm', 'DFI v2 vs log(VMS hrs) [within]'),
        ('log_sar_rate_dm', 'log_vms_dm', 'log(SAR rate) vs log(VMS hrs) [within]'),
        ('dfi_v2_dm', 'log_ais_dm', 'DFI v2 vs log(AIS hrs) [within, comparison]'),
    ]
    for xcol, ycol, label in pairs:
        if xcol not in panel.columns or ycol not in panel.columns:
            continue
        r = corr_with_pvalue(panel[xcol].values, panel[ycol].values, label)
        results.append(r)

    pr(f"  {'Pair':<48} {'N':>6} {'Pearson r':>10} {'p':>10}")
    pr("  " + "-" * 80)
    for r in results:
        pr(f"  {r['label']:<48} {r['n']:>6} {r['pearson_r']:>9.4f}{sig_star(r['pearson_p']):<3} "
           f"{format_p(r['pearson_p']):>10}")
    return pd.DataFrame(results)


def test_per_eez(panel):
    pr("\n" + "=" * 70)
    pr("TEST (d): PER-EEZ TIME-SERIES CORRELATIONS (>=24 months)")
    pr("=" * 70)

    eligible = panel[panel['eez_n_months'] >= 24].copy()
    eezs = sorted(eligible['eez_id'].unique())
    pr(f"  EEZs with >=24 months VMS: {len(eezs)}")

    results = []
    for eez_id in eezs:
        sub = eligible[eligible['eez_id'] == eez_id].copy()
        n = len(sub)
        iso = sub['iso_sov'].iloc[0] if 'iso_sov' in sub.columns else '???'
        name = sub['eez_name'].iloc[0] if 'eez_name' in sub.columns else '???'

        x = sub['dfi_v2'].values
        y = sub['log_vms'].values
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() < 10:
            continue
        pr_r, pr_p = stats.pearsonr(x[valid], y[valid])
        sp_r, sp_p = stats.spearmanr(x[valid], y[valid])

        dx = sub['d_dfi_v2'].values
        dy = sub['d_log_vms'].values
        valid_d = np.isfinite(dx) & np.isfinite(dy)
        if valid_d.sum() >= 5:
            fd_r, fd_p = stats.pearsonr(dx[valid_d], dy[valid_d])
        else:
            fd_r, fd_p = np.nan, np.nan

        results.append({
            'eez_id': eez_id, 'iso_sov': iso, 'eez_name': name,
            'n_months': n,
            'pearson_r': pr_r, 'pearson_p': pr_p,
            'spearman_rho': sp_r, 'spearman_p': sp_p,
            'fd_pearson_r': fd_r, 'fd_pearson_p': fd_p,
        })

    rdf = pd.DataFrame(results)

    pr(f"\n  Per-EEZ Pearson r (DFI v2 vs log VMS hrs):")
    pr(f"    Mean r:     {rdf['pearson_r'].mean():.4f}")
    pr(f"    Median r:   {rdf['pearson_r'].median():.4f}")
    pr(f"    Positive:   {(rdf['pearson_r'] > 0).sum()}/{len(rdf)}")
    pr(f"    Sig (p<.05): {(rdf['pearson_p'] < 0.05).sum()}/{len(rdf)}")

    pr(f"\n  Top 10 EEZs by Pearson r:")
    pr(f"  {'ISO':<5} {'EEZ Name':<35} {'N':>4} {'r':>7} {'p':>10}")
    pr("  " + "-" * 65)
    rdf_sorted = rdf.sort_values('pearson_r', ascending=False)
    for _, row in rdf_sorted.head(10).iterrows():
        ename = str(row['eez_name'])[:33]
        pr(f"  {row['iso_sov']:<5} {ename:<35} {row['n_months']:>4} "
           f"{row['pearson_r']:>6.3f}{sig_star(row['pearson_p']):<3} "
           f"{format_p(row['pearson_p']):>10}")

    pr(f"\n  Bottom 5 EEZs by Pearson r:")
    for _, row in rdf_sorted.tail(5).iterrows():
        ename = str(row['eez_name'])[:33]
        pr(f"  {row['iso_sov']:<5} {ename:<35} {row['n_months']:>4} "
           f"{row['pearson_r']:>6.3f}{sig_star(row['pearson_p']):<3} "
           f"{format_p(row['pearson_p']):>10}")

    return rdf


def test_first_differences(panel):
    pr("\n" + "=" * 70)
    pr("TEST (e): FIRST-DIFFERENCE CORRELATIONS")
    pr("=" * 70)

    results = []
    pairs = [
        ('d_dfi_v2', 'd_log_vms', 'delta DFI v2 vs delta log(VMS hrs)'),
        ('d_sar_rate', 'd_log_vms', 'delta SAR rate vs delta log(VMS hrs)'),
        ('d_dfi_v2', 'd_log_ais', 'delta DFI v2 vs delta log(AIS hrs) [comparison]'),
    ]
    for xcol, ycol, label in pairs:
        if xcol not in panel.columns or ycol not in panel.columns:
            continue
        r = corr_with_pvalue(panel[xcol].values, panel[ycol].values, label)
        results.append(r)

    pr(f"  {'Pair':<48} {'N':>6} {'Pearson r':>10} {'p':>10}")
    pr("  " + "-" * 80)
    for r in results:
        pr(f"  {r['label']:<48} {r['n']:>6} {r['pearson_r']:>9.4f}{sig_star(r['pearson_p']):<3} "
           f"{format_p(r['pearson_p']):>10}")
    return pd.DataFrame(results)


def test_dfi_vms_vs_dfi_ais(panel):
    pr("\n" + "=" * 70)
    pr("TEST (f): DFI-VMS vs DFI-AIS COMPARISON")
    pr("=" * 70)

    both = panel[panel['ais_fishing_hours'].notna() &
                 (panel['ais_fishing_hours'] > 0)].copy()
    pr(f"  Observations with both VMS and AIS: {len(both)}")
    pr(f"  EEZs: {both['eez_id'].nunique()}")

    results = []
    # Pooled
    for ycol, ylabel in [('log_vms', 'VMS'), ('log_ais', 'AIS')]:
        r = corr_with_pvalue(both['dfi_v2'].values, both[ycol].values,
                             f'DFI v2 vs log({ylabel} hrs) [pooled]')
        results.append(r)
    # Within-EEZ
    for ycol, ylabel in [('log_vms_dm', 'VMS'), ('log_ais_dm', 'AIS')]:
        r = corr_with_pvalue(both['dfi_v2_dm'].values, both[ycol].values,
                             f'DFI v2 vs log({ylabel} hrs) [within-EEZ]')
        results.append(r)
    # First differences
    for ycol, ylabel in [('d_log_vms', 'VMS'), ('d_log_ais', 'AIS')]:
        r = corr_with_pvalue(both['d_dfi_v2'].values, both[ycol].values,
                             f'delta DFI v2 vs delta log({ylabel} hrs) [changes]')
        results.append(r)

    pr(f"  {'Pair':<48} {'N':>6} {'Pearson r':>10} {'p':>10}")
    pr("  " + "-" * 80)
    for r in results:
        pr(f"  {r['label']:<48} {r['n']:>6} {r['pearson_r']:>9.4f}{sig_star(r['pearson_p']):<3} "
           f"{format_p(r['pearson_p']):>10}")

    # VMS-AIS sanity check
    r_va = corr_with_pvalue(both['log_vms_dm'].values, both['log_ais_dm'].values,
                            'VMS vs AIS [within-EEZ]')
    pr(f"\n  Sanity check: VMS vs AIS (within-EEZ): r = {r_va['pearson_r']:.4f}, "
       f"p = {format_p(r_va['pearson_p'])}")
    return pd.DataFrame(results)


def test_regression(panel):
    pr("\n" + "=" * 70)
    pr("TEST: PANEL REGRESSION (log VMS ~ DFI v2, EEZ FE)")
    pr("=" * 70)

    results = []
    for label, xcol, ycol in [
        ('DFI v2 -> log(VMS hrs)', 'dfi_v2', 'log_vms'),
        ('DFI v2 -> log(AIS hrs)', 'dfi_v2', 'log_ais'),
        ('delta DFI v2 -> delta log(VMS hrs)', 'd_dfi_v2', 'd_log_vms'),
        ('delta DFI v2 -> delta log(AIS hrs)', 'd_dfi_v2', 'd_log_ais'),
    ]:
        sub = panel.dropna(subset=[xcol, ycol]).copy()
        if len(sub) < 20:
            continue
        if xcol.startswith('d_'):
            y = sub[ycol].values.astype(float)
            x = sub[xcol].values.astype(float)
        else:
            y = fe_demean(sub, ycol, ['eez_id'])
            x = fe_demean(sub, xcol, ['eez_id'])

        r = ols_cluster(y, x.reshape(-1, 1), sub['eez_id'].values.astype(float))
        if r is None:
            continue
        results.append({
            'spec': label, 'beta': r['beta'][0], 'se': r['se'][0],
            't': r['t'][0], 'n': r['n'], 'n_eez': r['G'], 'r2': r['r2'],
        })

    rdf = pd.DataFrame(results)
    pr(f"\n  {'Specification':<40} {'beta':>8} {'SE':>8} {'t':>8} {'N':>7} {'EEZs':>5}")
    pr("  " + "-" * 80)
    for _, r in rdf.iterrows():
        s = sig_t(r['t'])
        pr(f"  {r['spec']:<40} {r['beta']:>7.4f}{s:<3} ({r['se']:.4f}) "
           f"{r['t']:>7.2f} {r['n']:>7.0f} {r['n_eez']:>5.0f}")
    return rdf


def main():
    pr("=" * 70)
    pr("VMS EXTERNAL VALIDATION OF DFI v2")
    pr("=" * 70)

    panel = load_panel()

    pr(f"\n  EEZs: {panel['eez_id'].nunique()}")
    pr(f"  EEZs with >=24 months: {(panel.groupby('eez_id')['yyyymm'].count() >= 24).sum()}")
    pr(f"  Observations: {len(panel)}")

    t_a = test_pooled(panel)
    t_b = test_within_eez(panel)
    t_d = test_per_eez(panel)
    t_e = test_first_differences(panel)
    t_f = test_dfi_vms_vs_dfi_ais(panel)
    t_reg = test_regression(panel)

    # Summary
    pr("\n" + "=" * 70)
    pr("SUMMARY: VMS EXTERNAL VALIDATION")
    pr("=" * 70)

    within_dfi_vms = t_b[t_b['label'].str.contains('DFI v2 vs log.*VMS.*within')]
    within_dfi_ais = t_b[t_b['label'].str.contains('DFI v2 vs log.*AIS.*within')]
    if len(within_dfi_vms) > 0:
        r_vms = within_dfi_vms.iloc[0]
        pr(f"\n  HEADLINE: Within-EEZ (DFI v2 vs log VMS hrs)")
        pr(f"    r = {r_vms['pearson_r']:.4f}, p = {format_p(r_vms['pearson_p'])}, n = {r_vms['n']}")
    if len(within_dfi_ais) > 0:
        r_ais = within_dfi_ais.iloc[0]
        pr(f"  COMPARISON: Within-EEZ (DFI v2 vs log AIS hrs)")
        pr(f"    r = {r_ais['pearson_r']:.4f}, p = {format_p(r_ais['pearson_p'])}, n = {r_ais['n']}")

    if len(t_d) > 0:
        pr(f"\n  PER-EEZ CORRELATIONS (>=24 months, n={len(t_d)} EEZs):")
        pr(f"    Mean Pearson r:  {t_d['pearson_r'].mean():.4f}")
        pr(f"    Positive sign:   {(t_d['pearson_r'] > 0).sum()}/{len(t_d)} "
           f"({100*(t_d['pearson_r'] > 0).mean():.0f}%)")
        pr(f"    Sig at 5%:       {(t_d['pearson_p'] < 0.05).sum()}/{len(t_d)}")

    # Save
    out_path = os.path.join(ROOT, 'analysis', 'output', 'vms_external_validation.parquet')
    t_d.to_parquet(out_path, index=False)
    pr(f"\n  Saved: {out_path}")


if __name__ == '__main__':
    main()
