#!/usr/bin/env python3
"""
DFI without residualization — enforcement sweep only.

Builds DFI_nr (no residualization: Bayesian smooth → log → z-score → weight)
then sweeps SAR/VIIRS/S2 weights on:
  1. Spending vs institutions horse race (OECD)
  2. Legal origin IV (full sample)
"""
import numpy as np
import pandas as pd
import os, sys
from time import time
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

SCHEMES = [
    ('50/30/20', 0.5, 0.3, 0.2),
    ('60/20/20', 0.6, 0.2, 0.2),
    ('70/15/15', 0.7, 0.15, 0.15),
    ('80/10/10', 0.8, 0.1, 0.1),
]

NEEDED_COLS = [
    'i_lat', 'i_lon', 'year', 'month', 'eez_id',
    'n_detect_sum', 'cvg_sum',
    'n_detect_dark_fishing', 'n_scenes',
    's2_detect_dark_vessel', 's2_effective_cov',
]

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


def build_no_resid_zscores():
    """
    Stream cell indices, compute per-sensor z-scores WITHOUT residualization.
    Store per-cell z-scores, aggregate to EEZ-month.
    """
    pr("=== Building per-sensor z-scores (NO residualization) ===")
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

        # Log → z-score (NO residualization)
        log_sar = np.where(has_sar, np.log(sar_rate), np.nan)
        log_viirs = np.where(has_viirs, np.log(viirs_rate), np.nan)
        log_s2 = np.where(has_s2, np.log(s2_rate), np.nan)

        z_sar = _zscore(log_sar)
        z_viirs = _zscore(log_viirs)
        z_s2 = _zscore(log_s2)

        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])

        tmp = pd.DataFrame({
            'eez_id': df['eez_id'].values,
            'z_sar': z_sar, 'z_viirs': z_viirs, 'z_s2': z_s2,
        })
        agg = tmp.groupby('eez_id', sort=False).agg(
            z_sar_mean=('z_sar', 'mean'),
            z_viirs_mean=('z_viirs', 'mean'),
            z_s2_mean=('z_s2', 'mean'),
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


def reweight(panel, w_sar, w_viirs, w_s2):
    """Reweight DFI from stored non-residualized z-scores."""
    z_sar = panel['z_sar_mean'].values.astype(float)
    z_viirs = panel['z_viirs_mean'].values.astype(float)
    z_s2 = panel['z_s2_mean'].values.astype(float)
    ws = np.where(np.isfinite(z_sar), w_sar, 0.0)
    wv = np.where(np.isfinite(z_viirs), w_viirs, 0.0)
    w2 = np.where(np.isfinite(z_s2), w_s2, 0.0)
    wt = ws + wv + w2
    return np.where(
        wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
        np.nan
    )


def run_enforcement_sweep(panel_nr):
    """For each weight scheme, aggregate to country and run horse race + IV."""
    pr("\n=== ENFORCEMENT SWEEP ===")

    eez_lk = pd.read_parquet(ROOT / 'eezs' / 'cell_eez_lookup.parquet',
                              columns=['eez_id', 'iso_sov', 'cell_ll_lat', 'cell_ll_lon'])
    eez_meta = eez_lk.drop_duplicates('eez_id')
    panel_nr = panel_nr.merge(eez_meta[['eez_id', 'iso_sov']], on='eez_id', how='left')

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

    # OECD spending
    oecd = pd.read_parquet(ROOT / 'enforcement' / 'oecd_analysis_panel.parquet')

    hr_results = []
    iv_results = []

    for label, w_sar, w_viirs, w_s2 in SCHEMES:
        pr(f"\n{'='*60}")
        pr(f"WEIGHTS: {label}")
        pr(f"{'='*60}")

        panel_nr['dfi_nr'] = reweight(panel_nr, w_sar, w_viirs, w_s2)

        # Country aggregate
        country = panel_nr.groupby('iso_sov').agg(
            dfi_mean=('dfi_nr', 'mean'),
        ).reset_index().rename(columns={'iso_sov': 'iso3'})
        country['rank_dfi'] = country['dfi_mean'].rank(pct=True)
        country['common_law'] = country['iso3'].map(
            lambda x: 1.0 if LEGAL_ORIGIN.get(x) == 'common_law' else 0.0)

        df = country.merge(geo[['iso3'] + GEO_COLS], on='iso3', how='left')
        df = df.merge(wb_avg, on='iso3', how='left')

        # Diagnostic
        cl_y = df[df['common_law']==1]['dfi_mean']
        cl_n = df[df['common_law']==0]['dfi_mean']
        rho = stats.spearmanr(
            df.dropna(subset=['dfi_mean'])['dfi_mean'],
            df.dropna(subset=['dfi_mean'])['rank_dfi']
        )[0]
        pr(f"  CL mean DFI={cl_y.mean():+.4f} vs non-CL={cl_n.mean():+.4f}")

        # --- HORSE RACE ---
        pr("  --- Horse Race ---")
        oecd_tmp = oecd.copy()
        oecd_dfi = country[['iso3', 'dfi_mean']].rename(columns={'dfi_mean': 'dfi_nr'})
        oecd_tmp = oecd_tmp.merge(oecd_dfi, on='iso3', how='left')
        oecd_tmp['dfi_mean'] = oecd_tmp['dfi_nr']

        for gc in GEO_COLS:
            if gc not in oecd_tmp.columns:
                oecd_tmp[gc] = oecd_tmp['iso3'].map(geo.set_index('iso3')[gc])
        if 'control_of_corruption' not in oecd_tmp.columns:
            oecd_tmp['control_of_corruption'] = oecd_tmp['iso3'].map(
                wb_avg.set_index('iso3')['control_of_corruption'])
        if 'log_enforcement' not in oecd_tmp.columns and 'enforcement' in oecd_tmp.columns:
            oecd_tmp['log_enforcement'] = np.log(oecd_tmp['enforcement'].clip(lower=1))

        for spec_name, x_cols in [
            ('CoC only', ['control_of_corruption']),
            ('Spend only', ['log_enforcement']),
            ('Horse race', ['control_of_corruption', 'log_enforcement']),
        ]:
            all_x = x_cols + GEO_COLS
            valid = oecd_tmp[['dfi_mean'] + all_x].dropna()
            if len(valid) < 8:
                continue
            X = sm.add_constant(valid[all_x])
            model = sm.OLS(valid['dfi_mean'], X).fit(cov_type='HC1')
            for var in x_cols:
                pr(f"    {spec_name}: {var}  β={model.params[var]:+.4f}  "
                   f"t={model.tvalues[var]:+.2f}{sig(model.tvalues[var])}  n={int(model.nobs)}")
                hr_results.append({
                    'weights': label, 'spec': spec_name, 'variable': var,
                    'beta': model.params[var], 't': model.tvalues[var],
                    'p': model.pvalues[var], 'n': int(model.nobs),
                    'r2': model.rsquared,
                })

        # --- IV ---
        pr("  --- Legal Origin IV ---")
        for outcome, out_label in [('rank_dfi', 'rank(DFI)'), ('dfi_mean', 'raw DFI')]:
            all_vars = [outcome, 'rule_of_law', 'common_law', 'abs_lat']
            valid = df[all_vars].dropna()
            n = len(valid)
            if n < 20:
                continue

            # First stage
            Z = sm.add_constant(valid[['common_law', 'abs_lat']])
            fs = sm.OLS(valid['rule_of_law'], Z).fit(cov_type='HC1')
            fs_f = fs.tvalues['common_law']**2

            # Reduced form
            rf = sm.OLS(valid[outcome], Z).fit(cov_type='HC1')
            rf_beta = rf.params['common_law']
            rf_t = rf.tvalues['common_law']

            # AR test
            R = np.zeros((1, len(rf.params)))
            R[0, list(rf.params.index).index('common_law')] = 1.0
            wald = rf.wald_test(R, use_f=True)
            ar_p = float(np.asarray(wald.pvalue).flat[0])

            # 2SLS
            x_hat = fs.fittedvalues
            X_2s = pd.DataFrame({'const': 1.0, 'rule_of_law': x_hat}, index=valid.index)
            X_2s['abs_lat'] = valid['abs_lat'].values
            m_2s = sm.OLS(valid[outcome].values, X_2s).fit()
            # Correct SEs
            X_orig = pd.DataFrame({'const': 1.0, 'rule_of_law': valid['rule_of_law'].values},
                                   index=valid.index)
            X_orig['abs_lat'] = valid['abs_lat'].values
            resid = valid[outcome].values - X_2s.values @ m_2s.params.values
            bread = np.linalg.inv(X_2s.values.T @ X_2s.values)
            meat = X_orig.values.T @ np.diag(resid**2 * n / (n - 3)) @ X_orig.values
            V = bread @ meat @ bread
            se_2sls = np.sqrt(V[1, 1])
            beta_2sls = m_2s.params['rule_of_law']
            t_2sls = beta_2sls / se_2sls

            pr(f"    {out_label}: 1st F={fs_f:.1f}  RF β={rf_beta:+.4f} t={rf_t:+.2f}{sig(rf_t)}  "
               f"AR p={ar_p:.4f}  2SLS β={beta_2sls:+.4f} t={t_2sls:+.2f}{sig(t_2sls)}")
            iv_results.append({
                'weights': label, 'outcome': out_label,
                'fs_f': fs_f, 'rf_beta': rf_beta, 'rf_t': rf_t, 'ar_p': ar_p,
                'beta_2sls': beta_2sls, 't_2sls': t_2sls, 'n': n,
            })

    return pd.DataFrame(hr_results), pd.DataFrame(iv_results)


if __name__ == '__main__':
    t0 = time()

    panel_nr = build_no_resid_zscores()

    # Quick check: correlation with SAR rate
    v2 = pd.read_parquet(ROOT / 'dfi_v2_eez_month.parquet')
    eez_lk = pd.read_parquet(ROOT / 'eezs' / 'cell_eez_lookup.parquet',
                              columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    v2 = v2.merge(eez_lk[['eez_id', 'iso_sov']], on='eez_id', how='left')

    # Country-level comparison
    panel_nr_c = panel_nr.merge(eez_lk[['eez_id', 'iso_sov']], on='eez_id', how='left')
    panel_nr_c['dfi_nr'] = reweight(panel_nr_c, 0.5, 0.3, 0.2)
    c_nr = panel_nr_c.groupby('iso_sov')['dfi_nr'].mean().reset_index().rename(
        columns={'iso_sov': 'iso3', 'dfi_nr': 'dfi_nr_mean'})
    c_v2 = v2.groupby('iso_sov')['sar_rate_mean'].mean().reset_index().rename(
        columns={'iso_sov': 'iso3'})
    cc = c_nr.merge(c_v2, on='iso3')
    rho = stats.spearmanr(cc['dfi_nr_mean'], cc['sar_rate_mean'])[0]
    pr(f"\nSpearman(country DFI_no_resid, country SAR rate): rho={rho:.3f}")

    hr_df, iv_df = run_enforcement_sweep(panel_nr)

    # ── SUMMARY ──
    pr("\n" + "="*70)
    pr("SUMMARY: NON-RESIDUALIZED DFI — ENFORCEMENT")
    pr("="*70)

    pr("\n  HORSE RACE (DFI_nr ~ CoC + log_enf + geo, OECD):")
    pr(f"  {'Weights':<12} {'CoC β':>10} {'CoC t':>8} {'Spend β':>10} {'Spend t':>8} {'N':>6} {'R²':>6}")
    pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*6} {'-'*6}")
    for wt in [s[0] for s in SCHEMES]:
        coc = hr_df[(hr_df['weights']==wt) & (hr_df['spec']=='Horse race') &
                     (hr_df['variable']=='control_of_corruption')]
        enf = hr_df[(hr_df['weights']==wt) & (hr_df['spec']=='Horse race') &
                     (hr_df['variable']=='log_enforcement')]
        if len(coc) and len(enf):
            pr(f"  {wt:<12} {coc['beta'].values[0]:>+10.4f} {coc['t'].values[0]:>+7.2f}{sig(coc['t'].values[0]):<1} "
               f"{enf['beta'].values[0]:>+10.4f} {enf['t'].values[0]:>+7.2f}{sig(enf['t'].values[0]):<1} "
               f"{coc['n'].values[0]:>6} {coc['r2'].values[0]:>6.3f}")

    pr("\n  LEGAL ORIGIN IV (rank DFI_nr):")
    pr(f"  {'Weights':<12} {'1st F':>8} {'RF β':>10} {'RF t':>8} {'AR p':>8} {'2SLS β':>10} {'2SLS t':>8} {'N':>6}")
    pr(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*6}")
    for wt in [s[0] for s in SCHEMES]:
        row = iv_df[(iv_df['weights']==wt) & (iv_df['outcome']=='rank(DFI)')]
        if len(row):
            r = row.iloc[0]
            pr(f"  {wt:<12} {r['fs_f']:>8.1f} {r['rf_beta']:>+10.4f} {r['rf_t']:>+7.2f}{sig(r['rf_t']):<1} "
               f"{r['ar_p']:>8.4f} {r['beta_2sls']:>+10.4f} {r['t_2sls']:>+7.2f}{sig(r['t_2sls']):<1} "
               f"{r['n']:>6}")

    pr(f"\n  LEGAL ORIGIN IV (raw DFI_nr):")
    pr(f"  {'Weights':<12} {'RF β':>10} {'RF t':>8} {'AR p':>8} {'2SLS β':>10} {'2SLS t':>8}")
    pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*8} {'-'*10} {'-'*8}")
    for wt in [s[0] for s in SCHEMES]:
        row = iv_df[(iv_df['weights']==wt) & (iv_df['outcome']=='raw DFI')]
        if len(row):
            r = row.iloc[0]
            pr(f"  {wt:<12} {r['rf_beta']:>+10.4f} {r['rf_t']:>+7.2f}{sig(r['rf_t']):<1} "
               f"{r['ar_p']:>8.4f} {r['beta_2sls']:>+10.4f} {r['t_2sls']:>+7.2f}{sig(r['t_2sls']):<1}")

    # Save
    out_dir = ROOT / 'analysis' / 'output'
    out_dir.mkdir(exist_ok=True)
    hr_df.to_parquet(out_dir / 'weight_sweep_hr_no_resid.parquet', index=False)
    iv_df.to_parquet(out_dir / 'weight_sweep_iv_no_resid.parquet', index=False)
    pr(f"\nSaved to {out_dir}")
    pr(f"Total time: {time()-t0:.0f}s")
