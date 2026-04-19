#!/usr/bin/env python3
"""
Weight sensitivity sweep — Enforcement Section 6 (spending vs institutions + IV).

For each DFI weight scheme (SAR/VIIRS/S2):
  1. Recompute DFI from per-sensor z-score means
  2. Aggregate to country-level cross-section
  3. Run spending vs institutions horse race (OECD sample)
  4. Run legal origin IV (full sample)

Key insight: DFI is z-scored GLOBALLY (not per-EEZ), so cross-country
variation IS preserved — DFI is valid as a cross-section outcome.
"""
import numpy as np
import pandas as pd
import os, sys
from time import time
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import statsmodels.api as sm
except ImportError:
    print("statsmodels required"); sys.exit(1)

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

SCHEMES = [
    ('50/30/20', 0.5, 0.3, 0.2),
    ('60/20/20', 0.6, 0.2, 0.2),
    ('70/15/15', 0.7, 0.15, 0.15),
    ('80/10/10', 0.8, 0.1, 0.1),
]

# Legal origin classification (from enforcement_iv_final.py)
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
    **{k: "german_civil" for k in [
        "DEU","AUT","CHE","JPN","KOR","TWN",
    ]},
    **{k: "scandinavian" for k in [
        "NOR","SWE","FIN","DNK","ISL",
    ]},
    **{k: "socialist" for k in [
        "CHN","RUS","UKR","BLR","EST","LTU","LVA","SVN","HRV","SRB","MNE",
        "ALB","MKD","BIH","BGR","ROU","MDA","GEO","ARM","AZE","KAZ","UZB",
        "TKM","TJK","KGZ","MNG","PRK","CUB","LAO","KHM","MMR",
    ]},
}

GEO_COLS = ["log_eez_cells", "abs_lat", "dist_china"]


def reweight_dfi(v2, w_sar, w_viirs, w_s2):
    """Recompute DFI from per-sensor z-score means."""
    z_sar = v2['z_sar_mean'].values.astype(float)
    z_viirs = v2['z_viirs_mean'].values.astype(float)
    z_s2 = v2['z_s2_mean'].values.astype(float)
    ws = np.where(np.isfinite(z_sar), w_sar, 0.0)
    wv = np.where(np.isfinite(z_viirs), w_viirs, 0.0)
    w2 = np.where(np.isfinite(z_s2), w_s2, 0.0)
    wt = ws + wv + w2
    return np.where(
        wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
        np.nan
    )


def build_base_data():
    """Load all data sources once. Return dict of DataFrames."""
    pr("Loading data...")

    # V2 EEZ-month panel
    v2 = pd.read_parquet(ROOT / 'dfi_v2_eez_month.parquet')

    # EEZ metadata (iso_sov mapping)
    eez_meta = (pd.read_parquet(ROOT / 'eezs' / 'cell_eez_lookup.parquet',
                                columns=['eez_id', 'iso_sov', 'cell_ll_lat', 'cell_ll_lon'])
                .drop_duplicates('eez_id'))
    v2 = v2.merge(eez_meta[['eez_id', 'iso_sov']], on='eez_id', how='left')

    # Geography (country-level)
    geo = eez_meta.groupby('iso_sov').agg(
        n_cells=('cell_ll_lat', 'count'),
        centroid_lat=('cell_ll_lat', 'mean'),
        centroid_lon=('cell_ll_lon', 'mean'),
    ).reset_index().rename(columns={'iso_sov': 'iso3'})
    geo['log_eez_cells'] = np.log(geo['n_cells'])
    geo['abs_lat'] = np.abs(geo['centroid_lat'])
    geo['dist_china'] = np.sqrt(
        (geo['centroid_lat'] - 29.9)**2 + (geo['centroid_lon'] - 122.1)**2)

    # WB Governance
    wb = pd.read_parquet(ROOT / 'enforcement' / 'wb_governance.parquet')
    wb_avg = wb.groupby('iso3')[['rule_of_law', 'control_of_corruption',
                                   'regulatory_quality', 'govt_effectiveness']].mean().reset_index()

    # OECD spending
    oecd_panel = None
    oecd_path = ROOT / 'enforcement' / 'oecd_analysis_panel.parquet'
    if oecd_path.exists():
        oecd_panel = pd.read_parquet(oecd_path)
        pr(f"  OECD panel: {len(oecd_panel)} countries")
    else:
        # Build from FSE
        fse_path = ROOT / 'enforcement' / 'oecd_fse.parquet'
        if fse_path.exists():
            fse = pd.read_parquet(fse_path)
            enf = fse[fse['variable_id'] == 'GSMNG_ENF'][['country', 'year', 'value']]
            enf = enf.sort_values('year').groupby('country').last().reset_index()
            enf.rename(columns={'country': 'iso3', 'value': 'enforcement'}, inplace=True)
            enf.loc[enf['enforcement'] > 5e9, 'enforcement'] = np.nan
            enf['log_enforcement'] = np.log(enf['enforcement'].clip(lower=1))
            pr(f"  OECD FSE: {len(enf)} countries with enforcement data")

    # Legal origin
    legal = pd.DataFrame({
        'iso3': list(LEGAL_ORIGIN.keys()),
        'legal_origin': list(LEGAL_ORIGIN.values()),
    })
    legal['common_law'] = (legal['legal_origin'] == 'common_law').astype(float)

    pr(f"  V2 panel: {v2.shape}, {v2['eez_id'].nunique()} EEZs")
    pr(f"  Governance: {len(wb_avg)} countries")
    pr(f"  Legal origin: {len(legal)} countries ({legal['common_law'].sum():.0f} common law)")

    return {
        'v2': v2, 'geo': geo, 'wb': wb_avg,
        'oecd_panel': oecd_panel, 'legal': legal,
    }


def aggregate_dfi_to_country(v2, w_sar, w_viirs, w_s2):
    """Reweight DFI and aggregate to country cross-section."""
    v2c = v2.copy()
    v2c['dfi_sweep'] = reweight_dfi(v2c, w_sar, w_viirs, w_s2)

    country = v2c.groupby('iso_sov').agg(
        dfi_mean=('dfi_sweep', 'mean'),
        n_eez_months=('dfi_sweep', 'count'),
        n_eezs=('eez_id', 'nunique'),
    ).reset_index().rename(columns={'iso_sov': 'iso3'})

    # Also compute rank (for IV)
    country['rank_dfi'] = country['dfi_mean'].rank(pct=True)

    return country


def run_horse_race(df, label):
    """
    Run spending vs institutions horse race.
    3 specs: (1) CoC only, (2) Spending only, (3) Horse race.
    """
    results = []

    specs = [
        ('CoC only', ['control_of_corruption']),
        ('Spend only', ['log_enforcement']),
        ('Horse race', ['control_of_corruption', 'log_enforcement']),
    ]

    for spec_name, x_cols in specs:
        all_x = x_cols + GEO_COLS
        valid = df[['dfi_mean'] + all_x].dropna()
        if len(valid) < 8:
            pr(f"    {spec_name}: too few obs ({len(valid)})")
            continue

        X = sm.add_constant(valid[all_x])
        model = sm.OLS(valid['dfi_mean'], X).fit(cov_type='HC1')

        for var in x_cols:
            results.append({
                'weights': label, 'spec': spec_name, 'variable': var,
                'beta': model.params[var], 'se': model.bse[var],
                't': model.tvalues[var], 'p': model.pvalues[var],
                'n': int(model.nobs), 'r2': model.rsquared,
            })

    return results


def run_iv(df, label, outcome='rank_dfi'):
    """
    Run legal origin IV: common law → rule of law → dark fishing (DFI).
    Reports: first stage F, reduced form, AR test, 2SLS.
    """
    instruments = ['common_law']
    endog = 'rule_of_law'
    controls = ['abs_lat']

    all_vars = [outcome, endog] + instruments + controls
    valid = df[all_vars].dropna()
    n = len(valid)
    if n < 20:
        pr(f"    IV: too few obs ({n})")
        return []

    results = []

    # First stage: common_law → rule_of_law
    Z = sm.add_constant(valid[instruments + controls])
    fs = sm.OLS(valid[endog], Z).fit(cov_type='HC1')
    fs_beta = fs.params['common_law']
    fs_t = fs.tvalues['common_law']
    fs_f = fs_t**2  # just-identified partial F = t²
    pr(f"    First stage: β={fs_beta:+.3f} t={fs_t:+.2f} F={fs_f:.1f}")
    results.append({
        'weights': label, 'test': 'first_stage',
        'beta': fs_beta, 't': fs_t, 'f': fs_f, 'p': fs.pvalues['common_law'],
        'n': n,
    })

    # Reduced form: common_law → DFI
    X_rf = sm.add_constant(valid[instruments + controls])
    rf = sm.OLS(valid[outcome], X_rf).fit(cov_type='HC1')
    rf_beta = rf.params['common_law']
    rf_t = rf.tvalues['common_law']
    pr(f"    Reduced form: β={rf_beta:+.4f} t={rf_t:+.2f}{sig(rf_t)}")
    results.append({
        'weights': label, 'test': 'reduced_form',
        'beta': rf_beta, 't': rf_t, 'f': rf_t**2,
        'p': rf.pvalues['common_law'], 'n': n,
    })

    # Anderson-Rubin test at β₀=0
    y_tilde = valid[outcome].values
    X_ar = sm.add_constant(valid[instruments + controls])
    ar_model = sm.OLS(y_tilde, X_ar).fit(cov_type='HC1')
    ar_idx = list(ar_model.params.index).index('common_law')
    R = np.zeros((1, len(ar_model.params)))
    R[0, ar_idx] = 1.0
    wald = ar_model.wald_test(R, use_f=True)
    ar_f = float(np.asarray(wald.fvalue).flat[0])
    ar_p = float(np.asarray(wald.pvalue).flat[0])
    pr(f"    AR test (β₀=0): F={ar_f:.2f} p={ar_p:.4f}{sig(1/ar_p) if ar_p < 0.05 else ''}")
    results.append({
        'weights': label, 'test': 'anderson_rubin',
        'beta': 0.0, 't': np.sqrt(ar_f), 'f': ar_f, 'p': ar_p, 'n': n,
    })

    # 2SLS point estimate
    x_hat = fs.fittedvalues
    X_2s = pd.DataFrame({'const': 1.0, endog: x_hat}, index=valid.index)
    for c in controls:
        X_2s[c] = valid[c].values
    m_2s = sm.OLS(valid[outcome].values, X_2s).fit()

    # Correct SEs
    X_orig = pd.DataFrame({'const': 1.0, endog: valid[endog].values}, index=valid.index)
    for c in controls:
        X_orig[c] = valid[c].values
    resid = valid[outcome].values - X_2s.values @ m_2s.params.values
    X_o = X_orig.values
    k = X_o.shape[1]
    bread = np.linalg.inv(X_2s.values.T @ X_2s.values)
    meat = X_o.T @ np.diag(resid**2 * n / (n - k)) @ X_o
    V_hc1 = bread @ meat @ bread
    se_hc1 = np.sqrt(np.diag(V_hc1))
    endog_idx = list(m_2s.params.index).index(endog)
    beta_2sls = m_2s.params[endog]
    se_2sls = se_hc1[endog_idx]
    t_2sls = beta_2sls / se_2sls
    pr(f"    2SLS: β={beta_2sls:+.4f} SE={se_2sls:.4f} t={t_2sls:+.2f}{sig(t_2sls)}")
    results.append({
        'weights': label, 'test': '2sls',
        'beta': beta_2sls, 't': t_2sls, 'f': t_2sls**2,
        'p': 2 * (1 - stats.t.cdf(abs(t_2sls), n - k)), 'n': n,
    })

    return results


def main():
    t0 = time()
    data = build_base_data()

    horse_results = []
    iv_results = []

    for label, w_sar, w_viirs, w_s2 in SCHEMES:
        pr(f"\n{'='*60}")
        pr(f"WEIGHTS: {label}")
        pr(f"{'='*60}")

        # Aggregate DFI to country
        country_dfi = aggregate_dfi_to_country(data['v2'], w_sar, w_viirs, w_s2)
        pr(f"  Country DFI: {len(country_dfi)} countries, "
           f"mean={country_dfi['dfi_mean'].mean():.4f}")

        # Merge with governance + geography + legal origin
        df = country_dfi.merge(data['wb'], on='iso3', how='left')
        df = df.merge(data['geo'][['iso3'] + GEO_COLS], on='iso3', how='left')
        df = df.merge(data['legal'][['iso3', 'common_law']], on='iso3', how='left')

        # --- HORSE RACE (needs OECD spending) ---
        pr("\n  --- Spending vs Institutions Horse Race ---")
        if data['oecd_panel'] is not None:
            # Use pre-built OECD panel, replace DFI
            oecd = data['oecd_panel'].copy()
            # Replace DFI with reweighted version
            oecd_dfi = country_dfi[['iso3', 'dfi_mean']].rename(
                columns={'dfi_mean': 'dfi_sweep'})
            oecd = oecd.merge(oecd_dfi, on='iso3', how='left')
            oecd['dfi_mean'] = oecd['dfi_sweep'].fillna(oecd.get('dfi_mean', np.nan))

            # Ensure log_enforcement exists
            if 'log_enforcement' not in oecd.columns and 'enforcement' in oecd.columns:
                oecd['log_enforcement'] = np.log(oecd['enforcement'].clip(lower=1))

            # Ensure geo cols exist
            for gc in GEO_COLS:
                if gc not in oecd.columns:
                    geo_match = data['geo'].set_index('iso3')[gc]
                    oecd[gc] = oecd['iso3'].map(geo_match)

            # Ensure governance
            if 'control_of_corruption' not in oecd.columns:
                wb_match = data['wb'].set_index('iso3')['control_of_corruption']
                oecd['control_of_corruption'] = oecd['iso3'].map(wb_match)

            hr = run_horse_race(oecd, label)
            horse_results.extend(hr)
        else:
            pr("    No OECD panel available")

        # --- LEGAL ORIGIN IV ---
        pr("\n  --- Legal Origin IV ---")
        iv = run_iv(df, label, outcome='rank_dfi')
        iv_results.extend(iv)

        # Also run with raw DFI (not rank)
        pr("  --- Legal Origin IV (raw DFI) ---")
        iv_raw = run_iv(df, label + ' (raw)', outcome='dfi_mean')
        iv_results.extend(iv_raw)

    # ── SUMMARY TABLES ──
    pr("\n" + "="*70)
    pr("SUMMARY: SPENDING VS INSTITUTIONS HORSE RACE (OECD)")
    pr("="*70)

    if horse_results:
        hr_df = pd.DataFrame(horse_results)
        # Show horse race spec across weight schemes
        pr(f"\n  Horse race spec: DFI ~ CoC + log_enf + geo")
        pr(f"  {'Weights':<12} {'CoC β':>10} {'CoC t':>8} {'Spend β':>10} {'Spend t':>8} {'N':>6} {'R²':>6}")
        pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*6} {'-'*6}")
        for wt in [s[0] for s in SCHEMES]:
            hr_sub = hr_df[(hr_df['weights'] == wt) & (hr_df['spec'] == 'Horse race')]
            coc = hr_sub[hr_sub['variable'] == 'control_of_corruption']
            enf = hr_sub[hr_sub['variable'] == 'log_enforcement']
            if len(coc) and len(enf):
                pr(f"  {wt:<12} {coc['beta'].values[0]:>+10.4f} {coc['t'].values[0]:>+7.2f}{sig(coc['t'].values[0]):<1} "
                   f"{enf['beta'].values[0]:>+10.4f} {enf['t'].values[0]:>+7.2f}{sig(enf['t'].values[0]):<1} "
                   f"{coc['n'].values[0]:>6} {coc['r2'].values[0]:>6.3f}")

        # Show CoC-only and Spend-only for comparison
        pr(f"\n  CoC only:")
        pr(f"  {'Weights':<12} {'CoC β':>10} {'CoC t':>8} {'N':>6}")
        pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*6}")
        for wt in [s[0] for s in SCHEMES]:
            sub = hr_df[(hr_df['weights'] == wt) & (hr_df['spec'] == 'CoC only')]
            if len(sub):
                r = sub.iloc[0]
                pr(f"  {wt:<12} {r['beta']:>+10.4f} {r['t']:>+7.2f}{sig(r['t']):<1} {r['n']:>6}")

        pr(f"\n  Spend only:")
        pr(f"  {'Weights':<12} {'Spend β':>10} {'Spend t':>8} {'N':>6}")
        pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*6}")
        for wt in [s[0] for s in SCHEMES]:
            sub = hr_df[(hr_df['weights'] == wt) & (hr_df['spec'] == 'Spend only')]
            if len(sub):
                r = sub.iloc[0]
                pr(f"  {wt:<12} {r['beta']:>+10.4f} {r['t']:>+7.2f}{sig(r['t']):<1} {r['n']:>6}")

    pr("\n" + "="*70)
    pr("SUMMARY: LEGAL ORIGIN IV")
    pr("="*70)

    if iv_results:
        iv_df = pd.DataFrame(iv_results)

        # Rank DFI outcome
        pr(f"\n  Outcome: rank(DFI)")
        pr(f"  {'Weights':<12} {'1st F':>8} {'RF β':>10} {'RF t':>8} {'AR p':>8} {'2SLS β':>10} {'2SLS t':>8} {'N':>6}")
        pr(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*6}")
        for wt in [s[0] for s in SCHEMES]:
            fs = iv_df[(iv_df['weights'] == wt) & (iv_df['test'] == 'first_stage')]
            rf = iv_df[(iv_df['weights'] == wt) & (iv_df['test'] == 'reduced_form')]
            ar = iv_df[(iv_df['weights'] == wt) & (iv_df['test'] == 'anderson_rubin')]
            tsls = iv_df[(iv_df['weights'] == wt) & (iv_df['test'] == '2sls')]
            if len(fs) and len(rf) and len(ar) and len(tsls):
                pr(f"  {wt:<12} {fs['f'].values[0]:>8.1f} "
                   f"{rf['beta'].values[0]:>+10.4f} {rf['t'].values[0]:>+7.2f}{sig(rf['t'].values[0]):<1} "
                   f"{ar['p'].values[0]:>8.4f} "
                   f"{tsls['beta'].values[0]:>+10.4f} {tsls['t'].values[0]:>+7.2f}{sig(tsls['t'].values[0]):<1} "
                   f"{fs['n'].values[0]:>6}")

        # Raw DFI outcome
        pr(f"\n  Outcome: raw DFI mean")
        pr(f"  {'Weights':<12} {'RF β':>10} {'RF t':>8} {'AR p':>8} {'2SLS β':>10} {'2SLS t':>8}")
        pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*8} {'-'*10} {'-'*8}")
        for wt in [s[0] for s in SCHEMES]:
            wt_raw = wt + ' (raw)'
            rf = iv_df[(iv_df['weights'] == wt_raw) & (iv_df['test'] == 'reduced_form')]
            ar = iv_df[(iv_df['weights'] == wt_raw) & (iv_df['test'] == 'anderson_rubin')]
            tsls = iv_df[(iv_df['weights'] == wt_raw) & (iv_df['test'] == '2sls')]
            if len(rf) and len(ar) and len(tsls):
                pr(f"  {wt:<12} {rf['beta'].values[0]:>+10.4f} {rf['t'].values[0]:>+7.2f}{sig(rf['t'].values[0]):<1} "
                   f"{ar['p'].values[0]:>8.4f} "
                   f"{tsls['beta'].values[0]:>+10.4f} {tsls['t'].values[0]:>+7.2f}{sig(tsls['t'].values[0]):<1}")

    # Save
    out_dir = ROOT / 'analysis' / 'output'
    out_dir.mkdir(exist_ok=True)
    if horse_results:
        pd.DataFrame(horse_results).to_parquet(
            out_dir / 'weight_sweep_horse_race.parquet', index=False)
    if iv_results:
        pd.DataFrame(iv_results).to_parquet(
            out_dir / 'weight_sweep_iv.parquet', index=False)
    pr(f"\nSaved to {out_dir}")
    pr(f"Total time: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
