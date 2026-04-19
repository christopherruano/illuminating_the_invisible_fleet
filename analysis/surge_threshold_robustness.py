#!/usr/bin/env python3
"""
Surge percentile threshold robustness: all headline results.

For each percentile (P50 through P90):
  - Displacement: ΔAIS ~ surge_lag2 (TWFE, EEZ-month)
  - Price channel: log(Y) ~ DWF × I(Dark > percentile) (Tier 1 DD)

The surge threshold affects both:
  - Displacement: what counts as a "surge" in dark fishing
  - Price channel: binary treatment intensity (dose-response)

Output: analysis/output/surge_threshold_robustness.parquet
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Regression helpers
# ---------------------------------------------------------------------------

def demean_twfe(arrs, eez_ids, ym_ids):
    eez_ids = eez_ids.astype(np.int64)
    ym_ids = ym_ids.astype(np.int64)
    for _ in range(10):
        for eid in np.unique(eez_ids):
            m = eez_ids == eid
            for a in arrs:
                a[m] -= a[m].mean()
        for ym in np.unique(ym_ids):
            m = ym_ids == ym
            for a in arrs:
                a[m] -= a[m].mean()


def ols_cluster(y, X, clusters):
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    XtXinv = np.linalg.inv(X.T @ X)
    meat = np.zeros((k, k))
    for cid in np.unique(clusters):
        m = clusters == cid
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    G = len(np.unique(clusters))
    scale = G / (G - 1) * n / (n - k)
    V = XtXinv @ meat @ XtXinv * scale
    se = np.sqrt(np.diag(V))
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n, 'G': G}


def sig(t):
    at = abs(t)
    if at >= 3.291: return "***"
    if at >= 2.576: return "**"
    if at >= 1.960: return "*"
    return ""


# ---------------------------------------------------------------------------
# Load EEZ-month panel (baseline DFI v2, already built)
# ---------------------------------------------------------------------------

def load_panel():
    """Load baseline DFI v2 EEZ-month panel."""
    path = ROOT / 'dfi_v2_eez_month.parquet'
    if not path.exists():
        # Try strong variant
        path = ROOT / 'dfi_v2_strong_eez_month.parquet'
    panel = pd.read_parquet(path)
    # Ensure column compat
    if 'dfi_v2_mean' not in panel.columns and 'dfi_v2_fixed_mean' in panel.columns:
        panel['dfi_v2_mean'] = panel['dfi_v2_fixed_mean']
    if 'sar_rate_mean' not in panel.columns and 'sar_rate_raw_mean' in panel.columns:
        panel['sar_rate_mean'] = panel['sar_rate_raw_mean']
    if 'yyyymm' not in panel.columns:
        panel['yyyymm'] = panel['year'].astype(int) * 100 + panel['month'].astype(int)
    return panel


# ---------------------------------------------------------------------------
# Displacement at different surge thresholds
# ---------------------------------------------------------------------------

def run_displacement(panel, pct):
    """Displacement: ΔAIS ~ surge_lag2 (surge = SAR rate > percentile)."""
    ais_path = ROOT / 'ais_eez_month.parquet'
    if not ais_path.exists():
        return None
    ais = pd.read_parquet(ais_path, columns=['eez_id', 'year', 'month', 'ais_fishing_hours'])
    ais = ais.rename(columns={'ais_fishing_hours': 'ais_hours'})
    ais['eez_id'] = ais['eez_id'].astype(float)
    ais['yyyymm'] = ais['year'].astype(int) * 100 + ais['month'].astype(int)

    mg = panel.merge(ais[['eez_id', 'yyyymm', 'ais_hours']], on=['eez_id', 'yyyymm'], how='inner')
    mg = mg.sort_values(['eez_id', 'yyyymm']).copy()
    mg['log_ais'] = np.log1p(mg['ais_hours'].clip(lower=0))
    mg['sar_rate_lag2'] = mg.groupby('eez_id')['sar_rate_mean'].shift(2)

    threshold = mg['sar_rate_mean'].quantile(pct / 100.0)
    mg['surge_lag2'] = (mg['sar_rate_lag2'] > threshold).astype(float)
    mg['dlog_ais'] = mg.groupby('eez_id')['log_ais'].diff()
    mg = mg.dropna(subset=['dlog_ais', 'surge_lag2']).copy()

    y = mg['dlog_ais'].values.copy()
    x = mg['surge_lag2'].values.copy()
    eez = mg['eez_id'].values
    ym = mg['yyyymm'].values
    demean_twfe([y, x], eez, ym)
    return ols_cluster(y, x.reshape(-1, 1), eez)


# ---------------------------------------------------------------------------
# Price channel dose-response at different thresholds
# ---------------------------------------------------------------------------

def run_price_channel(panel, pct):
    """DD with binary Dark = I(DFI > percentile), Tier 1."""
    sau_path = ROOT / 'prices' / 'sau_dfi_species_panel.parquet'
    if not sau_path.exists():
        return None

    dark_col = 'dfi_v2_mean'
    v2_ann = panel[panel['year'].isin([2017, 2018, 2019])].copy()
    annual = v2_ann.groupby(['eez_id', 'year']).agg(
        dark_measure=(dark_col, 'mean'),
        n_cells=('n_cells', 'mean'),
    ).reset_index()

    sau = pd.read_parquet(sau_path)
    mg = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                   how='left', suffixes=('', '_panel'))

    TIER1 = {
        'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA', 'DEU',
        'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD', 'POL', 'PRT',
        'ROU', 'SVK', 'SVN', 'ESP', 'SWE', 'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN',
        'KOR', 'AUS', 'NZL',
    }
    eez_lk = pd.read_parquet(ROOT / 'eezs' / 'cell_eez_lookup.parquet',
                              columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    mg = mg.merge(eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
                  left_on='MRGID', right_on='eez_lk', how='left')
    tier1 = mg[mg['iso3'].str[:3].isin(TIER1)].copy()

    results = {}
    for out_col, out_label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        df = tier1.dropna(subset=[out_col, 'dark_measure', 'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            continue

        # Binary dark treatment at percentile threshold
        threshold = np.nanpercentile(df['dark_measure'].values, pct)
        dark_binary = (df['dark_measure'] > threshold).astype(float).values.copy()

        dwf = df['is_iuu_target'].astype(float).values.copy()
        y = df[out_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction = dwf * dark_binary

        demean_twfe([y, dwf, dark_binary, interaction], eez, yr)

        X = np.column_stack([dwf, dark_binary, interaction])
        r = ols_cluster(y, X, eez)
        if r:
            results[out_label] = {'beta3': r['beta'][2], 'se3': r['se'][2], 't3': r['t'][2]}

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

OUTPUT_PATH = ROOT / "analysis" / "output" / "surge_threshold_robustness.parquet"
PERCENTILES = [50, 60, 70, 75, 80, 90]

if __name__ == '__main__':
    t0 = time.time()

    panel = load_panel()
    print(f"Panel: {len(panel):,} EEZ-months")

    rows = []
    for pct in PERCENTILES:
        print(f"\n{'='*60}")
        print(f"PERCENTILE: P{pct}")
        print(f"{'='*60}")

        disp = run_displacement(panel, pct)
        pc = run_price_channel(panel, pct)

        row = {
            'percentile': pct,
            'disp_beta': disp['beta'][0] if disp else np.nan,
            'disp_t': disp['t'][0] if disp else np.nan,
        }
        if pc:
            for outcome in ['Catch', 'Price', 'Revenue']:
                if outcome in pc:
                    row[f'{outcome.lower()}_beta3'] = pc[outcome]['beta3']
                    row[f'{outcome.lower()}_t3'] = pc[outcome]['t3']
        rows.append(row)

    results_df = pd.DataFrame(rows)
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    results_df.to_parquet(OUTPUT_PATH, index=False)

    # Print table
    print(f"\n{'='*90}")
    print("SURGE THRESHOLD ROBUSTNESS — ALL HEADLINE RESULTS")
    print(f"{'='*90}")
    print(f"{'Percentile':<12} {'Displ β (t)':>18} {'Catch β₃ (t)':>18} {'Price β₃ (t)':>18} {'Rev β₃ (t)':>18}")
    print("-" * 90)
    for _, r in results_df.iterrows():
        p = int(r['percentile'])
        d = f"{r['disp_beta']:+.4f} ({r['disp_t']:+.1f}){sig(r['disp_t'])}" if pd.notna(r.get('disp_beta')) else "---"
        c = f"{r['catch_beta3']:+.3f} ({r['catch_t3']:+.1f}){sig(r['catch_t3'])}" if pd.notna(r.get('catch_beta3')) else "---"
        p_str = f"{r['price_beta3']:+.3f} ({r['price_t3']:+.1f}){sig(r['price_t3'])}" if pd.notna(r.get('price_beta3')) else "---"
        rv = f"{r['revenue_beta3']:+.3f} ({r['revenue_t3']:+.1f}){sig(r['revenue_t3'])}" if pd.notna(r.get('revenue_beta3')) else "---"
        print(f"P{p:<11} {d:>18} {c:>18} {p_str:>18} {rv:>18}")

    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"Total time: {time.time() - t0:.0f}s")
