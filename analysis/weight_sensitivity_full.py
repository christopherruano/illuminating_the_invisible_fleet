#!/usr/bin/env python3
"""
DFI weight sensitivity: all headline results across 11 weight vectors.

For each weight vector:
  1. Recompute DFI v2 at cell level (only the combination step changes;
     per-sensor z-scores are identical across vectors)
  2. Aggregate to EEZ-month
  3. Run displacement (EEZ-level TWFE) and Tier 1 price channel

Output: analysis/output/weight_sensitivity_full.parquet
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from index_redux.v2_core import (
    compute_v2_for_month, NEEDED_COLS, SHORE_MAP,
    _residualize, _zscore,
)
import index_redux.v2_core as v2_mod

INDEX_DIR = ROOT / "cell_indices_month"
OUTPUT_PATH = ROOT / "analysis" / "output" / "weight_sensitivity_full.parquet"

WEIGHT_VECTORS = [
    ("Baseline (0.50, 0.30, 0.20)", 0.50, 0.30, 0.20),
    ("Uniform (0.33, 0.33, 0.33)",  1/3,  1/3,  1/3),
    ("SAR-heavy (0.60, 0.20, 0.20)", 0.60, 0.20, 0.20),
    ("VIIRS-heavy (0.20, 0.60, 0.20)", 0.20, 0.60, 0.20),
    ("S2-heavy (0.20, 0.20, 0.60)", 0.20, 0.20, 0.60),
    ("Inverse (0.20, 0.30, 0.50)", 0.20, 0.30, 0.50),
    ("SAR + VIIRS (0.50, 0.50, 0)", 0.50, 0.50, 0.00),
    ("SAR + S2 (0.50, 0, 0.50)",   0.50, 0.00, 0.50),
    ("SAR only (1, 0, 0)",         1.00, 0.00, 0.00),
    ("VIIRS only (0, 1, 0)",       0.00, 1.00, 0.00),
    ("S2 only (0, 0, 1)",          0.00, 0.00, 1.00),
]

# Cache per-sensor z-scores (expensive) — only compute once
# then recombine with different weights (cheap)
READ_COLS = [
    'i_lat', 'i_lon', 'year', 'month', 'eez_id',
    'n_detect_sum', 'cvg_sum',
    'n_detect_dark_fishing', 'n_scenes',
    's2_detect_dark_vessel', 's2_effective_cov',
    'sd_commercial', 'sd_nonfishing',
    'shore_band', 'dfi_combined',
]


def compute_sensor_zscores(df):
    """Compute per-sensor residualized z-scores (weight-independent)."""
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

    sar_rate = np.full(n, np.nan)
    viirs_rate = np.full(n, np.nan)
    s2_rate = np.full(n, np.nan)

    if has_sar.any():
        sar_rate[has_sar] = (ndf[has_sar] + 1) / (ns[has_sar] + 1)
    if has_viirs.any():
        viirs_rate[has_viirs] = (nds[has_viirs] + 1) / (cv[has_viirs] + 1)
    if has_s2.any():
        s2_rate[has_s2] = (s2d[has_s2] + 1) / (s2c[has_s2] + 1)

    log_sar = np.where(has_sar, np.log(sar_rate), np.nan)
    log_viirs = np.where(has_viirs, np.log(viirs_rate), np.nan)
    log_s2 = np.where(has_s2, np.log(s2_rate), np.nan)

    sd_c = df['sd_commercial'].values.astype(float)
    sd_n = df['sd_nonfishing'].values.astype(float)
    sc = df['shore_band'].map(SHORE_MAP).fillna(0).values.astype(np.int8)

    z_sar = _zscore(_residualize(log_sar, sd_c, sd_n, sc))
    z_viirs = _zscore(_residualize(log_viirs, sd_c, sd_n, sc))
    z_s2 = _zscore(_residualize(log_s2, sd_c, sd_n, sc))

    # Raw SAR rate for displacement surge threshold
    sar_raw = np.full(n, np.nan)
    if has_sar.any():
        sar_raw[has_sar] = ndf[has_sar] / ns[has_sar]

    return z_sar, z_viirs, z_s2, sar_raw


def combine_with_weights(z_sar, z_viirs, z_s2, w_sar, w_viirs, w_s2):
    """Combine per-sensor z-scores with given weights."""
    ws = np.where(np.isfinite(z_sar), w_sar, 0.0)
    wv = np.where(np.isfinite(z_viirs), w_viirs, 0.0)
    w2 = np.where(np.isfinite(z_s2), w_s2, 0.0)
    wt = ws + wv + w2
    return np.where(
        wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
        np.nan
    )


def build_all_panels():
    """
    Compute sensor z-scores once, then build EEZ-month panels
    for all weight vectors simultaneously.
    """
    files = sorted(INDEX_DIR.glob("cell_indices_*.parquet"))
    print(f"Processing {len(files)} months...")

    # Accumulators: weight_idx -> list of monthly EEZ aggregates
    accum = {i: [] for i in range(len(WEIGHT_VECTORS))}

    for fi, fpath in enumerate(files):
        df = pd.read_parquet(fpath, columns=READ_COLS)
        df = df[df['eez_id'].notna()].copy()
        if len(df) == 0:
            continue

        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])

        # Compute z-scores once
        z_sar, z_viirs, z_s2, sar_raw = compute_sensor_zscores(df)
        eez_ids = df['eez_id'].values

        # For each weight vector, combine and aggregate
        for wi, (label, w_s, w_v, w_2) in enumerate(WEIGHT_VECTORS):
            dfi = combine_with_weights(z_sar, z_viirs, z_s2, w_s, w_v, w_2)

            tmp = pd.DataFrame({
                'eez_id': eez_ids,
                'v2': dfi,
                'sr': sar_raw,
            })
            agg = tmp.groupby('eez_id').agg(
                dfi_v2_mean=('v2', 'mean'),
                sar_rate_mean=('sr', 'mean'),
                n_cells=('v2', 'size'),
            ).reset_index()
            agg['year'] = year
            agg['month'] = month
            agg['yyyymm'] = year * 100 + month
            accum[wi].append(agg)

        if (fi + 1) % 20 == 0:
            print(f"  {fi+1}/{len(files)} months")

    panels = {}
    for wi in range(len(WEIGHT_VECTORS)):
        panels[wi] = pd.concat(accum[wi], ignore_index=True)

    return panels


# ---------------------------------------------------------------------------
# Regressions (same as sar_fishing_score_robustness.py)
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


def run_displacement(panel):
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
    p50 = mg['sar_rate_mean'].quantile(0.5)
    mg['surge_lag2'] = (mg['sar_rate_lag2'] > p50).astype(float)
    mg['dlog_ais'] = mg.groupby('eez_id')['log_ais'].diff()
    mg = mg.dropna(subset=['dlog_ais', 'surge_lag2']).copy()

    y = mg['dlog_ais'].values.copy()
    x = mg['surge_lag2'].values.copy()
    eez = mg['eez_id'].values
    ym = mg['yyyymm'].values
    demean_twfe([y, x], eez, ym)
    return ols_cluster(y, x.reshape(-1, 1), eez)


def run_price_channel(panel):
    sau_path = ROOT / 'prices' / 'sau_dfi_species_panel.parquet'
    if not sau_path.exists():
        return None

    v2_ann = panel[panel['year'].isin([2017, 2018, 2019])].copy()
    annual = v2_ann.groupby(['eez_id', 'year']).agg(
        dark_measure=('dfi_v2_mean', 'mean'),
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
        dwf = df['is_iuu_target'].astype(float).values.copy()
        dark = df['dark_measure'].values.astype(float).copy()
        y = df[out_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction = dwf * dark
        demean_twfe([y, dwf, dark, interaction], eez, yr)
        X = np.column_stack([dwf, dark, interaction])
        r = ols_cluster(y, X, eez)
        if r:
            results[out_label] = {'beta3': r['beta'][2], 'se3': r['se'][2], 't3': r['t'][2]}
    return results


def sig(t):
    at = abs(t)
    if at >= 3.291: return "***"
    if at >= 2.576: return "**"
    if at >= 1.960: return "*"
    return ""


if __name__ == '__main__':
    t0 = time.time()

    panels = build_all_panels()

    rows = []
    for wi, (label, w_s, w_v, w_2) in enumerate(WEIGHT_VECTORS):
        print(f"\n{'='*60}")
        print(f"{label}")
        print(f"{'='*60}")

        panel = panels[wi]

        disp = run_displacement(panel)
        pc = run_price_channel(panel)

        row = {
            'label': label,
            'w_sar': w_s, 'w_viirs': w_v, 'w_s2': w_2,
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
    print(f"\n{'='*100}")
    print("WEIGHT SENSITIVITY — ALL HEADLINE RESULTS")
    print(f"{'='*100}")
    print(f"{'Weights':<35} {'Displ β':>12} {'Catch β₃':>12} {'Price β₃':>12} {'Rev β₃':>12}")
    print("-" * 100)
    for _, r in results_df.iterrows():
        d = f"{r['disp_beta']:+.4f}({r['disp_t']:+.1f}){sig(r['disp_t'])}" if pd.notna(r.get('disp_beta')) else "---"
        c = f"{r['catch_beta3']:+.3f}({r['catch_t3']:+.1f}){sig(r['catch_t3'])}" if pd.notna(r.get('catch_beta3')) else "---"
        p = f"{r['price_beta3']:+.3f}({r['price_t3']:+.1f}){sig(r['price_t3'])}" if pd.notna(r.get('price_beta3')) else "---"
        rv = f"{r['revenue_beta3']:+.3f}({r['revenue_t3']:+.1f}){sig(r['revenue_t3'])}" if pd.notna(r.get('revenue_beta3')) else "---"
        print(f"{r['label']:<35} {d:>12} {c:>12} {p:>12} {rv:>12}")

    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"Total time: {time.time() - t0:.0f}s")
