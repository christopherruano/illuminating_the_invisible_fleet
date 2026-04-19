#!/usr/bin/env python3
"""
Shore distance robustness: displacement + price channel at >=50km, >=100km, >=200km.

Single-pass through cell_indices_month. For each threshold:
  A. Displacement: EEZ-level, SAR rate > p50 binary (lag 1), EEZ+YM FE, cluster SE
  B. Price channel: z_SAR (z-scored on FULL global sample, then filtered by distance
     for aggregation) × Tier 1 DD, EEZ+year FE, cluster SE

The z_SAR is computed on the full unfiltered cell sample each month (preserving the
global normalization), then only cells beyond the distance threshold contribute to the
EEZ-month mean. This avoids re-normalization artifacts that arise when z-scoring
within a distance-restricted subsample.

Output: analysis/output/shore_distance_robustness.parquet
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

from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

INDEX_DIR = ROOT / "cell_indices_month"
OUTPUT_PATH = ROOT / "analysis" / "output" / "shore_distance_robustness.parquet"

DISTANCE_THRESHOLDS = [50, 100, 200]

READ_COLS = NEEDED_COLS + ['distance_to_shore_km']

def pr(*a, **kw):
    print(*a, **kw, flush=True)


# ---------------------------------------------------------------------------
# OLS helpers
# ---------------------------------------------------------------------------

def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE."""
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


def demean_twfe(arrs, eez_ids, ym_ids):
    """Iterative demeaning for EEZ + year(-month) FE."""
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


def sig(t):
    at = abs(t)
    if at >= 3.291: return "***"
    if at >= 2.576: return "**"
    if at >= 1.960: return "*"
    return ""


# ---------------------------------------------------------------------------
# 1. Build EEZ-month panels — single pass
# ---------------------------------------------------------------------------

def build_all_panels():
    """Stream cell_indices_month once.

    - Compute V2 z_sar on the FULL unfiltered sample (global normalization)
    - For each threshold, filter to cells beyond that distance THEN aggregate
    - Also compute raw SAR rate for displacement
    """
    files = sorted(INDEX_DIR.glob("cell_indices_*.parquet"))
    pr(f"Streaming {len(files)} months...")

    panels = {d: [] for d in DISTANCE_THRESHOLDS}
    t0 = time.time()

    for fi, fpath in enumerate(files):
        df = pd.read_parquet(fpath, columns=READ_COLS)
        df = df[df['eez_id'].notna()].copy()
        if len(df) == 0:
            continue

        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])
        yyyymm = year * 100 + month

        # Compute V2 on FULL sample (global z-scoring)
        v = compute_v2_for_month(df)
        df['z_sar'] = v['z_sar']

        # Raw SAR rate for displacement
        ns = df['n_scenes'].fillna(0).values
        ndf = df['n_detect_dark_fishing'].fillna(0).values
        has_sar = ns > 0
        df['sar_rate_raw'] = np.where(has_sar, ndf / np.maximum(ns, 1), np.nan)

        # Filter and aggregate per threshold
        for dist in DISTANCE_THRESHOLDS:
            sub = df[df['distance_to_shore_km'] >= dist]
            if len(sub) == 0:
                continue

            tmp = pd.DataFrame({
                'eez_id': sub['eez_id'].values,
                'z_sar': sub['z_sar'].values,
                'sar_rate': sub['sar_rate_raw'].values,
            })
            agg = tmp.groupby('eez_id').agg(
                z_sar_mean=('z_sar', 'mean'),
                sar_rate_mean=('sar_rate', 'mean'),
                n_cells=('z_sar', 'size'),
            ).reset_index()
            agg['year'] = year
            agg['month'] = month
            agg['yyyymm'] = yyyymm
            panels[dist].append(agg)

        if (fi + 1) % 20 == 0:
            pr(f"  {fi+1}/{len(files)} ({time.time()-t0:.0f}s)")

    result = {}
    for dist in DISTANCE_THRESHOLDS:
        result[dist] = pd.concat(panels[dist], ignore_index=True)
        pr(f"  >= {dist}km: {len(result[dist]):,} EEZ-months, "
           f"{result[dist]['eez_id'].nunique()} EEZs")
    return result


# ---------------------------------------------------------------------------
# 2. EEZ-level displacement (raw SAR rate)
# ---------------------------------------------------------------------------

def run_displacement(panel, lags=[1, 2, 3]):
    """EEZ-level: Δlog(AIS) ~ surge_lag{k}, EEZ+YM FE, cluster SE.
    Surge = SAR_rate > p50 (raw rate, not z-scored)."""
    ais_path = ROOT / 'ais_eez_month.parquet'
    if not ais_path.exists():
        return {}

    ais = pd.read_parquet(ais_path, columns=['eez_id', 'year', 'month', 'ais_fishing_hours'])
    ais = ais.rename(columns={'ais_fishing_hours': 'ais_hours'})
    ais['eez_id'] = ais['eez_id'].astype(float)
    ais['yyyymm'] = ais['year'].astype(int) * 100 + ais['month'].astype(int)

    mg = panel.merge(ais[['eez_id', 'yyyymm', 'ais_hours']], on=['eez_id', 'yyyymm'], how='inner')
    mg = mg.sort_values(['eez_id', 'yyyymm']).copy()
    mg['log_ais'] = np.log1p(mg['ais_hours'].clip(lower=0))
    mg['dlog_ais'] = mg.groupby('eez_id')['log_ais'].diff()

    p50 = mg['sar_rate_mean'].quantile(0.5)

    results = {}
    for lag in lags:
        mg[f'sar_lag{lag}'] = mg.groupby('eez_id')['sar_rate_mean'].shift(lag)
        mg[f'surge_lag{lag}'] = (mg[f'sar_lag{lag}'] > p50).astype(float)
        sub = mg.dropna(subset=['dlog_ais', f'surge_lag{lag}']).copy()
        if len(sub) < 50:
            continue

        y = sub['dlog_ais'].values.copy()
        x = sub[f'surge_lag{lag}'].values.copy()
        eez = sub['eez_id'].values
        ym = sub['yyyymm'].values

        demean_twfe([y, x], eez, ym)
        r = ols_cluster(y, x.reshape(-1, 1), eez)
        if r:
            results[lag] = {
                'beta': r['beta'][0], 'se': r['se'][0], 't': r['t'][0],
                'n': r['n'], 'G': r['G'],
            }
    return results


# ---------------------------------------------------------------------------
# 3. Price channel — z_SAR × Tier 1
# ---------------------------------------------------------------------------

TIER1 = {
    'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA', 'DEU',
    'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD', 'POL', 'PRT',
    'ROU', 'SVK', 'SVN', 'ESP', 'SWE', 'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN',
    'KOR', 'AUS', 'NZL',
}


def run_price_channel(panel, dark_col='z_sar_mean', min_cells=0):
    """DD: log(Y) = b1*DWF + b2*z_SAR + b3*(DWF*z_SAR) + EEZ_FE + Year_FE.
    Tier 1 countries only. Cluster SE at EEZ level.

    If min_cells > 0, restrict to EEZs with at least that many cells at this
    distance threshold (ensures reliable dark fishing measurement offshore).
    """
    sau_path = ROOT / 'prices' / 'sau_dfi_species_panel.parquet'
    if not sau_path.exists():
        return None

    v2_ann = panel[panel['year'].isin([2017, 2018, 2019])].copy()
    annual = v2_ann.groupby(['eez_id', 'year']).agg(
        dark_measure=(dark_col, 'mean'),
        n_cells_mean=('n_cells', 'mean'),
    ).reset_index()

    if min_cells > 0:
        good_eezs = set(annual[annual['n_cells_mean'] >= min_cells]['eez_id'].unique())
        annual = annual[annual['eez_id'].isin(good_eezs)].copy()

    sau = pd.read_parquet(sau_path)
    mg = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                   how='inner', suffixes=('', '_panel'))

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
            results[out_label] = {
                'beta3': r['beta'][2], 'se3': r['se'][2], 't3': r['t'][2],
                'n': r['n'], 'G': r['G'],
            }
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    t0 = time.time()

    all_panels = build_all_panels()

    rows = []
    for dist in DISTANCE_THRESHOLDS:
        pr(f"\n{'='*70}")
        pr(f"DISTANCE THRESHOLD: >= {dist} km from shore")
        pr(f"{'='*70}")

        panel = all_panels[dist]

        # --- Displacement (SAR rate) ---
        pr("  Displacement (SAR rate > p50, lags 1-3):")
        disp = run_displacement(panel)
        for lag in sorted(disp.keys()):
            d = disp[lag]
            pr(f"    Lag {lag}: β={d['beta']:+.6f}  t={d['t']:+.2f}{sig(d['t'])}  "
               f"n={d['n']:,}  G={d['G']}")

        # --- Price channel (z_SAR) ---
        pr("  Price channel (z_SAR, Tier 1):")
        pc = run_price_channel(panel, dark_col='z_sar_mean')
        if pc:
            for out in ['Catch', 'Price', 'Revenue']:
                if out in pc:
                    pr(f"    {out:<8} β₃={pc[out]['beta3']:+.4f}  "
                       f"t={pc[out]['t3']:+.2f}{sig(pc[out]['t3'])}  "
                       f"n={pc[out]['n']:,}  G={pc[out]['G']}")

        # --- 200km: also run with well-measured subsample ---
        pc_wm = None
        if dist == 200:
            pr("  Price channel (z_SAR, Tier 1, well-measured EEZs n>=2000):")
            pc_wm = run_price_channel(panel, dark_col='z_sar_mean', min_cells=2000)
            if pc_wm:
                for out in ['Catch', 'Price', 'Revenue']:
                    if out in pc_wm:
                        pr(f"    {out:<8} β₃={pc_wm[out]['beta3']:+.4f}  "
                           f"t={pc_wm[out]['t3']:+.2f}{sig(pc_wm[out]['t3'])}  "
                           f"n={pc_wm[out]['n']:,}  G={pc_wm[out]['G']}")

        # Collect results
        row = {
            'distance_km': dist,
            'n_eez_months': len(panel),
            'n_eezs': panel['eez_id'].nunique(),
        }
        for lag in [1, 2, 3]:
            dl = disp.get(lag, {})
            row[f'disp_lag{lag}_beta'] = dl.get('beta', np.nan)
            row[f'disp_lag{lag}_se'] = dl.get('se', np.nan)
            row[f'disp_lag{lag}_t'] = dl.get('t', np.nan)
            row[f'disp_lag{lag}_n'] = dl.get('n', np.nan)
            row[f'disp_lag{lag}_G'] = dl.get('G', np.nan)
        if pc:
            for outcome in ['Catch', 'Price', 'Revenue']:
                if outcome in pc:
                    row[f'{outcome.lower()}_beta3'] = pc[outcome]['beta3']
                    row[f'{outcome.lower()}_se3'] = pc[outcome]['se3']
                    row[f'{outcome.lower()}_t3'] = pc[outcome]['t3']
                    row[f'{outcome.lower()}_n'] = pc[outcome]['n']
                    row[f'{outcome.lower()}_G'] = pc[outcome]['G']
        if pc_wm:
            for outcome in ['Catch', 'Price', 'Revenue']:
                if outcome in pc_wm:
                    row[f'{outcome.lower()}_wm_beta3'] = pc_wm[outcome]['beta3']
                    row[f'{outcome.lower()}_wm_t3'] = pc_wm[outcome]['t3']
                    row[f'{outcome.lower()}_wm_G'] = pc_wm[outcome]['G']
        rows.append(row)

    results_df = pd.DataFrame(rows)
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    results_df.to_parquet(OUTPUT_PATH, index=False)

    # --- Summary tables ---
    pr(f"\n\n{'='*100}")
    pr("SHORE DISTANCE ROBUSTNESS")
    pr(f"{'='*100}")

    pr(f"\nA. DISPLACEMENT  (Δlog AIS ~ I(SAR_rate > p50)_lag, EEZ+YM FE, cluster SE)")
    pr(f"{'Threshold':<12} {'Lag 1 β':>10} {'t':>9}  {'Lag 2 β':>10} {'t':>9}  {'Lag 3 β':>10} {'t':>9}  {'n':>8} {'G':>5}")
    pr("-" * 90)
    for _, r in results_df.iterrows():
        d = int(r['distance_km'])
        parts = [f">={d}km      "]
        for lag in [1, 2, 3]:
            b = r.get(f'disp_lag{lag}_beta', np.nan)
            t = r.get(f'disp_lag{lag}_t', np.nan)
            if pd.notna(b):
                parts.append(f"{b:>+10.6f} {t:>+6.2f}{sig(t):<3}")
            else:
                parts.append(f"{'---':>10} {'---':>9}")
        n = r.get('disp_lag1_n', np.nan)
        g = r.get('disp_lag1_G', np.nan)
        parts.append(f"  {int(n):>7,}" if pd.notna(n) else "    ---")
        parts.append(f" {int(g):>4}" if pd.notna(g) else "  ---")
        pr("  ".join(parts))

    pr(f"\nB. PRICE CHANNEL  (DD β₃: DWF × z_SAR, Tier 1 countries, EEZ+Year FE, cluster SE)")
    pr(f"{'Threshold':<12} {'Catch β₃':>10} {'t':>9}  {'Price β₃':>10} {'t':>9}  {'Rev β₃':>10} {'t':>9}  {'G':>5}")
    pr("-" * 80)
    for _, r in results_df.iterrows():
        d = int(r['distance_km'])
        parts = [f">={d}km      "]
        for out in ['catch', 'price', 'revenue']:
            b = r.get(f'{out}_beta3', np.nan)
            t = r.get(f'{out}_t3', np.nan)
            if pd.notna(b):
                parts.append(f"{b:>+10.4f} {t:>+6.2f}{sig(t):<3}")
            else:
                parts.append(f"{'---':>10} {'---':>9}")
        g = r.get('catch_G', np.nan)
        parts.append(f"  {int(g):>4}" if pd.notna(g) else "  ---")
        pr("  ".join(parts))

    # Show 200km well-measured subsample
    r200 = results_df[results_df['distance_km'] == 200].iloc[0]
    if pd.notna(r200.get('catch_wm_beta3')):
        pr(f"\n  200km well-measured (n_cells >= 2000):")
        for out in ['catch', 'price', 'revenue']:
            b = r200.get(f'{out}_wm_beta3', np.nan)
            t = r200.get(f'{out}_wm_t3', np.nan)
            g = r200.get(f'{out}_wm_G', np.nan)
            if pd.notna(b):
                pr(f"    {out.title():<8} β₃={b:+.4f}  t={t:+.2f}{sig(t)}  G={int(g)}")

    pr(f"\nSaved: {OUTPUT_PATH}")
    pr(f"Total time: {time.time() - t0:.0f}s")
