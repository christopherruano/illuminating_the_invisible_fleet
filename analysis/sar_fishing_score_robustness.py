#!/usr/bin/env python3
"""
SAR fishing_score threshold robustness — matches paper specs.

Displacement: cell-level simultaneous distributed lag (6 horizons),
  cell FE + AR(1), EEZ-clustered SEs, offshore >100km.
  (Eq. 1 in Section 4, Table 1)

Price channel: DD interaction log(Y) = β₁·DWF + β₂·Dark + β₃·(DWF×Dark) + FE,
  using offshore (>100km) DFI, Tier 1 directly measured sample.
  (Eq. 1 in Section 5, Table 2)

Thresholds: 0.5 (baseline, from existing cache), 0.7, 0.9.
No large intermediate files written to disk (only 8 KB output parquet).

Output: analysis/output/sar_threshold_robustness.parquet + printed table
"""
from __future__ import annotations

import gc
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS
from index_redux.v2_strong_sensor import compute_v2_strong

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
THRESHOLDS = [0.5, 0.7, 0.9]
MATCHING_SCORE_THRESHOLD = 0.01
SAR_DET_DIR = os.path.join(ROOT, 'radar', 'detections')
INDEX_DIR = os.path.join(ROOT, 'cell_indices_month')
CACHE_PATH = os.path.join(ROOT, 'analysis', 'output', 'cell_panel_v2_cache.npz')
OFFSHORE_PANEL_PATH = os.path.join(ROOT, 'dfi_v2_strong_offshore_eez_month.parquet')
SAU_PANEL_PATH = os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet')
EEZ_LOOKUP_PATH = os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet')
OUTPUT_PATH = os.path.join(ROOT, 'analysis', 'output', 'sar_threshold_robustness.parquet')

LAGS = [-2, -1, 0, 1, 2, 3]
LAG_LABELS = ['Lead 2', 'Lead 1', 'Contemp', 'Lag 1', 'Lag 2', 'Lag 3']

TIER1 = {
    'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA', 'DEU',
    'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD', 'POL', 'PRT',
    'ROU', 'SVK', 'SVN', 'ESP', 'SWE', 'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN',
    'KOR', 'AUS', 'NZL',
}


def pr(*a, **kw):
    print(*a, **kw, flush=True)


def sig(t):
    at = abs(t)
    if at >= 3.291: return '***'
    if at >= 2.576: return '**'
    if at >= 1.960: return '*'
    return ''


def ym_lag(ym, lag):
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0:
        yr -= 1; mo += 12
    while mo > 12:
        yr += 1; mo -= 12
    return yr * 100 + mo


def ym_lag_vec(yms, lag):
    """Vectorized ym_lag on numpy int arrays."""
    yr = yms // 100
    mo = (yms % 100) - lag
    yr_adj = yr + (mo - 1) // 12
    mo_adj = (mo - 1) % 12 + 1
    return (yr_adj * 100 + mo_adj).astype(np.int64)


# ---------------------------------------------------------------------------
# OLS with clustered SEs
# ---------------------------------------------------------------------------
def ols_cluster(y, X, clusters):
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    XtXinv = np.linalg.inv(X.T @ X)

    meat = np.zeros((k, k))
    cl_codes = pd.Categorical(clusters).codes.astype(np.intp)
    G = cl_codes.max() + 1
    scores = np.zeros((G, k))
    for j in range(k):
        scores[:, j] = np.bincount(cl_codes, weights=X[:, j] * resid, minlength=G)
    meat = scores.T @ scores

    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtXinv @ meat @ XtXinv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t_vals = beta / np.where(se > 1e-15, se, 1e-15)
    return {'beta': beta, 'se': se, 't': t_vals, 'n': n, 'G': int(G)}


# ---------------------------------------------------------------------------
# Step 1: Recount SAR dark detections at each threshold
# ---------------------------------------------------------------------------
def recount_sar_all_thresholds():
    """Read all SAR CSVs once, count dark fishing per cell-month at each threshold."""
    pattern = re.compile(r"sar_vessel_detections_pipe[\w]+_(\d{6})\.csv")
    accum = {t: [] for t in THRESHOLDS}

    files = sorted(f for f in os.listdir(SAR_DET_DIR)
                   if f.startswith('sar_vessel_detections_') and f.endswith('.csv'))
    pr(f"Step 1: Reading {len(files)} SAR detection files...")

    for fi, fname in enumerate(files):
        m = pattern.match(fname)
        if not m:
            continue
        yyyymm = m.group(1)

        df = pd.read_csv(os.path.join(SAR_DET_DIR, fname),
                         usecols=['lat', 'lon', 'matching_score', 'fishing_score', 'mmsi'])
        df['i_lat'] = np.floor((df['lat'].values + 90.0) * 10.0).astype(np.int32)
        df['i_lon'] = np.floor((df['lon'].values + 180.0) * 10.0).astype(np.int32)

        is_matched = (
            df['matching_score'].notna()
            & (df['matching_score'] >= MATCHING_SCORE_THRESHOLD)
            & df['mmsi'].notna()
        )

        for thresh in THRESHOLDS:
            is_fishing = df['fishing_score'].notna() & (df['fishing_score'] >= thresh)
            is_dark_fishing = ~is_matched & is_fishing
            counts = (
                df[is_dark_fishing]
                .groupby(['i_lat', 'i_lon'])
                .size()
                .reset_index(name='n_dark')
            )
            counts['yyyymm'] = yyyymm
            accum[thresh].append(counts)

        if (fi + 1) % 20 == 0:
            pr(f"  {fi+1}/{len(files)} files")

    result = {}
    for thresh in THRESHOLDS:
        result[thresh] = pd.concat(accum[thresh], ignore_index=True)
        pr(f"  Threshold {thresh}: {result[thresh]['n_dark'].sum():,} dark fishing detections")
    return result


# ---------------------------------------------------------------------------
# Step 2a: Displacement from cache (baseline only)
# ---------------------------------------------------------------------------
def run_displacement_from_cache():
    """Load existing cache, run distributed lag on v2_50 with offshore filter."""
    pr("  Loading cache for baseline displacement...")
    d = np.load(CACHE_PATH, allow_pickle=False)
    y = d['y']
    ar1 = d['ar1']
    eez = d['eez_id']
    dist = d['dist_shore']
    surge = d['v2_50']  # (N, 6), already cell-demeaned

    offshore = dist > 100
    valid = (offshore &
             np.isfinite(y) &
             np.isfinite(ar1) &
             np.all(np.isfinite(surge), axis=1))
    nv = valid.sum()
    pr(f"    Offshore valid: {nv:,} obs, {len(np.unique(eez[valid]))} EEZs")

    X = np.column_stack([surge[valid], ar1[valid]])
    r = ols_cluster(y[valid], X, eez[valid])

    # Return all 6 horizon betas
    result = {}
    for h, label in enumerate(LAG_LABELS):
        result[f'disp_{label}'] = r['beta'][h]
        result[f'disp_{label}_t'] = r['t'][h]
    result['disp_n'] = r['n']
    result['disp_G'] = r['G']
    return result


# ---------------------------------------------------------------------------
# Step 2b: Price channel from existing offshore panel (baseline only)
# ---------------------------------------------------------------------------
def run_price_from_panel(offshore_panel):
    """Run DD: log(Y) = β₁·DWF + β₂·Dark + β₃·(DWF×Dark) + EEZ FE + Year FE."""
    if not os.path.exists(SAU_PANEL_PATH):
        pr("    WARNING: SAU panel not found, skipping price")
        return None

    # Annual offshore DFI (2017-2019)
    panel = offshore_panel[offshore_panel['year'].isin([2017, 2018, 2019])].copy()
    annual = panel.groupby(['eez_id', 'year']).agg(
        dark=('dfi_v2_mean', 'mean'),
    ).reset_index()

    # Load SAU species panel
    sau = pd.read_parquet(SAU_PANEL_PATH)
    mg = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                   how='left', suffixes=('', '_v2'))

    # Tier 1 filter
    eez_lk = pd.read_parquet(EEZ_LOOKUP_PATH,
                             columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    mg = mg.merge(eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
                  left_on='MRGID', right_on='eez_lk', how='left')
    tier1 = mg[mg['iso3'].str[:3].isin(TIER1)].copy()

    results = {}
    for out_col, label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        df = tier1.dropna(subset=[out_col, 'dark', 'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            continue

        y = df[out_col].values.astype(float).copy()
        dwf = df['is_iuu_target'].astype(float).values.copy()
        dark = df['dark'].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction = (dwf * dark).copy()

        # Iterative demeaning (EEZ + year FE)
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
            results[label] = {'beta3': r['beta'][2], 't3': r['t'][2], 'n': r['n'], 'G': r['G']}

    return results


# ---------------------------------------------------------------------------
# Step 3: Stream cell_indices for non-baseline thresholds
#   Returns (cell_dfi_lookup, offshore_eez_panel)
# ---------------------------------------------------------------------------
def stream_and_compute(sar_counts, threshold, cache_cells):
    """
    Stream cell_indices_month, swap SAR counts, compute DFI v2.
    Returns:
      cell_dfi_lookup: dict[cell_key] -> dict[yyyymm -> dfi_v2]
      offshore_panel: DataFrame with EEZ-month offshore DFI
    """
    read_cols = NEEDED_COLS + ['distance_to_shore_km']
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    pr(f"    Streaming {len(files)} months for threshold {threshold}...")

    # Precompute SAR counts as dict for fast lookup
    sar_df = sar_counts[sar_counts['yyyymm'].notna()].copy()
    sar_df['yyyymm'] = sar_df['yyyymm'].astype(str)

    cell_dfi = {}  # cell_key -> {yyyymm_int: dfi_v2}
    offshore_parts = []
    t0 = time.time()

    for fi, fname in enumerate(files):
        yyyymm_str = fname.split('_')[-1].replace('.parquet', '')
        yyyymm_int = int(yyyymm_str)

        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=read_cols)
        df = df[df['eez_id'].notna()].copy()
        if len(df) == 0:
            continue

        # Swap SAR counts
        month_sar = sar_df[sar_df['yyyymm'] == yyyymm_str][['i_lat', 'i_lon', 'n_dark']]
        if len(month_sar) > 0:
            df = df.drop(columns=['n_detect_dark_fishing'])
            df = df.merge(month_sar, on=['i_lat', 'i_lon'], how='left')
            df['n_detect_dark_fishing'] = df['n_dark'].fillna(0).astype(np.int32)
            df.drop(columns=['n_dark'], inplace=True)
        else:
            df['n_detect_dark_fishing'] = 0

        # Compute DFI v2 on ALL cells (for displacement — matches cache builder)
        v = compute_v2_for_month(df)
        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])

        # Store cell-level DFI for displacement (only cache cells)
        ck = (df['i_lat'].values.astype(np.int64) * 10000 +
              df['i_lon'].values.astype(np.int64))
        in_cache = np.isin(ck, cache_cells)

        for idx in np.where(in_cache)[0]:
            key = int(ck[idx])
            dfi_val = float(v['dfi_v2'][idx])
            if key not in cell_dfi:
                cell_dfi[key] = {}
            cell_dfi[key][yyyymm_int] = dfi_val

        # Offshore EEZ aggregation for price channel
        # Paper's Section 5 spec: filter to offshore (100km+) BEFORE computing
        # v2, AND apply strong-sensor gate (NaN out VIIRS-only cells).
        # This matches index_redux/v2_strong_sensor.py + run_offshore_price.py
        offshore_mask = df['shore_band'] == '100km+'
        if offshore_mask.sum() > 0:
            df_off = df[offshore_mask].copy()
            v_off = compute_v2_strong(df_off)
            tmp = pd.DataFrame({
                'eez_id': df_off['eez_id'].values,
                'dfi_v2': v_off['dfi_v2'],
            })
            agg = tmp.groupby('eez_id').agg(
                dfi_v2_mean=('dfi_v2', 'mean'),
                n_cells=('dfi_v2', 'size'),
            ).reset_index()
            agg['year'] = year
            agg['month'] = month
            agg['yyyymm'] = yyyymm_int
            offshore_parts.append(agg)
            del df_off, v_off

        del df
        if (fi + 1) % 20 == 0:
            pr(f"      {fi+1}/{len(files)} ({time.time()-t0:.0f}s)")

    offshore_panel = pd.concat(offshore_parts, ignore_index=True) if offshore_parts else pd.DataFrame()
    pr(f"    Done: {len(cell_dfi):,} cells with DFI, "
       f"{len(offshore_panel):,} EEZ-month offshore rows ({time.time()-t0:.0f}s)")
    return cell_dfi, offshore_panel


# ---------------------------------------------------------------------------
# Step 4: Build surge matrix from cache + new DFI, run displacement
# ---------------------------------------------------------------------------
def run_displacement_from_lookup(cache, cell_dfi):
    """Reconstruct surge indicators from new DFI, run distributed lag.
    Vectorized: builds a composite-key lookup and uses pd.Series.map."""
    y = cache['y']
    ar1 = cache['ar1']
    eez = cache['eez_id']
    dist = cache['dist_shore']
    obs_cell = cache['cell_id'].astype(np.int64)
    obs_ym = cache['yyyymm'].astype(np.int64)
    n = len(y)

    pr("    Building surge lookup from new DFI values...")
    t0 = time.time()

    # Step 1: Compute per-cell p50 and build surge lookup dict
    #   key = cell_key * 1_000_000 + yyyymm  →  surge indicator (0.0 or 1.0)
    surge_lookup = {}
    n_cells_ok = 0
    for ck, series in cell_dfi.items():
        vals = [v for v in series.values() if np.isfinite(v)]
        if len(vals) < 6:
            continue
        p50 = float(np.percentile(vals, 50))
        ck64 = int(ck)
        for ym_val, dfi_val in series.items():
            if np.isfinite(dfi_val):
                surge_lookup[ck64 * 1_000_000 + int(ym_val)] = float(dfi_val > p50)
        n_cells_ok += 1

    pr(f"      Lookup: {len(surge_lookup):,} entries from {n_cells_ok:,} cells ({time.time()-t0:.0f}s)")

    # Step 2: Convert to pandas Series for fast .map()
    lookup_series = pd.Series(surge_lookup, dtype=np.float64)
    del surge_lookup; gc.collect()

    # Step 3: For each horizon, look up surge via composite key
    surge = np.full((n, 6), np.nan, dtype=np.float64)
    for h, lag_k in enumerate(LAGS):
        target_ym = ym_lag_vec(obs_ym, lag_k)
        composite = obs_cell * 1_000_000 + target_ym
        surge[:, h] = composite.to_series().map(lookup_series).values \
            if hasattr(composite, 'to_series') \
            else pd.Series(composite).map(lookup_series).values
        pr(f"      Horizon {LAG_LABELS[h]}: {np.isfinite(surge[:, h]).sum():,} / {n:,} matched")

    del lookup_series; gc.collect()

    # Step 4: Within-cell demeaning via bincount (vectorized)
    cell_codes = pd.Categorical(obs_cell).codes.astype(np.intp)
    n_groups = cell_codes.max() + 1
    for h in range(6):
        col = surge[:, h]
        finite = np.isfinite(col)
        if finite.sum() == 0:
            continue
        sums = np.bincount(cell_codes[finite], weights=col[finite], minlength=n_groups)
        counts = np.bincount(cell_codes[finite], minlength=n_groups).astype(float)
        counts[counts == 0] = 1.0
        means = sums / counts
        surge[finite, h] -= means[cell_codes[finite]]

    pr(f"    Surge matrix built ({time.time()-t0:.0f}s)")

    # Step 5: Run regression (offshore only)
    offshore = dist > 100
    valid = (offshore &
             np.isfinite(y) &
             np.isfinite(ar1) &
             np.all(np.isfinite(surge), axis=1))
    nv = valid.sum()
    n_eez = len(np.unique(eez[valid]))
    pr(f"    Valid offshore: {nv:,} obs, {n_eez} EEZs")

    if nv < 100:
        return None

    X = np.column_stack([surge[valid], ar1[valid]])
    r = ols_cluster(y[valid], X, eez[valid])

    result = {}
    for h, label in enumerate(LAG_LABELS):
        result[f'disp_{label}'] = r['beta'][h]
        result[f'disp_{label}_t'] = r['t'][h]
    result['disp_n'] = r['n']
    result['disp_G'] = r['G']
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    t_total = time.time()

    # Step 1: Recount SAR detections
    sar_counts = recount_sar_all_thresholds()

    # Load cache once (for baseline + cell matching)
    pr("\nLoading cache...")
    cache = np.load(CACHE_PATH, allow_pickle=False)
    cache_dict = {k: cache[k] for k in cache.files}
    cache_cells = np.unique(cache_dict['cell_id'])
    pr(f"  Cache: {len(cache_dict['y']):,} obs, {len(cache_cells):,} cells")

    rows = []
    for thresh in THRESHOLDS:
        pr(f"\n{'='*60}")
        pr(f"THRESHOLD: fishing_score >= {thresh}")
        pr(f"{'='*60}")

        if thresh == 0.5:
            # Baseline: use cache for displacement, existing panel for price
            disp = run_displacement_from_cache()

            pr("  Loading offshore panel for baseline price...")
            off_panel = pd.read_parquet(OFFSHORE_PANEL_PATH)
            pc = run_price_from_panel(off_panel)
            del off_panel
        else:
            # Non-baseline: stream and rebuild
            cell_dfi, off_panel = stream_and_compute(
                sar_counts[thresh], thresh, cache_cells
            )

            disp = run_displacement_from_lookup(cache_dict, cell_dfi)
            del cell_dfi; gc.collect()

            pc = run_price_from_panel(off_panel) if len(off_panel) > 0 else None
            del off_panel; gc.collect()

        # Assemble row
        row = {'threshold': thresh}
        if disp:
            for k, v in disp.items():
                row[k] = v
        if pc:
            for outcome in ['Catch', 'Price', 'Revenue']:
                if outcome in pc:
                    row[f'{outcome.lower()}_beta3'] = pc[outcome]['beta3']
                    row[f'{outcome.lower()}_t3'] = pc[outcome]['t3']
                    row[f'{outcome.lower()}_n'] = pc[outcome]['n']
        rows.append(row)

    del cache_dict; gc.collect()

    # Save results
    results_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    results_df.to_parquet(OUTPUT_PATH, index=False)

    # Print table
    pr(f"\n{'='*100}")
    pr("SAR FISHING SCORE THRESHOLD ROBUSTNESS (paper specs)")
    pr(f"{'='*100}")
    pr(f"{'Threshold':<12} {'Surge β':>12} {'(t)':>8} "
       f"{'Catch β₃':>12} {'(t)':>8} {'Price β₃':>12} {'(t)':>8} {'Revenue β₃':>12} {'(t)':>8}")
    pr("-" * 100)
    for _, r in results_df.iterrows():
        t = r['threshold']
        # Displacement: report Contemp (surge k=0)
        d_b = r.get('disp_Contemp', np.nan)
        d_t = r.get('disp_Contemp_t', np.nan)
        d_str = f"{d_b:+.4f}{sig(d_t)}" if pd.notna(d_b) else "---"
        d_t_str = f"({d_t:+.2f})" if pd.notna(d_t) else ""

        c_b = r.get('catch_beta3', np.nan)
        c_t = r.get('catch_t3', np.nan)
        c_str = f"{c_b:+.3f}{sig(c_t)}" if pd.notna(c_b) else "---"
        c_t_str = f"({c_t:+.2f})" if pd.notna(c_t) else ""

        p_b = r.get('price_beta3', np.nan)
        p_t = r.get('price_t3', np.nan)
        p_str = f"{p_b:+.3f}{sig(p_t)}" if pd.notna(p_b) else "---"
        p_t_str = f"({p_t:+.2f})" if pd.notna(p_t) else ""

        rv_b = r.get('revenue_beta3', np.nan)
        rv_t = r.get('revenue_t3', np.nan)
        rv_str = f"{rv_b:+.3f}{sig(rv_t)}" if pd.notna(rv_b) else "---"
        rv_t_str = f"({rv_t:+.2f})" if pd.notna(rv_t) else ""

        pr(f"{t:<12.1f} {d_str:>12} {d_t_str:>8} "
           f"{c_str:>12} {c_t_str:>8} {p_str:>12} {p_t_str:>8} {rv_str:>12} {rv_t_str:>8}")

    # Also print full IRF for each threshold
    pr(f"\n{'='*100}")
    pr("FULL DISTRIBUTED LAG PROFILE")
    pr(f"{'='*100}")
    pr(f"{'Threshold':<12} " + "  ".join(f"{l:>12}" for l in LAG_LABELS))
    pr("-" * 100)
    for _, r in results_df.iterrows():
        t = r['threshold']
        vals = []
        for label in LAG_LABELS:
            b = r.get(f'disp_{label}', np.nan)
            tv = r.get(f'disp_{label}_t', np.nan)
            if pd.notna(b):
                vals.append(f"{b:+.4f}{sig(tv)}")
            else:
                vals.append("---")
        pr(f"{t:<12.1f} " + "  ".join(f"{v:>12}" for v in vals))

    pr(f"\nSaved: {OUTPUT_PATH}")
    pr(f"Total time: {time.time() - t_total:.0f}s")
