#!/usr/bin/env python3
"""
Quality-adjusted mediation: does IUU push fishermen to less productive waters?

The raw AIS-hours mediator (from decompose_extraction_displacement.py) found ~16%
mediation, but all AIS hours are treated equally. If fishermen relocate to lower-CHL
waters, the productivity-adjusted displacement is larger than raw hours suggest.

This script builds three quality-adjusted mediators:
  1. AIS-weighted CHL:  Σ(AIS_hrs × CHL_cell) / Σ(AIS_hrs)  per EEZ-month
  2. AIS-weighted SST:  Same, for SST (thermal habitat quality)
  3. AIS-weighted NPP:  Same, for NPP (net primary productivity)
  4. Composite:         PCA/z-score combination of all three

Then tests:
  (a) Does DFI predict lower weighted-CHL? (quality displacement test)
  (b) Does the mediation fraction increase with quality-adjusted hours?
  (c) Effective hours = AIS_hrs × (local_prod / EEZ_mean_prod) as alternative mediator

Inputs:
  - cell_ais_dfi_merged.parquet (5.1M rows: cell × month, 33 EEZs)
  - chl_monthly_grid/*.parquet (108 months, ~3.5M cells each)
  - sst_monthly_grid/*.parquet (108 months, ~4.3M cells each)
  - npp_monthly_grid/*.parquet (108 months, ~3.3M cells each)
  - prices/sau_dfi_species_panel.parquet (for mediation with SAU catch)
  - ais_flag_global.parquet, dfi_v2_eez_month.parquet

Outputs:
  - analysis/output/quality_adjusted_eez_month.parquet
  - analysis/output/quality_adjusted_mediation.parquet
"""

import numpy as np
import pandas as pd
import os
import sys
from glob import glob
from time import time

ROOT = "/Users/chrisruano/Research/Thesis_redux"
OUT = os.path.join(ROOT, "analysis", "output")
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, ROOT)

def pr(*a, **kw):
    print(*a, **kw, flush=True)

def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# ── OLS with EEZ-clustered SE (from decompose script) ─────────────────
def ols_cluster(y, X, clusters):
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
        score = Xv[mask].T @ e[mask]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'k': k, 'G': G,
            'r2': 1 - sse / sst if sst > 0 else 0}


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


# ═══════════════════════════════════════════════════════════════════════
# STEP 1: BUILD QUALITY-ADJUSTED EEZ-MONTH PANEL
# ═══════════════════════════════════════════════════════════════════════
def load_env_for_cells(cell_keys, source, var_col, grid_dir):
    """
    Load environmental data for ONLY the cells in our panel, month by month.

    cell_keys: set of (i_lat, i_lon) tuples
    source: label for progress messages
    var_col: column name (e.g. 'chl_mean', 'sst_mean', 'npp_mean')
    grid_dir: path to monthly parquet directory

    Returns: DataFrame with (i_lat, i_lon, yyyymm, {var_col})
    """
    files = sorted(glob(os.path.join(grid_dir, '*.parquet')))
    pr(f"  Loading {source}: {len(files)} files, filtering to {len(cell_keys):,} cells...")

    # Build a lookup set of integer keys for fast filtering
    key_set = cell_keys  # already a set of (i_lat, i_lon) tuples

    # Build a DataFrame of unique cell keys for merge-based filtering
    key_df = pd.DataFrame(list(cell_keys), columns=['i_lat', 'i_lon'])

    chunks = []
    t0 = time()
    for i, f in enumerate(files):
        # Extract yyyymm from filename (last 6 digits before .parquet)
        basename = os.path.basename(f)
        yyyymm_str = basename.split('_')[-1].replace('.parquet', '')
        if not yyyymm_str.isdigit() or len(yyyymm_str) != 6:
            continue
        yyyymm = int(yyyymm_str)
        # Only load months in our panel range (2017-2024)
        if yyyymm < 201701 or yyyymm > 202412:
            continue

        # Read only the columns we need
        df = pd.read_parquet(f, columns=['i_lat', 'i_lon', var_col])
        # Filter to our cells using inner merge (fast, vectorized)
        df = df.merge(key_df, on=['i_lat', 'i_lon'], how='inner')
        df['yyyymm'] = yyyymm
        chunks.append(df[['i_lat', 'i_lon', 'yyyymm', var_col]])

        if (i + 1) % 24 == 0:
            pr(f"    {source}: {i+1}/{len(files)} files, "
               f"{sum(len(c) for c in chunks):,} rows, {time()-t0:.0f}s")

    result = pd.concat(chunks, ignore_index=True)
    pr(f"    {source} done: {len(result):,} rows, {time()-t0:.0f}s")
    return result


def build_quality_panel():
    """Build cell-month panel with AIS hours + environmental quality."""
    t0 = time()

    # ── Load cell panel ──
    pr("Loading cell_ais_dfi_merged...")
    cells = pd.read_parquet(
        os.path.join(ROOT, 'cell_ais_dfi_merged.parquet'),
        columns=['i_lat', 'i_lon', 'yyyymm', 'eez_id', 'year', 'month',
                 'ais_fishing_hours', 'ais_total_hours', 'ais_n_vessels',
                 'surge', 'ais_z', 'd_ais_z']
    )
    cells['yyyymm'] = cells['yyyymm'].astype(int)
    pr(f"  Cells: {len(cells):,} rows, {cells[['i_lat','i_lon']].drop_duplicates().shape[0]:,} unique cells")

    # Build cell key set for filtering environmental data
    cell_keys = set(zip(cells['i_lat'].values, cells['i_lon'].values))

    # ── Load environmental variables (filtered to our cells) ──
    chl = load_env_for_cells(
        cell_keys, 'CHL', 'chl_mean',
        os.path.join(ROOT, 'chl_monthly_grid')
    )
    sst = load_env_for_cells(
        cell_keys, 'SST', 'sst_mean',
        os.path.join(ROOT, 'sst_monthly_grid')
    )
    npp = load_env_for_cells(
        cell_keys, 'NPP', 'npp_mean',
        os.path.join(ROOT, 'npp_monthly_grid')
    )

    # ── Merge environmental data onto cell panel ──
    pr("Merging environmental data...")
    merge_keys = ['i_lat', 'i_lon', 'yyyymm']
    cells = cells.merge(chl, on=merge_keys, how='left')
    cells = cells.merge(sst, on=merge_keys, how='left')
    cells = cells.merge(npp, on=merge_keys, how='left')

    chl_cov = cells['chl_mean'].notna().mean()
    sst_cov = cells['sst_mean'].notna().mean()
    npp_cov = cells['npp_mean'].notna().mean()
    pr(f"  Coverage: CHL {100*chl_cov:.1f}%, SST {100*sst_cov:.1f}%, NPP {100*npp_cov:.1f}%")

    # ── Compute EEZ-month aggregates ──
    pr("Computing EEZ-month quality-adjusted aggregates...")

    # For each environmental variable, compute:
    #   (1) AIS-weighted mean: Σ(AIS_hrs × var) / Σ(AIS_hrs)
    #   (2) EEZ-month mean (unweighted): baseline for normalization
    #   (3) Effective hours: AIS_hrs × (cell_var / EEZ_mean_var)

    # AIS fishing hours (floor at 0 for weighting)
    hrs = cells['ais_fishing_hours'].clip(lower=0).values

    eez_month_rows = []
    for (eez, ym), grp in cells.groupby(['eez_id', 'yyyymm']):
        h = grp['ais_fishing_hours'].clip(lower=0).values
        total_hrs = h.sum()
        n_cells = len(grp)
        n_active = (h > 0).sum()

        row = {
            'eez_id': eez, 'yyyymm': ym,
            'year': grp['year'].iloc[0], 'month': grp['month'].iloc[0],
            'ais_hours_total': total_hrs,
            'n_cells': n_cells,
            'n_active_cells': n_active,
        }

        # Surge statistics
        surges = grp['surge'].values
        row['surge_frac'] = (surges > 0).mean() if len(surges) > 0 else 0
        row['surge_mean'] = np.nanmean(surges)

        for var in ['chl_mean', 'sst_mean', 'npp_mean']:
            vals = grp[var].values
            valid = np.isfinite(vals)

            # Unweighted EEZ-month mean
            if valid.sum() > 0:
                row[f'{var}_eez'] = np.nanmean(vals)
            else:
                row[f'{var}_eez'] = np.nan

            # AIS-weighted mean (where var is available AND hrs > 0)
            mask = valid & (h > 0)
            if mask.sum() > 0:
                row[f'{var}_ais_wt'] = np.average(vals[mask], weights=h[mask])
            else:
                row[f'{var}_ais_wt'] = np.nan

            # Effective hours: Σ hrs × (cell_var / EEZ_mean_var)
            eez_mean = row[f'{var}_eez']
            if valid.sum() > 0 and eez_mean is not None and eez_mean > 1e-10:
                quality_ratio = np.where(valid, vals / eez_mean, 1.0)
                row[f'effective_hrs_{var}'] = np.sum(h * quality_ratio)
            else:
                row[f'effective_hrs_{var}'] = total_hrs

        eez_month_rows.append(row)

    eez_month = pd.DataFrame(eez_month_rows)
    pr(f"  EEZ-month panel: {len(eez_month):,} rows, {eez_month['eez_id'].nunique()} EEZs")
    pr(f"  Time range: {eez_month['yyyymm'].min()} - {eez_month['yyyymm'].max()}")

    # ── Log transforms for regression ──
    for c in ['ais_hours_total', 'effective_hrs_chl_mean',
              'effective_hrs_sst_mean', 'effective_hrs_npp_mean']:
        eez_month[f'log_{c}'] = np.log1p(eez_month[c].clip(lower=0))
    for var in ['chl_mean', 'sst_mean', 'npp_mean']:
        eez_month[f'log_{var}_ais_wt'] = np.log(eez_month[f'{var}_ais_wt'].clip(lower=1e-6))

    # ── Composite productivity (z-score average of CHL, SST, NPP) ──
    for var in ['chl_mean_ais_wt', 'sst_mean_ais_wt', 'npp_mean_ais_wt']:
        mu = eez_month[var].mean()
        sd = eez_month[var].std()
        if sd > 1e-10:
            eez_month[f'{var}_z'] = (eez_month[var] - mu) / sd
        else:
            eez_month[f'{var}_z'] = 0.0

    # Composite = mean of z-scores (CHL + NPP most relevant; SST is habitat not food)
    eez_month['prod_composite_z'] = eez_month[
        ['chl_mean_ais_wt_z', 'npp_mean_ais_wt_z']
    ].mean(axis=1)
    # Include SST version too
    eez_month['prod_composite3_z'] = eez_month[
        ['chl_mean_ais_wt_z', 'sst_mean_ais_wt_z', 'npp_mean_ais_wt_z']
    ].mean(axis=1)

    # Save
    out_path = os.path.join(OUT, 'quality_adjusted_eez_month.parquet')
    eez_month.to_parquet(out_path, index=False)
    pr(f"  Saved: {out_path}")
    pr(f"  Build time: {time()-t0:.0f}s")

    return eez_month, cells


# ═══════════════════════════════════════════════════════════════════════
# STEP 2: QUALITY DISPLACEMENT TEST — DFI → PRODUCTIVITY
# ═══════════════════════════════════════════════════════════════════════
def test_quality_displacement(qa_panel):
    """
    Test: does higher DFI push fishermen to less productive waters?

    TWFE: log(AIS-weighted CHL) ~ DFI + EEZ_FE + month_FE
    If β < 0: yes, displacement degrades fishing quality.
    """
    pr("\n" + "=" * 70)
    pr("STEP 2: QUALITY DISPLACEMENT TEST")
    pr("Does DFI push fishermen to less productive waters?")
    pr("=" * 70)

    # Merge with DFI
    dfi = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    dfi['yyyymm'] = dfi['yyyymm'].astype(int)
    # Get the DFI column (handle naming)
    dfi_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in dfi.columns else 'dfi_v2_mean'
    dfi_sub = dfi[['eez_id', 'yyyymm', dfi_col]].copy()
    dfi_sub.rename(columns={dfi_col: 'dfi'}, inplace=True)

    panel = qa_panel.merge(dfi_sub, on=['eez_id', 'yyyymm'], how='inner')
    panel = panel.dropna(subset=['dfi'])
    pr(f"  Panel with DFI: {len(panel):,} rows, {panel['eez_id'].nunique()} EEZs")

    # ── Test each quality measure ──
    outcomes = [
        ('log_chl_mean_ais_wt', 'log(AIS-weighted CHL)'),
        ('log_sst_mean_ais_wt', 'log(AIS-weighted SST)'),
        ('log_npp_mean_ais_wt', 'log(AIS-weighted NPP)'),
        ('prod_composite_z', 'Prod composite (CHL+NPP)'),
        ('prod_composite3_z', 'Prod composite (CHL+SST+NPP)'),
    ]

    pr(f"\n  {'Outcome':<35} {'β(DFI)':>10} {'SE':>10} {'t':>8} {'n':>8} {'G':>5}")
    pr("  " + "-" * 80)

    results = []
    for col, label in outcomes:
        df = panel.dropna(subset=[col, 'dfi']).copy()
        if len(df) < 100:
            continue

        eez = df['eez_id'].values.astype(float)
        ym = df['yyyymm'].values.astype(float)
        y_raw = df[col].values.astype(float)
        x_raw = df['dfi'].values.astype(float)

        y_dm, x_dm = demean_fe([y_raw, x_raw], eez, ym)
        X = x_dm.reshape(-1, 1)
        r = ols_cluster(y_dm, X, eez)

        if r:
            pr(f"  {label:<35} {r['beta'][0]:>+10.4f} {r['se'][0]:>10.4f} "
               f"{r['t'][0]:>+8.2f}{sig(r['t'][0]):3s} {r['n']:>8,} {r['G']:>5}")
            results.append({
                'outcome': label, 'col': col,
                'beta': r['beta'][0], 'se': r['se'][0], 't': r['t'][0],
                'n': r['n'], 'G': r['G'], 'r2': r['r2']
            })

    # ── Also test: does DFI predict AIS hours shift to lower-quality cells? ──
    # Regress: Δ(AIS-weighted CHL) ~ DFI_lag1
    pr("\n  LAGGED TESTS (DFI at t-1 → quality at t):")
    panel_sorted = panel.sort_values(['eez_id', 'yyyymm'])
    panel_sorted['dfi_lag1'] = panel_sorted.groupby('eez_id')['dfi'].shift(1)
    panel_sorted['dfi_lag2'] = panel_sorted.groupby('eez_id')['dfi'].shift(2)

    for lag_col, lag_label in [('dfi_lag1', 'DFI(t-1)'), ('dfi_lag2', 'DFI(t-2)')]:
        for col, label in outcomes[:3]:  # CHL, SST, NPP only
            df = panel_sorted.dropna(subset=[col, lag_col]).copy()
            if len(df) < 100:
                continue
            eez = df['eez_id'].values.astype(float)
            ym = df['yyyymm'].values.astype(float)
            y_raw = df[col].values.astype(float)
            x_raw = df[lag_col].values.astype(float)
            y_dm, x_dm = demean_fe([y_raw, x_raw], eez, ym)
            r = ols_cluster(y_dm, x_dm.reshape(-1, 1), eez)
            if r:
                pr(f"  {lag_label} → {label:<25} β={r['beta'][0]:>+.4f} "
                   f"t={r['t'][0]:>+.2f}{sig(r['t'][0]):3s}")
                results.append({
                    'outcome': f'{lag_label} → {label}', 'col': col,
                    'beta': r['beta'][0], 'se': r['se'][0], 't': r['t'][0],
                    'n': r['n'], 'G': r['G'], 'r2': r['r2']
                })

    return results


# ═══════════════════════════════════════════════════════════════════════
# STEP 3: QUALITY-ADJUSTED MEDIATION
# ═══════════════════════════════════════════════════════════════════════
def run_quality_mediation(qa_panel):
    """
    Baron-Kenny mediation with quality-adjusted mediators.

    Compare mediation fractions:
      (a) M = log(raw AIS hours)          — baseline (should reproduce ~16%)
      (b) M = log(effective hours, CHL)    — quality-adjusted
      (c) M = log(effective hours, NPP)    — alternative productivity
      (d) M = log(AIS-weighted CHL)        — pure quality channel
      (e) M = prod_composite_z             — composite productivity

    If quality-adjusted mediation > raw mediation → displacement matters
    more than raw hours suggest (fishermen lose quality, not just quantity).
    """
    pr("\n" + "=" * 70)
    pr("STEP 3: QUALITY-ADJUSTED MEDIATION (Baron-Kenny)")
    pr("=" * 70)

    # Build mediation panel: need SAU catch × DFI × quality-adjusted AIS
    pr("Loading SAU panel...")
    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    pr(f"  SAU: {sau.shape}, {sau['MRGID'].nunique()} EEZs, years {sau['year'].unique()}")

    # AIS at EEZ-year
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_flag_global.parquet'))
    ais_yr = ais.groupby(['eez_id', 'year']).agg(
        ais_hours=('fishing_hours', 'sum'),
    ).reset_index()
    ais_yr['log_ais_hours'] = np.log1p(ais_yr['ais_hours'])

    # Quality-adjusted at EEZ-year (aggregate monthly to annual)
    qa_yr = qa_panel.groupby(['eez_id', 'year']).agg(
        ais_hours_qa=('ais_hours_total', 'sum'),
        eff_hrs_chl=('effective_hrs_chl_mean', 'sum'),
        eff_hrs_npp=('effective_hrs_npp_mean', 'sum'),
        eff_hrs_sst=('effective_hrs_sst_mean', 'sum'),
        # AIS-weighted CHL: annual = sum(monthly_weighted_chl × monthly_hrs) / sum(monthly_hrs)
        # Need to recompute from monthly
    ).reset_index()

    # For AIS-weighted CHL annual: weight monthly CHL by monthly AIS hours
    monthly = qa_panel[['eez_id', 'year', 'ais_hours_total',
                         'chl_mean_ais_wt', 'sst_mean_ais_wt', 'npp_mean_ais_wt',
                         'prod_composite_z']].copy()
    monthly['hrs_x_chl'] = monthly['ais_hours_total'] * monthly['chl_mean_ais_wt'].fillna(0)
    monthly['hrs_x_sst'] = monthly['ais_hours_total'] * monthly['sst_mean_ais_wt'].fillna(0)
    monthly['hrs_x_npp'] = monthly['ais_hours_total'] * monthly['npp_mean_ais_wt'].fillna(0)
    monthly['hrs_x_comp'] = monthly['ais_hours_total'] * monthly['prod_composite_z'].fillna(0)

    annual_wt = monthly.groupby(['eez_id', 'year']).agg(
        sum_hrs=('ais_hours_total', 'sum'),
        sum_hrs_chl=('hrs_x_chl', 'sum'),
        sum_hrs_sst=('hrs_x_sst', 'sum'),
        sum_hrs_npp=('hrs_x_npp', 'sum'),
        sum_hrs_comp=('hrs_x_comp', 'sum'),
    ).reset_index()
    annual_wt['chl_ais_wt_annual'] = annual_wt['sum_hrs_chl'] / annual_wt['sum_hrs'].clip(lower=1)
    annual_wt['sst_ais_wt_annual'] = annual_wt['sum_hrs_sst'] / annual_wt['sum_hrs'].clip(lower=1)
    annual_wt['npp_ais_wt_annual'] = annual_wt['sum_hrs_npp'] / annual_wt['sum_hrs'].clip(lower=1)
    annual_wt['comp_ais_wt_annual'] = annual_wt['sum_hrs_comp'] / annual_wt['sum_hrs'].clip(lower=1)

    qa_yr = qa_yr.merge(annual_wt[['eez_id', 'year',
                                     'chl_ais_wt_annual', 'sst_ais_wt_annual',
                                     'npp_ais_wt_annual', 'comp_ais_wt_annual']],
                          on=['eez_id', 'year'], how='left')

    # Log transforms
    for c in ['eff_hrs_chl', 'eff_hrs_npp', 'eff_hrs_sst', 'ais_hours_qa']:
        qa_yr[f'log_{c}'] = np.log1p(qa_yr[c].clip(lower=0))
    qa_yr['log_chl_ais_wt'] = np.log(qa_yr['chl_ais_wt_annual'].clip(lower=1e-6))
    qa_yr['log_npp_ais_wt'] = np.log(qa_yr['npp_ais_wt_annual'].clip(lower=1e-6))

    # V2 DFI annual
    from index_redux.price_channel import build_v2_annual
    v2_ann = build_v2_annual()

    # ── Merge ──
    panel = sau.merge(
        ais_yr, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'], how='left'
    )
    panel = panel.merge(
        qa_yr, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
        how='left', suffixes=('', '_qa')
    )
    panel = panel.merge(
        v2_ann, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
        how='left', suffixes=('', '_v2')
    )

    # Restrict to EEZs with quality data
    panel = panel.dropna(subset=['dfi_v2_mean', 'log_ais_hours']).copy()
    has_qa = panel['eff_hrs_chl'].notna().sum()
    pr(f"  Mediation panel: {len(panel):,} rows, {panel['MRGID'].nunique()} EEZs")
    pr(f"  With quality data: {has_qa:,} ({100*has_qa/len(panel):.1f}%)")

    # ── Run mediation across specifications ──
    mediator_specs = [
        ('log_ais_hours', 'Raw AIS hours (baseline)'),
        ('log_ais_hours_qa', 'AIS hours (33-EEZ subset)'),
        ('log_eff_hrs_chl', 'Effective hrs (CHL-adjusted)'),
        ('log_eff_hrs_npp', 'Effective hrs (NPP-adjusted)'),
        ('log_eff_hrs_sst', 'Effective hrs (SST-adjusted)'),
        ('log_chl_ais_wt', 'AIS-weighted CHL (quality channel)'),
        ('log_npp_ais_wt', 'AIS-weighted NPP (quality channel)'),
        ('comp_ais_wt_annual', 'Composite productivity (CHL+NPP)'),
    ]

    results = []
    pr(f"\n  {'Mediator':<40} {'Total β₃':>9} {'Direct β₃':>10} "
       f"{'Med %':>7} {'Sobel t':>8} {'n':>8}")
    pr("  " + "-" * 90)

    for med_col, med_label in mediator_specs:
        df = panel.dropna(subset=['log_catch', 'dfi_v2_mean', med_col,
                                    'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            pr(f"  {med_label:<40} SKIP (n={len(df)})")
            continue

        dwf = df['is_iuu_target'].astype(float).values
        dark = df['dfi_v2_mean'].values.astype(float)
        mediator = df[med_col].values.astype(float)
        y = df['log_catch'].values.astype(float)
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction_td = dwf * dark
        interaction_tm = dwf * mediator

        # Step 1: Total effect
        y1, dwf1, dark1, int1 = demean_fe(
            [y.copy(), dwf.copy(), dark.copy(), interaction_td.copy()], eez, yr
        )
        r1 = ols_cluster(y1, np.column_stack([dwf1, dark1, int1]), eez)

        # Step 2: First stage (DFI → mediator)
        m2, dwf2, dark2, int2 = demean_fe(
            [mediator.copy(), dwf.copy(), dark.copy(), interaction_td.copy()], eez, yr
        )
        r2 = ols_cluster(m2, np.column_stack([dwf2, dark2, int2]), eez)

        # Step 3: Mediation (catch ~ DFI + mediator)
        y3, dwf3, dark3, int_td3, med3, int_tm3 = demean_fe(
            [y.copy(), dwf.copy(), dark.copy(), interaction_td.copy(),
             mediator.copy(), interaction_tm.copy()], eez, yr
        )
        r3 = ols_cluster(y3, np.column_stack([dwf3, dark3, int_td3, med3, int_tm3]), eez)

        if r1 is None or r2 is None or r3 is None:
            continue

        total_beta = r1['beta'][2]
        direct_beta = r3['beta'][2]
        first_stage = r2['beta'][2]
        med_beta = r3['beta'][3]

        if abs(total_beta) > 1e-10:
            med_frac = (total_beta - direct_beta) / total_beta
        else:
            med_frac = np.nan

        indirect = first_stage * med_beta
        sobel_se = np.sqrt(first_stage**2 * r3['se'][3]**2 +
                           med_beta**2 * r2['se'][2]**2)
        sobel_t = indirect / sobel_se if sobel_se > 1e-10 else np.nan

        pr(f"  {med_label:<40} {total_beta:>+9.4f} {direct_beta:>+10.4f} "
           f"{100*med_frac:>6.1f}% {sobel_t:>+8.2f}{sig(sobel_t):3s} {r1['n']:>8,}")

        results.append({
            'mediator': med_label, 'col': med_col,
            'total_beta': total_beta, 'total_se': r1['se'][2], 'total_t': r1['t'][2],
            'first_stage_beta': first_stage, 'first_stage_se': r2['se'][2],
            'first_stage_t': r2['t'][2],
            'direct_beta': direct_beta, 'direct_se': r3['se'][2], 'direct_t': r3['t'][2],
            'mediator_beta': med_beta, 'mediator_se': r3['se'][3], 'mediator_t': r3['t'][3],
            'mediation_frac': med_frac, 'indirect': indirect,
            'sobel_t': sobel_t, 'n': r1['n'], 'G': r1['G'],
        })

    if results:
        rdf = pd.DataFrame(results)
        rdf.to_parquet(os.path.join(OUT, 'quality_adjusted_mediation.parquet'), index=False)
        pr(f"\n  Saved: {OUT}/quality_adjusted_mediation.parquet")

        # ── Interpretation ──
        baseline = [r for r in results if 'baseline' in r['mediator'].lower()]
        qa_best = [r for r in results if 'CHL-adjusted' in r['mediator']]

        if baseline and qa_best:
            b_mf = baseline[0]['mediation_frac']
            q_mf = qa_best[0]['mediation_frac']
            pr(f"\n  COMPARISON:")
            pr(f"    Raw hours mediation:       {100*b_mf:.1f}%")
            pr(f"    CHL-adjusted mediation:    {100*q_mf:.1f}%")
            diff = q_mf - b_mf
            if diff > 0.02:
                pr(f"    → Quality adjustment INCREASES mediation by {100*diff:.1f}pp")
                pr(f"    → Displacement matters more than raw hours suggest:")
                pr(f"       fishermen lose quality, not just quantity")
            elif diff < -0.02:
                pr(f"    → Quality adjustment DECREASES mediation by {100*abs(diff):.1f}pp")
                pr(f"    → The raw mediator was slightly overstating displacement")
            else:
                pr(f"    → Quality adjustment makes little difference ({100*diff:+.1f}pp)")
                pr(f"    → Displacement channel is similar regardless of quality weighting")

    return results


# ═══════════════════════════════════════════════════════════════════════
# STEP 4: UPDATED WELFARE DECOMPOSITION
# ═══════════════════════════════════════════════════════════════════════
def updated_welfare(results):
    """Print updated welfare table using quality-adjusted mediation."""
    pr("\n" + "=" * 70)
    pr("STEP 4: UPDATED WELFARE DECOMPOSITION")
    pr("=" * 70)

    TOTAL_REV_LOSS = 3.96e9

    pr(f"\n  {'Specification':<40} {'Med %':>7} {'Displacement':>14} {'Extraction':>14}")
    pr("  " + "-" * 80)

    for r in results:
        mf = max(0, min(1, r['mediation_frac'])) if np.isfinite(r['mediation_frac']) else 0
        disp = TOTAL_REV_LOSS * mf
        ext = TOTAL_REV_LOSS * (1 - mf)
        pr(f"  {r['mediator']:<40} {100*mf:>6.1f}% ${disp/1e9:>12.2f}B ${ext/1e9:>12.2f}B")

    # Summary range
    valid_mf = [r['mediation_frac'] for r in results
                if np.isfinite(r['mediation_frac']) and 0 <= r['mediation_frac'] <= 1]
    if valid_mf:
        lo, hi = min(valid_mf), max(valid_mf)
        pr(f"\n  Mediation range: {100*lo:.1f}% – {100*hi:.1f}%")
        pr(f"  Displacement: ${TOTAL_REV_LOSS*lo/1e9:.2f}B – ${TOTAL_REV_LOSS*hi/1e9:.2f}B")
        pr(f"  Extraction:   ${TOTAL_REV_LOSS*(1-hi)/1e9:.2f}B – ${TOTAL_REV_LOSS*(1-lo)/1e9:.2f}B")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def main():
    t0 = time()

    # Step 1: Build quality-adjusted panel
    qa_panel, cells = build_quality_panel()

    # Step 2: Quality displacement test
    quality_results = test_quality_displacement(qa_panel)

    # Step 3: Quality-adjusted mediation
    mediation_results = run_quality_mediation(qa_panel)

    # Step 4: Updated welfare
    if mediation_results:
        updated_welfare(mediation_results)

    pr(f"\nTotal time: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
