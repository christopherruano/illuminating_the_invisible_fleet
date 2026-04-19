#!/usr/bin/env python3
"""
Weight sensitivity sweep for DFI headline findings.

Tests SAR/S2/VIIRS = {50/30/20 (baseline), 60/20/20, 70/15/15, 80/10/10}

Recomputes DFI at EEZ-month level from pre-computed per-sensor z-score means,
then re-runs the headline regressions from Sections 4-5.

Section 6 (enforcement) uses SAR rate levels, not DFI z-scores, so it is
invariant to weight changes.

Storage-efficient: only prints summary + small output parquet.
"""
import numpy as np
import pandas as pd
import os, sys, gc
from time import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

# ============================================================
# WEIGHT SCHEMES
# ============================================================
# (label, w_sar, w_viirs, w_s2)
SCHEMES = [
    ('50/30/20', 0.5, 0.3, 0.2),
    ('60/20/20', 0.6, 0.2, 0.2),
    ('70/15/15', 0.7, 0.15, 0.15),
    ('80/10/10', 0.8, 0.1, 0.1),
]


# ============================================================
# OLS WITH CLUSTER-ROBUST SE
# ============================================================
def ols_cluster(y, X, clusters):
    """OLS with Cameron-Miller cluster-robust SE."""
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
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G, 'r2': 1 - sse/sst}


def ols_simple(y, X):
    """OLS with homoskedastic SE (for displacement, matching original code)."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    r = yv - Xv @ beta
    sse = r @ r
    s2 = sse / (n - k)
    try:
        cov = s2 * np.linalg.inv(Xv.T @ Xv)
        se = np.sqrt(np.diag(cov))
    except Exception:
        return None
    t = beta / se
    ss = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 't': t, 'se': se, 'n': n, 'r2': 1 - sse/ss if ss > 0 else 0}


# ============================================================
# PART 1: PRICE CHANNEL
# ============================================================
def identify_tier1_eezs(sau):
    """Identify Tier 1 EEZs: EU 27 + NOR, ISL, GBR, USA, CAN, JPN, KOR, AUS, NZL."""
    # EU 27 member states (match partial names for overseas territories)
    eu_stems = [
        'Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Cyprus', 'Czech',
        'Denmark', 'Estonia', 'Finland', 'France', 'Germany', 'Greece',
        'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania', 'Luxembourg',
        'Malta', 'Netherlands', 'Poland', 'Portugal', 'Romania', 'Slovakia',
        'Slovenia', 'Spain', 'Sweden',
    ]
    extra = ['Norway', 'Iceland', 'United Kingdom', 'USA', 'United States',
             'Canada', 'Japan', 'Korea', 'Australia', 'New Zealand']
    all_stems = eu_stems + extra

    def is_tier1(name):
        if pd.isna(name):
            return False
        for stem in all_stems:
            if stem.lower() in name.lower():
                return True
        return False

    return sau['country_name'].apply(is_tier1)


def run_dd(panel, dark_col, outcome_col):
    """
    DD: log(Y) = β₁·DWF + β₂·Dark + β₃·(DWF×Dark) + EEZ_FE + Year_FE
    Returns β₃ results.
    """
    df = panel.dropna(subset=[outcome_col, dark_col, 'is_iuu_target', 'MRGID']).copy()
    if len(df) < 100:
        return None

    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)
    interaction = dwf * dark

    # FWL iterative demeaning (EEZ + year FE)
    for _ in range(5):
        for eid in np.unique(eez):
            m = eez == eid
            y[m] -= y[m].mean()
            dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean()
            interaction[m] -= interaction[m].mean()
        for yv in np.unique(yr):
            m = yr == yv
            y[m] -= y[m].mean()
            dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean()
            interaction[m] -= interaction[m].mean()

    X = np.column_stack([dwf, dark, interaction])
    r = ols_cluster(y, X, eez)
    if r is None:
        return None
    return {
        'beta': r['beta'][2], 't': r['t'][2], 'se': r['se'][2],
        'n': r['n'], 'G': r['G'],
    }


def run_price_sweep():
    """Run price channel DD for each weight scheme."""
    pr("\n" + "="*60)
    pr("PRICE CHANNEL SWEEP")
    pr("="*60)

    # Load V2 panel
    v2 = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    v2 = v2[v2['year'].isin([2017, 2018, 2019])].copy()
    pr(f"V2 panel: {v2.shape}, {v2['eez_id'].nunique()} EEZs")

    # Load SAU
    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    sau_tier1 = identify_tier1_eezs(sau)
    pr(f"SAU: {sau.shape}, Tier 1 obs: {sau_tier1.sum()}, "
       f"Tier 1 EEZs: {sau.loc[sau_tier1, 'MRGID'].nunique()}")

    results = []

    for label, w_sar, w_viirs, w_s2 in SCHEMES:
        pr(f"\n--- {label} ---")

        # Reweight DFI at EEZ-month level
        z_sar = v2['z_sar_mean'].values.astype(float)
        z_viirs = v2['z_viirs_mean'].values.astype(float)
        z_s2 = v2['z_s2_mean'].values.astype(float)

        # Adaptive weighting (match cell-level logic)
        ws = np.where(np.isfinite(z_sar), w_sar, 0.0)
        wv = np.where(np.isfinite(z_viirs), w_viirs, 0.0)
        w2 = np.where(np.isfinite(z_s2), w_s2, 0.0)
        wt = ws + wv + w2
        dfi_new = np.where(
            wt > 0,
            (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
            np.nan
        )

        v2_tmp = v2[['eez_id', 'year']].copy()
        v2_tmp['dfi_new'] = dfi_new

        # Annual aggregation
        annual = v2_tmp.groupby(['eez_id', 'year'])['dfi_new'].mean().reset_index()
        annual.columns = ['eez_id', 'year', 'dfi_sweep']

        # Merge with SAU
        panel = sau.merge(annual, left_on=['MRGID', 'year'],
                          right_on=['eez_id', 'year'], how='left')

        # Compute log outcomes if not present
        for col in ['log_catch', 'log_price', 'log_revenue']:
            if col not in panel.columns:
                src = col.replace('log_', '')
                if src == 'catch':
                    panel['log_catch'] = np.log(panel['catch_tonnes'].clip(lower=1e-6))
                elif src == 'price':
                    panel['log_price'] = np.log(panel['price_usd_per_tonne'].clip(lower=1e-6))
                elif src == 'revenue':
                    panel['log_revenue'] = np.log((panel['catch_tonnes'] * panel['price_usd_per_tonne']).clip(lower=1e-6))

        # Panel A: Tier 1
        panel_t1 = panel[identify_tier1_eezs(panel)].copy()
        # Panel B: Full sample
        panel_full = panel.copy()

        for sample_label, sub in [('Tier 1', panel_t1), ('Full', panel_full)]:
            for outcome, outcome_col in [('Catch', 'log_catch'), ('Price', 'log_price'),
                                          ('Revenue', 'log_revenue')]:
                r = run_dd(sub, 'dfi_sweep', outcome_col)
                if r:
                    pr(f"  {sample_label} {outcome}: β₃={r['beta']:+.3f} "
                       f"t={r['t']:+.2f}{sig(r['t'])} "
                       f"(N={r['n']}, G={r['G']})")
                    results.append({
                        'weights': label, 'sample': sample_label,
                        'outcome': outcome,
                        'beta': r['beta'], 't': r['t'], 'se': r['se'],
                        'n': r['n'], 'G': r['G'],
                    })
                else:
                    pr(f"  {sample_label} {outcome}: FAILED")

    return pd.DataFrame(results)


# ============================================================
# PART 2: DISPLACEMENT (CELL-LEVEL)
# ============================================================
def ym_lag(ym, lag):
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0: yr -= 1; mo += 12
    while mo > 12: yr += 1; mo -= 12
    return yr * 100 + mo


def run_displacement_sweep():
    """
    Stream cell indices, compute cell-level DFI for each weight scheme,
    run simultaneous distributed-lag regression.
    """
    pr("\n" + "="*60)
    pr("DISPLACEMENT SWEEP")
    pr("="*60)

    from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

    AIS_FILE = os.path.join(ROOT, 'ais_cell_month_displacement.parquet')
    INDEX_DIR = os.path.join(ROOT, 'cell_indices_month')

    # Load AIS data
    pr("Loading AIS cell data...")
    t0 = time()
    ais = pd.read_parquet(AIS_FILE)
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # EEZ filter
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id').apply(
        lambda g: g[['i_lat', 'i_lon']].drop_duplicates().shape[0])
    good = set(eez_mos[eez_mos >= 24].index) & set(eez_cls[eez_cls >= 50].index)
    ais = ais[ais['eez_id'].isin(good)].copy()

    # Pre-compute AIS z-scores and diffs
    pr(f"AIS: {len(ais):,} rows, {ais['cell_key'].nunique():,} cells, {len(good)} EEZs")
    cell_ais = {}
    for ck, grp in ais.groupby('cell_key'):
        h = grp['ais_fishing_hours'].values.astype(float)
        fin = np.isfinite(h)
        if fin.sum() < 12:
            continue
        m_h, s_h = h[fin].mean(), h[fin].std(ddof=1)
        if s_h < 1e-10:
            continue
        z = (h - m_h) / s_h
        mo = grp['month'].values.astype(int)
        # Deseasonalize
        for m in range(1, 13):
            mm = mo == m
            if mm.sum() > 0 and np.isfinite(z[mm]).sum() > 0:
                z[mm] -= np.nanmean(z[mm])
        cell_ais[int(ck)] = (grp['yyyymm'].values.astype(int), np.diff(z), mo)

    ais_cells = set(cell_ais.keys())
    ais_cell_arr = np.array(list(ais_cells))
    del ais; gc.collect()
    pr(f"AIS precomputed: {len(cell_ais):,} cells ({time()-t0:.0f}s)")

    # Stream cell indices: store per-cell z-scores (all 3 sensors)
    pr("Streaming cell indices for z-scores...")
    t0 = time()
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    cell_zscores = {}  # cell_key → list of (ym, z_sar, z_viirs, z_s2)

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(good)].copy()
        if len(df) == 0:
            del df
            continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        ck = df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64)
        in_ais = np.isin(ck, ais_cell_arr)
        if in_ais.sum() == 0:
            del df
            continue

        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]
        v = compute_v2_for_month(df_sub)

        for j in range(len(ck_sub)):
            key = int(ck_sub[j])
            if key not in cell_ais:
                continue
            if key not in cell_zscores:
                cell_zscores[key] = []
            cell_zscores[key].append((
                ym,
                float(v['z_sar'][j]),
                float(v['z_viirs'][j]),
                float(v['z_s2'][j]),
            ))

        del df, df_sub, v
        if (i + 1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    pr(f"Z-scores collected: {len(cell_zscores):,} cells ({time()-t0:.0f}s)")

    # Run simultaneous distributed-lag for each weight scheme
    lags = [-2, -1, 0, 1, 2, 3]
    YR_BASE = 2016
    MAX_IDX = (2027 - YR_BASE) * 12
    n_lags = len(lags)
    lags_arr = np.array(lags, dtype=int)

    results = []
    for label, w_sar, w_viirs, w_s2 in SCHEMES:
        pr(f"\n--- Displacement: {label} ---")
        t0 = time()

        accum_y = []
        accum_X = []
        n_cells = 0

        for ck, ais_data in cell_ais.items():
            if ck not in cell_zscores:
                continue
            ym_ais, d_ais_z, mo_ais = ais_data
            records = sorted(cell_zscores[ck], key=lambda r: r[0])
            if len(records) < 6:
                continue

            dfi_yms = np.array([r[0] for r in records], dtype=int)
            z_s = np.array([r[1] for r in records])
            z_v = np.array([r[2] for r in records])
            z_2 = np.array([r[3] for r in records])

            # Compute weighted DFI for this scheme
            ws_arr = np.where(np.isfinite(z_s), w_sar, 0.0)
            wv_arr = np.where(np.isfinite(z_v), w_viirs, 0.0)
            w2_arr = np.where(np.isfinite(z_2), w_s2, 0.0)
            wt_arr = ws_arr + wv_arr + w2_arr
            dfi_vals = np.where(
                wt_arr > 0,
                (ws_arr * np.nan_to_num(z_s) + wv_arr * np.nan_to_num(z_v) + w2_arr * np.nan_to_num(z_2)) / wt_arr,
                np.nan
            )

            fin = np.isfinite(dfi_vals)
            if fin.sum() < 6:
                continue
            thresh = np.nanpercentile(dfi_vals[fin], 50)

            # Build compact surge lookup array
            surge_arr = np.full(MAX_IDX, np.nan)
            for idx_j in range(len(dfi_yms)):
                if fin[idx_j]:
                    ym_i = int(dfi_yms[idx_j])
                    slot = (ym_i // 100 - YR_BASE) * 12 + (ym_i % 100 - 1)
                    if 0 <= slot < MAX_IDX:
                        surge_arr[slot] = float(dfi_vals[idx_j] > thresh)

            T = len(d_ais_z)
            if T < 2:
                continue

            # Vectorized distributed lag
            t_idx = np.arange(1, T)
            yi = d_ais_z[t_idx]
            xa = d_ais_z[t_idx - 1]
            ym_t = ym_ais[t_idx].astype(int)

            yr_col = ym_t[:, None] // 100
            mo_col = ym_t[:, None] % 100 - lags_arr[None, :]
            yr_adj = yr_col + (mo_col - 1) // 12
            mo_adj = ((mo_col - 1) % 12) + 1
            target_idx = ((yr_adj - YR_BASE) * 12 + (mo_adj - 1)).astype(int)

            in_range = (target_idx >= 0) & (target_idx < MAX_IDX)
            surge_matrix = np.full((len(t_idx), n_lags), np.nan)
            mask_all = np.all(in_range, axis=1)
            if mask_all.sum() == 0:
                continue
            rows = np.where(mask_all)[0]
            surge_matrix[rows] = surge_arr[target_idx[rows]]

            valid = (np.isfinite(yi) & np.isfinite(xa) &
                     np.all(np.isfinite(surge_matrix), axis=1))
            n_valid = valid.sum()
            if n_valid < 3:
                continue

            cy = yi[valid].copy()
            cX = np.column_stack([surge_matrix[valid], xa[valid]])
            cy -= cy.mean()
            cX -= cX.mean(axis=0)
            accum_y.append(cy)
            accum_X.append(cX)
            n_cells += 1

        if n_cells < 10:
            pr(f"  Too few cells ({n_cells})")
            continue

        y_all = np.concatenate(accum_y)
        X_all = np.vstack(accum_X)
        pr(f"  OLS: {len(y_all):,} obs, {n_cells:,} cells ({time()-t0:.0f}s)")

        result = ols_simple(y_all, X_all)
        if result is None:
            pr("  OLS failed")
            continue

        for idx_k, lag_k in enumerate(lags):
            lag_label = f"Lead {-lag_k}" if lag_k < 0 else f"Lag {lag_k}" if lag_k > 0 else "Surge"
            b = result['beta'][idx_k]
            t_val = result['t'][idx_k]
            pr(f"  {lag_label}: β={b:+.4f} t={t_val:+.2f}{sig(t_val)}")
            results.append({
                'weights': label, 'horizon': lag_k, 'horizon_label': lag_label,
                'beta': b, 't': t_val, 'se': result['se'][idx_k],
                'n': result['n'], 'n_cells': n_cells,
            })

        # AR(1) coefficient
        ar1_idx = len(lags)
        pr(f"  AR(1): β={result['beta'][ar1_idx]:+.4f} t={result['t'][ar1_idx]:+.2f}")

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    t_start = time()

    # Price channel sweep
    price_results = run_price_sweep()

    # Displacement sweep
    displacement_results = run_displacement_sweep()

    # ---- SUMMARY TABLE ----
    pr("\n" + "="*60)
    pr("SUMMARY: PRICE CHANNEL (β₃ = DWF × DFI interaction)")
    pr("="*60)
    if len(price_results) > 0:
        for sample in ['Tier 1', 'Full']:
            pr(f"\n  {sample} sample:")
            sub = price_results[price_results['sample'] == sample]
            pr(f"  {'Weights':<12} {'Catch β₃':>10} {'t':>8} {'Price β₃':>10} {'t':>8} {'Rev β₃':>10} {'t':>8}")
            pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*10} {'-'*8}")
            for wt in [s[0] for s in SCHEMES]:
                ws = sub[sub['weights'] == wt]
                catch = ws[ws['outcome'] == 'Catch']
                price = ws[ws['outcome'] == 'Price']
                rev = ws[ws['outcome'] == 'Revenue']
                c_b = catch['beta'].values[0] if len(catch) else np.nan
                c_t = catch['t'].values[0] if len(catch) else np.nan
                p_b = price['beta'].values[0] if len(price) else np.nan
                p_t = price['t'].values[0] if len(price) else np.nan
                r_b = rev['beta'].values[0] if len(rev) else np.nan
                r_t = rev['t'].values[0] if len(rev) else np.nan
                pr(f"  {wt:<12} {c_b:>+10.3f} {c_t:>+7.2f}{sig(c_t):<1} "
                   f"{p_b:>+10.3f} {p_t:>+7.2f}{sig(p_t):<1} "
                   f"{r_b:>+10.3f} {r_t:>+7.2f}{sig(r_t):<1}")

    pr("\n" + "="*60)
    pr("SUMMARY: DISPLACEMENT (simultaneous distributed lag, p50)")
    pr("="*60)
    if len(displacement_results) > 0:
        # Show in a compact format: each weight scheme as a row
        horizons = sorted(displacement_results['horizon'].unique())
        pr(f"\n  {'Weights':<12}", end='')
        for h in horizons:
            lab = f"L{-h}" if h < 0 else f"K{h}" if h > 0 else "S"
            pr(f"  {lab:>12}", end='')
        pr()
        pr(f"  {'-'*12}", end='')
        for _ in horizons:
            pr(f"  {'-'*12}", end='')
        pr()
        for wt in [s[0] for s in SCHEMES]:
            ws = displacement_results[displacement_results['weights'] == wt]
            pr(f"  {wt:<12}", end='')
            for h in horizons:
                row = ws[ws['horizon'] == h]
                if len(row):
                    b = row['beta'].values[0]
                    t = row['t'].values[0]
                    pr(f"  {b:>+.4f}{sig(t):>3}{t:>+6.1f}", end='')
                else:
                    pr(f"  {'N/A':>12}", end='')
            pr()

    # Save results
    out_dir = os.path.join(ROOT, 'analysis', 'output')
    os.makedirs(out_dir, exist_ok=True)
    if len(price_results) > 0:
        price_results.to_parquet(os.path.join(out_dir, 'weight_sweep_price.parquet'), index=False)
    if len(displacement_results) > 0:
        displacement_results.to_parquet(os.path.join(out_dir, 'weight_sweep_displacement.parquet'), index=False)

    pr(f"\nTotal time: {time()-t_start:.0f}s")
