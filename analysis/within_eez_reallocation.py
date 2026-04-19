#!/usr/bin/env python3
"""
Within-EEZ Reallocation Test
=============================
When dark fishing surges in some cells of an EEZ, do NON-surge cells in
the same EEZ see AIS INCREASES at lag 2-3?

This closes the displacement loop:
  - Chapter 1 shows: surge → AIS declines in surge cells (displacement)
  - This test: surge → AIS RISES in non-surge cells (reallocation)

Approach:
  1. For each EEZ-month, compute fraction of cells surging (frac_surge)
  2. Among non-surge cells: compute mean ΔAIS_z
  3. Panel regression: ΔAIS_z(non-surge) ~ frac_surge(t-k) + controls

Uses cell_ais_dfi_merged.parquet (5.1M rows, pre-computed with surge
indicators, AIS z-scores, and first differences).
"""
import pandas as pd
import numpy as np
import os, sys, gc
from time import time
import warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MERGED = os.path.join(BASE, 'cell_ais_dfi_merged.parquet')
OUT = os.path.join(BASE, 'analysis', 'output')
os.makedirs(OUT, exist_ok=True)

def pr(*a, **kw): print(*a, **kw, flush=True)

def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''

# ============================================================
# OLS with EEZ-clustered SEs
# ============================================================
def ols_cluster(y, X, cluster_ids):
    """OLS with Cameron-Miller clustered standard errors."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(cluster_ids)
    yv, Xv, cv = y[valid], X[valid], cluster_ids[valid].astype(int)
    n, k = Xv.shape
    if n < k + 5:
        return None
    XtX = Xv.T @ Xv
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (Xv.T @ yv)
    resid = yv - Xv @ beta

    # Cluster-robust variance
    groups = np.unique(cv)
    G = len(groups)
    if G < 3:
        return None
    meat = np.zeros((k, k))
    for g in groups:
        mask = cv == g
        Xg = Xv[mask]
        eg = resid[mask]
        score = Xg.T @ eg  # k x 1
        meat += np.outer(score, score)
    scale = G / (G - 1) * (n - 1) / (n - k)
    V = XtX_inv @ meat @ XtX_inv * scale
    se = np.sqrt(np.diag(V))
    se[se < 1e-15] = np.inf
    t_stat = beta / se

    ss = np.sum((yv - yv.mean())**2)
    sse = resid @ resid
    return {'beta': beta, 'se': se, 't': t_stat, 'n': n, 'G': G,
            'r2': 1 - sse / ss if ss > 0 else 0}


def ols_simple(y, X):
    """OLS with HC1 robust SEs (no clustering)."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 5:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    resid = yv - Xv @ beta
    sse = resid @ resid
    ss = np.sum((yv - yv.mean())**2)
    # HC1
    e2 = resid**2
    try:
        XtX_inv = np.linalg.inv(Xv.T @ Xv)
    except:
        XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    meat = (Xv * e2[:, None]).T @ Xv
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(V))
    se[se < 1e-15] = np.inf
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n,
            'r2': 1 - sse / ss if ss > 0 else 0}


def ym_lag(ym, lag):
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0:
        yr -= 1
        mo += 12
    return yr * 100 + mo


# ============================================================
# MAIN
# ============================================================
def main():
    t0 = time()
    pr("=" * 70)
    pr("WITHIN-EEZ REALLOCATION TEST")
    pr("=" * 70)

    # --------------------------------------------------------
    # 1. Load merged cell data
    # --------------------------------------------------------
    pr("\n1. Loading cell_ais_dfi_merged.parquet...")
    df = pd.read_parquet(MERGED)
    pr(f"   {len(df):,} rows, {df['eez_id'].nunique()} EEZs, "
       f"{df.columns.tolist()[:10]}...")

    # Ensure yyyymm is int
    if df['yyyymm'].dtype == object:
        df['yyyymm'] = df['yyyymm'].astype(int)

    # --------------------------------------------------------
    # 2. Compute EEZ-month surge intensity
    # --------------------------------------------------------
    pr("\n2. Computing EEZ-month surge intensity...")
    # For each EEZ-month: fraction of cells surging, number of cells
    eez_mo = df.groupby(['eez_id', 'yyyymm']).agg(
        n_cells=('surge', 'count'),
        n_surge=('surge', lambda x: (x == 1).sum()),
        mean_d_ais_z=('d_ais_z', 'mean'),  # overall EEZ mean change
    ).reset_index()
    eez_mo['frac_surge'] = eez_mo['n_surge'] / eez_mo['n_cells']
    pr(f"   EEZ-months: {len(eez_mo):,}")
    pr(f"   Mean frac_surge: {eez_mo['frac_surge'].mean():.3f}")

    # --------------------------------------------------------
    # 3. For non-surge cells: compute ΔAIS_z aggregated by EEZ-month
    # --------------------------------------------------------
    pr("\n3. Computing non-surge cell ΔAIS_z by EEZ-month...")
    non_surge = df[df['surge'] == 0].copy()
    pr(f"   Non-surge rows: {len(non_surge):,} ({len(non_surge)/len(df)*100:.1f}%)")

    ns_eez_mo = non_surge.groupby(['eez_id', 'yyyymm']).agg(
        d_ais_z_nonsurge=('d_ais_z', 'mean'),
        n_nonsurge=('d_ais_z', 'count'),
    ).reset_index()

    # Also compute for surge cells (for comparison)
    surge_cells = df[df['surge'] == 1].copy()
    s_eez_mo = surge_cells.groupby(['eez_id', 'yyyymm']).agg(
        d_ais_z_surge=('d_ais_z', 'mean'),
        n_surge_cells=('d_ais_z', 'count'),
    ).reset_index()

    del non_surge, surge_cells
    gc.collect()

    # --------------------------------------------------------
    # 4. Build panel with lags
    # --------------------------------------------------------
    pr("\n4. Building panel with lagged surge intensity...")
    panel = ns_eez_mo.merge(eez_mo[['eez_id', 'yyyymm', 'frac_surge', 'n_cells']],
                            on=['eez_id', 'yyyymm'], how='inner')
    panel = panel.merge(s_eez_mo, on=['eez_id', 'yyyymm'], how='left')

    # Add lagged frac_surge and lagged non-surge ΔAIS_z
    panel = panel.sort_values(['eez_id', 'yyyymm'])
    for lag_k in range(1, 7):
        panel[f'frac_surge_lag{lag_k}'] = panel.groupby('eez_id').apply(
            lambda g: g.set_index('yyyymm')['frac_surge'].shift(lag_k)
        ).reset_index(level=0, drop=True).values

    # Lagged outcome for autoregression control
    panel['d_ais_z_nonsurge_lag1'] = panel.groupby('eez_id').apply(
        lambda g: g.set_index('yyyymm')['d_ais_z_nonsurge'].shift(1)
    ).reset_index(level=0, drop=True).values

    pr(f"   Panel: {len(panel):,} rows, {panel['eez_id'].nunique()} EEZs")

    # --------------------------------------------------------
    # 5. EEZ-level regressions: frac_surge(t-k) → ΔAIS_z(non-surge, t)
    # --------------------------------------------------------
    pr("\n5. EEZ-level panel regressions")
    pr("=" * 70)
    pr(f"{'Lag':>4} {'β(frac_surge)':>14} {'SE':>8} {'t(cl)':>8} {'sig':>4} {'n':>6} {'G':>4}")
    pr("-" * 70)

    results_eez = []
    for lag_k in range(0, 7):
        col = f'frac_surge_lag{lag_k}' if lag_k > 0 else 'frac_surge'
        y = panel['d_ais_z_nonsurge'].values.astype(float)
        xs = panel[col].values.astype(float) if col in panel.columns else panel['frac_surge'].values.astype(float)
        xa = panel['d_ais_z_nonsurge_lag1'].values.astype(float)
        cl = panel['eez_id'].values.astype(float)

        X = np.column_stack([xs, xa, np.ones(len(y))])
        res = ols_cluster(y, X, cl)
        if res:
            b, s, t = res['beta'][0], res['se'][0], res['t'][0]
            results_eez.append({
                'lag': lag_k, 'beta': b, 'se': s, 't_cl': t,
                'n': res['n'], 'G': res['G'], 'r2': res['r2'],
                'level': 'eez_panel'
            })
            pr(f"{lag_k:>4} {b:>14.5f} {s:>8.5f} {t:>8.2f} {sig(t):>4} {res['n']:>6} {res['G']:>4}")
        else:
            pr(f"{lag_k:>4}   INSUFFICIENT DATA")

    pr("\nPrediction: POSITIVE β at lags 2-3 = fishermen reallocate to non-surge cells")
    pr("          NEGATIVE β at lag 0 would be puzzling (should be positive if fish move there)")

    # --------------------------------------------------------
    # 6. Cell-level regression: frac_surge(t-k) → ΔAIS_z per non-surge cell
    # --------------------------------------------------------
    pr("\n\n6. Cell-level regressions (non-surge cells only)")
    pr("=" * 70)

    # Merge EEZ-level frac_surge back to cell data
    pr("   Merging EEZ surge fraction to cell data...")
    cell_ns = df[df['surge'] == 0][['eez_id', 'yyyymm', 'i_lat', 'i_lon',
                                      'd_ais_z', 'd_ais_z_lag1']].copy()

    # Build frac_surge at EEZ-month level
    frac = eez_mo[['eez_id', 'yyyymm', 'frac_surge']].copy()

    # Merge contemporaneous and lagged
    cell_ns = cell_ns.merge(frac.rename(columns={'frac_surge': 'frac_surge_t0'}),
                            on=['eez_id', 'yyyymm'], how='left')

    # For lagged: build a mapping from (eez_id, yyyymm) to frac_surge
    frac_dict = dict(zip(zip(frac['eez_id'], frac['yyyymm']), frac['frac_surge']))

    for lag_k in [1, 2, 3, 4, 5]:
        lag_vals = []
        for _, row in cell_ns[['eez_id', 'yyyymm']].iterrows():
            key = (row['eez_id'], ym_lag(int(row['yyyymm']), lag_k))
            lag_vals.append(frac_dict.get(key, np.nan))
        cell_ns[f'frac_surge_lag{lag_k}'] = lag_vals
        pr(f"   Lag {lag_k} merged ({len(cell_ns):,} rows)")

    pr(f"\n{'Lag':>4} {'β(frac_surge)':>14} {'SE(HC1)':>10} {'t(HC1)':>8} {'sig':>4} "
       f"{'β(cl)':>14} {'t(cl)':>8} {'sig':>4} {'n':>8} {'G':>4}")
    pr("-" * 100)

    results_cell = []
    for lag_k in range(0, 6):
        col = f'frac_surge_lag{lag_k}' if lag_k > 0 else 'frac_surge_t0'
        y = cell_ns['d_ais_z'].values.astype(float)
        xs = cell_ns[col].values.astype(float)
        xa = cell_ns['d_ais_z_lag1'].values.astype(float)
        cl = cell_ns['eez_id'].values.astype(float)

        X = np.column_stack([xs, xa, np.ones(len(y))])

        # HC1
        res_hc = ols_simple(y, X)
        # Clustered
        res_cl = ols_cluster(y, X, cl)

        if res_hc and res_cl:
            bh, sh, th = res_hc['beta'][0], res_hc['se'][0], res_hc['t'][0]
            bc, sc, tc = res_cl['beta'][0], res_cl['se'][0], res_cl['t'][0]
            results_cell.append({
                'lag': lag_k, 'beta': bc, 'se_hc1': sh, 't_hc1': th,
                'se_cl': sc, 't_cl': tc, 'n': res_cl['n'], 'G': res_cl['G'],
                'level': 'cell'
            })
            pr(f"{lag_k:>4} {bh:>14.5f} {sh:>10.5f} {th:>8.2f} {sig(th):>4} "
               f"{bc:>14.5f} {tc:>8.2f} {sig(tc):>4} {res_cl['n']:>8} {res_cl['G']:>4}")

    # --------------------------------------------------------
    # 7. Dose-response: split EEZs by surge intensity
    # --------------------------------------------------------
    pr("\n\n7. Dose-response: low vs. medium vs. high surge EEZs")
    pr("=" * 70)

    # Average frac_surge per EEZ
    eez_avg = eez_mo.groupby('eez_id')['frac_surge'].mean()
    terciles = eez_avg.quantile([0.33, 0.67])
    low_eezs = set(eez_avg[eez_avg <= terciles.iloc[0]].index)
    mid_eezs = set(eez_avg[(eez_avg > terciles.iloc[0]) & (eez_avg <= terciles.iloc[1])].index)
    hi_eezs = set(eez_avg[eez_avg > terciles.iloc[1]].index)

    pr(f"   Low surge: {len(low_eezs)} EEZs (avg frac_surge ≤ {terciles.iloc[0]:.3f})")
    pr(f"   Mid surge: {len(mid_eezs)} EEZs")
    pr(f"   High surge: {len(hi_eezs)} EEZs (avg frac_surge > {terciles.iloc[1]:.3f})")

    for label, eez_set in [('Low', low_eezs), ('Mid', mid_eezs), ('High', hi_eezs)]:
        sub = panel[panel['eez_id'].isin(eez_set)]
        if len(sub) < 50:
            pr(f"   {label}: insufficient data")
            continue

        # Lag 2 only
        y = sub['d_ais_z_nonsurge'].values.astype(float)
        xs = sub['frac_surge_lag2'].values.astype(float)
        xa = sub['d_ais_z_nonsurge_lag1'].values.astype(float)
        cl = sub['eez_id'].values.astype(float)
        X = np.column_stack([xs, xa, np.ones(len(y))])
        res = ols_cluster(y, X, cl)
        if res:
            pr(f"   {label:>4}: β(lag2) = {res['beta'][0]:+.5f}, "
               f"t(cl) = {res['t'][0]:+.2f}{sig(res['t'][0])}, "
               f"n={res['n']}, G={res['G']}")

    # --------------------------------------------------------
    # 8. Cross-check: surge cells should DECLINE at same lags
    # --------------------------------------------------------
    pr("\n\n8. Cross-check: surge cells ΔAIS_z (should be NEGATIVE)")
    pr("=" * 70)

    # Build panel for surge cells
    s_panel = s_eez_mo.merge(eez_mo[['eez_id', 'yyyymm', 'frac_surge']],
                              on=['eez_id', 'yyyymm'], how='inner')
    s_panel = s_panel.sort_values(['eez_id', 'yyyymm'])
    for lag_k in range(1, 7):
        s_panel[f'frac_surge_lag{lag_k}'] = s_panel.groupby('eez_id').apply(
            lambda g: g.set_index('yyyymm')['frac_surge'].shift(lag_k)
        ).reset_index(level=0, drop=True).values

    s_panel['d_ais_z_surge_lag1'] = s_panel.groupby('eez_id').apply(
        lambda g: g.set_index('yyyymm')['d_ais_z_surge'].shift(1)
    ).reset_index(level=0, drop=True).values

    pr(f"{'Lag':>4} {'β(surge cells)':>14} {'t(cl)':>8} {'sig':>4}   "
       f"{'β(non-surge)':>14} {'t(cl)':>8} {'sig':>4}   {'Δ(non-surge - surge)':>20}")
    pr("-" * 90)

    for lag_k in range(0, 7):
        col = f'frac_surge_lag{lag_k}' if lag_k > 0 else 'frac_surge'

        # Surge cells
        y_s = s_panel['d_ais_z_surge'].values.astype(float)
        xs_s = s_panel[col].values.astype(float)
        xa_s = s_panel['d_ais_z_surge_lag1'].values.astype(float)
        cl_s = s_panel['eez_id'].values.astype(float)
        X_s = np.column_stack([xs_s, xa_s, np.ones(len(y_s))])
        res_s = ols_cluster(y_s, X_s, cl_s)

        # Non-surge cells (from results_eez)
        r_ns = next((r for r in results_eez if r['lag'] == lag_k), None)

        if res_s and r_ns:
            bs, ts = res_s['beta'][0], res_s['t'][0]
            bn, tn = r_ns['beta'], r_ns['t_cl']
            diff = bn - bs
            pr(f"{lag_k:>4} {bs:>14.5f} {ts:>8.2f} {sig(ts):>4}   "
               f"{bn:>14.5f} {tn:>8.2f} {sig(tn):>4}   {diff:>20.5f}")

    # --------------------------------------------------------
    # 9. Within-EEZ distance: near vs. far from surge
    # --------------------------------------------------------
    pr("\n\n9. Distance effect: non-surge cells NEAR vs. FAR from surge cells")
    pr("=" * 70)

    # For each non-surge cell-month, compute distance to nearest surge cell
    pr("   Computing cell distances to surge cells (this may take a moment)...")

    # Work at EEZ-month level: for each EEZ-month, find surge cell centroids
    # Then for each non-surge cell, compute distance to nearest surge cell
    # Partition into "adjacent" (within 0.3°, ~30km) and "far" (>0.3°)

    # Use cell_key approach: surge cells per EEZ-month
    surge_locs = df[df['surge'] == 1].groupby(['eez_id', 'yyyymm']).apply(
        lambda g: set(zip(g['i_lat'].values, g['i_lon'].values))
    ).to_dict()

    # Sample a subset for speed: 50 EEZs with most data
    eez_counts = df.groupby('eez_id').size().nlargest(50).index
    pr(f"   Sampling {len(eez_counts)} largest EEZs for distance analysis...")

    near_accum = {'y': [], 'x_lag2': [], 'xa': [], 'cl': []}
    far_accum = {'y': [], 'x_lag2': [], 'xa': [], 'cl': []}

    for eez in eez_counts:
        eez_df = df[(df['eez_id'] == eez) & (df['surge'] == 0)].copy()
        if len(eez_df) < 20:
            continue

        for ym in eez_df['yyyymm'].unique():
            ym_int = int(ym)
            lag2_ym = ym_lag(ym_int, 2)
            surge_key = (eez, lag2_ym)
            if surge_key not in surge_locs:
                continue
            slocs = surge_locs[surge_key]
            if len(slocs) == 0:
                continue

            # Non-surge cells in this EEZ-month
            month_df = eez_df[eez_df['yyyymm'] == ym]

            # Compute min distance to any surge cell
            s_lats = np.array([s[0] for s in slocs])
            s_lons = np.array([s[1] for s in slocs])

            for _, row in month_df.iterrows():
                c_lat, c_lon = row['i_lat'], row['i_lon']
                # Chebyshev distance in grid units (each unit = 0.1°)
                dists = np.maximum(np.abs(s_lats - c_lat), np.abs(s_lons - c_lon))
                min_dist = dists.min()

                yi = row['d_ais_z']
                xa = row['d_ais_z_lag1']
                # Use frac_surge from lag2
                fs = frac_dict.get((eez, lag2_ym), np.nan)

                if not (np.isfinite(yi) and np.isfinite(xa) and np.isfinite(fs)):
                    continue

                if min_dist <= 3:  # within 0.3° (~30km)
                    near_accum['y'].append(yi)
                    near_accum['x_lag2'].append(fs)
                    near_accum['xa'].append(xa)
                    near_accum['cl'].append(eez)
                else:
                    far_accum['y'].append(yi)
                    far_accum['x_lag2'].append(fs)
                    far_accum['xa'].append(xa)
                    far_accum['cl'].append(eez)

    for label, accum in [('Near (≤0.3°)', near_accum), ('Far (>0.3°)', far_accum)]:
        if len(accum['y']) < 100:
            pr(f"   {label}: insufficient data ({len(accum['y'])} rows)")
            continue
        y = np.array(accum['y'])
        X = np.column_stack([accum['x_lag2'], accum['xa'], np.ones(len(y))])
        cl = np.array(accum['cl'], dtype=float)
        res = ols_cluster(y, X, cl)
        if res:
            pr(f"   {label}: β(frac_surge_lag2) = {res['beta'][0]:+.5f}, "
               f"t(cl) = {res['t'][0]:+.2f}{sig(res['t'][0])}, "
               f"n={res['n']}, G={res['G']}")

    # --------------------------------------------------------
    # 10. Save results
    # --------------------------------------------------------
    pr("\n\n10. Saving results...")
    all_results = results_eez + results_cell
    out_df = pd.DataFrame(all_results)
    out_path = os.path.join(OUT, 'within_eez_reallocation.parquet')
    out_df.to_parquet(out_path, index=False)
    pr(f"   Saved: {out_path}")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------
    pr("\n" + "=" * 70)
    pr("SUMMARY")
    pr("=" * 70)
    pr("\nKey finding:")
    pr("  If β(frac_surge_lag2) > 0 for non-surge cells → fishermen")
    pr("  reallocate WITHIN the EEZ (move from intrusion zone to non-intrusion zone)")
    pr("\n  If β(frac_surge_lag2) ≈ 0 → fishermen EXIT the EEZ entirely")
    pr("  (or stop fishing altogether)")
    pr(f"\nTotal time: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
