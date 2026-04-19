"""
Fast robustness check: displacement with EEZ-level z-scores vs global z-scores.
Uses compute_v2_for_month(z_scope='eez') which already exists in v2_core.
Vectorized regression using pandas merge instead of cell-by-cell Python loops.
"""
import os, sys, gc, warnings
import numpy as np
import pandas as pd
from time import time

warnings.filterwarnings('ignore', category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cell_indices_month')
AIS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ais_cell_month_displacement.parquet')

def pr(*a, **kw): print(*a, **kw, flush=True)


def ym_shift(ym_arr, k):
    """Shift year-month values back by k months (vectorized)."""
    y = ym_arr // 100
    m = ym_arr % 100
    total_months = y * 12 + (m - 1) - k
    return (total_months // 12) * 100 + (total_months % 12) + 1


def main():
    pr("=" * 70)
    pr("ROBUSTNESS: EEZ-level z-scores vs global z-scores (FAST)")
    pr("=" * 70)

    # ---- 1. Load AIS, vectorized z-score + seasonal demeaning ----
    pr("\n1. Loading AIS cell data...")
    t0 = time()
    ais = pd.read_parquet(AIS_FILE)
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # Filter EEZs (>= 24 months, >= 50 cells)
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id')['cell_key'].nunique()
    good = set(eez_mos[eez_mos >= 24].index) & set(eez_cls[eez_cls >= 50].index)
    ais = ais[ais['eez_id'].isin(good)].copy()
    pr(f"  {len(good)} EEZs, {len(ais):,} rows, {ais['cell_key'].nunique():,} cells")

    # Vectorized AIS z-score (within-cell temporal z-score)
    ais = ais.sort_values(['cell_key', 'yyyymm']).reset_index(drop=True)
    grp = ais.groupby('cell_key')['ais_fishing_hours']
    ais['cell_mean'] = grp.transform('mean')
    ais['cell_std'] = grp.transform('std')
    cell_counts = grp.transform('count')
    valid_cell = (cell_counts >= 12) & (ais['cell_std'] > 1e-10)
    ais = ais[valid_cell].copy()
    ais['z'] = (ais['ais_fishing_hours'] - ais['cell_mean']) / ais['cell_std']

    # Seasonal demeaning
    ais['z_month_mean'] = ais.groupby(['cell_key', 'month'])['z'].transform('mean')
    ais['z_deseas'] = ais['z'] - ais['z_month_mean']

    # First-difference (within-cell)
    ais['dz'] = ais.groupby('cell_key')['z_deseas'].diff()
    ais['dz_lag1'] = ais.groupby('cell_key')['dz'].shift(1)

    ais = ais.dropna(subset=['dz', 'dz_lag1']).reset_index(drop=True)
    ais_cells = set(ais['cell_key'].unique())
    pr(f"  AIS prepped: {len(ais_cells):,} cells, {len(ais):,} obs ({time()-t0:.0f}s)")

    ais = ais[['cell_key', 'yyyymm', 'dz', 'dz_lag1']].copy()
    ais['cell_key'] = ais['cell_key'].astype(np.int64)
    ais['yyyymm'] = ais['yyyymm'].astype(np.int32)
    gc.collect()

    # ---- 2. Stream DFI: both global and EEZ z-scores ----
    pr("\n2. Streaming cell indices...")
    t1 = time()
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    ais_cell_arr = np.array(list(ais_cells), dtype=np.int64)

    dfi_records = []

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(good)].copy()
        if len(df) == 0:
            del df; continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        ck = (df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64))
        in_ais = np.isin(ck, ais_cell_arr)
        if in_ais.sum() == 0:
            del df; continue

        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]

        # Use existing function with both z_scope options
        v_global = compute_v2_for_month(df_sub, z_scope='global')
        v_eez = compute_v2_for_month(df_sub, z_scope='eez')

        valid = np.isfinite(v_global['dfi_v2']) | np.isfinite(v_eez['dfi_v2'])
        if valid.sum() > 0:
            batch = pd.DataFrame({
                'cell_key': ck_sub[valid].astype(np.int64),
                'yyyymm': np.int32(ym),
                'dfi_global': v_global['dfi_v2'][valid].astype(np.float32),
                'dfi_eez': v_eez['dfi_v2'][valid].astype(np.float32),
            })
            dfi_records.append(batch)

        del df, df_sub
        if (i + 1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t1:.0f}s)")

    dfi = pd.concat(dfi_records, ignore_index=True)
    del dfi_records; gc.collect()
    pr(f"  DFI: {dfi['cell_key'].nunique():,} cells, {len(dfi):,} obs ({time()-t1:.0f}s)")

    # ---- 3. Within-cell surge thresholds (fast: quantile + merge) ----
    pr("\n3. Computing surge thresholds...")
    t2 = time()

    # Count valid obs per cell — filter out cells with <6 obs
    cell_counts = dfi.groupby('cell_key')['dfi_global'].transform(
        lambda x: x.notna().sum()
    )
    # Faster: use value_counts approach
    valid_counts = dfi.dropna(subset=['dfi_global']).groupby('cell_key').size()
    valid_cells = set(valid_counts[valid_counts >= 6].index)
    dfi['_valid_cell'] = dfi['cell_key'].isin(valid_cells)

    for col in ['dfi_global', 'dfi_eez']:
        # Compute quantiles using pandas (much faster than lambda)
        for pct in [50, 75, 90]:
            q = pct / 100.0
            cell_thresh = dfi.loc[dfi['_valid_cell'], ['cell_key', col]].dropna().groupby('cell_key')[col].quantile(q)
            cell_thresh.name = '_thresh'
            # Merge threshold back
            dfi = dfi.merge(cell_thresh, on='cell_key', how='left')
            dfi[f'surge_{col}_p{pct}'] = np.where(
                dfi['_valid_cell'] & dfi[col].notna() & dfi['_thresh'].notna(),
                (dfi[col] > dfi['_thresh']).astype(np.int8),
                np.int8(-1)
            )
            dfi.drop(columns=['_thresh'], inplace=True)
            pr(f"    {col} p{pct} done")

    dfi.drop(columns=['_valid_cell'], inplace=True)
    pr(f"  Done ({time()-t2:.0f}s)")

    # ---- 4. Regressions ----
    pr("\n4. Running displacement regressions...")
    t3 = time()
    results = []

    surge_cols = [c for c in dfi.columns if c.startswith('surge_')]

    for lag_k in [1, 2, 3]:
        # AIS at time t, DFI at time t-k
        ais_lag = ais.copy()
        ais_lag['ym_lagged'] = ym_shift(ais_lag['yyyymm'].values, lag_k)

        merged = ais_lag.merge(
            dfi[['cell_key', 'yyyymm'] + surge_cols],
            left_on=['cell_key', 'ym_lagged'],
            right_on=['cell_key', 'yyyymm'],
            how='inner',
            suffixes=('', '_dfi')
        )
        merged = merged.dropna(subset=['dz', 'dz_lag1'])

        for variant in ['dfi_global', 'dfi_eez']:
            for pct in [50, 75, 90]:
                sc = f'surge_{variant}_p{pct}'
                valid = merged[sc] >= 0  # exclude cells without threshold
                sub = merged[valid]

                y = sub['dz'].values.astype(np.float64)
                xs = sub[sc].values.astype(np.float64)
                xa = sub['dz_lag1'].values.astype(np.float64)

                if len(y) < 100:
                    continue

                y -= y.mean()
                xs -= xs.mean()
                xa -= xa.mean()

                X = np.column_stack([xs, xa])
                try:
                    beta = np.linalg.lstsq(X, y, rcond=None)[0]
                    resid = y - X @ beta
                    n_obs = len(y)
                    sse = np.sum(resid ** 2)
                    sst = np.sum(y ** 2)
                    r2 = 1 - sse / sst if sst > 0 else 0
                    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * (sse / (n_obs - 2))))
                    t_stat = beta[0] / se[0]

                    results.append({
                        'variant': variant.replace('dfi_', ''),
                        'pct': pct, 'lag': lag_k,
                        'beta': beta[0], 'se': se[0], 't': t_stat,
                        'n': n_obs, 'r2': r2
                    })
                except Exception as e:
                    pr(f"  OLS error: {variant} p{pct} lag{lag_k}: {e}")

        del ais_lag, merged; gc.collect()
        pr(f"  Lag {lag_k} done ({time()-t3:.0f}s)")

    # ---- 5. Print results ----
    pr("\n" + "=" * 80)
    pr("RESULTS")
    pr("=" * 80)
    df_res = pd.DataFrame(results)

    for variant in ['global', 'eez']:
        pr(f"\n{'='*60}")
        pr(f"  {variant.upper()} z-score")
        pr(f"{'='*60}")
        sub = df_res[df_res['variant'] == variant]
        for pct in [50, 75, 90]:
            ps = sub[sub['pct'] == pct]
            if len(ps) == 0: continue
            pr(f"\n  Surge threshold = p{pct}")
            for _, row in ps.iterrows():
                stars = '***' if abs(row['t']) > 3.29 else '**' if abs(row['t']) > 2.58 else '*' if abs(row['t']) > 1.96 else ''
                pr(f"    Lag {row['lag']}: β={row['beta']:+.5f}  SE={row['se']:.5f}  "
                   f"t={row['t']:+.2f}{stars}  n={int(row['n']):,}  R²={row['r2']:.4f}")

    pr("\n\n" + "=" * 80)
    pr("COMPARISON: Global vs EEZ z-score")
    pr("=" * 80)
    pr(f"\n{'Pct':>4} {'Lag':>4} │ {'β_global':>10} {'t_global':>10} │ {'β_eez':>10} {'t_eez':>10} │ {'β ratio':>8}")
    pr(f"{'─'*4} {'─'*4} ┼ {'─'*10} {'─'*10} ┼ {'─'*10} {'─'*10} ┼ {'─'*8}")
    for pct in [50, 75, 90]:
        for lag_k in [1, 2, 3]:
            g = df_res[(df_res['variant'] == 'global') & (df_res['pct'] == pct) & (df_res['lag'] == lag_k)]
            e = df_res[(df_res['variant'] == 'eez') & (df_res['pct'] == pct) & (df_res['lag'] == lag_k)]
            if len(g) > 0 and len(e) > 0:
                bg, be = g.iloc[0]['beta'], e.iloc[0]['beta']
                tg, te = g.iloc[0]['t'], e.iloc[0]['t']
                ratio = be / bg if abs(bg) > 1e-10 else np.nan
                pr(f" p{pct:>2} Lag{lag_k} │ {bg:+.5f}  {tg:+8.2f}  │ {be:+.5f}  {te:+8.2f}  │ {ratio:+.3f}")

    pr(f"\nTotal time: {time()-t0:.0f}s")
    df_res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'eez_zscore_comparison.csv'), index=False)
    pr("Saved: analysis/output/eez_zscore_comparison.csv")


if __name__ == '__main__':
    main()
