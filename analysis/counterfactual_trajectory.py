#!/usr/bin/env python3
"""
Counterfactual trajectory test for displacement.

Question: When legal fishing effort is elevated (AIS above cell median),
what happens next if a dark surge arrives vs. if no surge arrives?

If displacement is real: only the surge group should show a sharp AIS decline.
If a common hotspot shock drives both: both groups should decline comparably.

Outputs:
  - figures/counterfactual_trajectory.png
  - analysis/output/counterfactual_trajectory.parquet
"""

import pandas as pd
import numpy as np
import os, sys, gc
from time import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

def pr(*a, **kw): print(*a, **kw, flush=True)

INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cell_indices_month')
AIS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ais_cell_month_displacement.parquet')
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'index_redux', 'figures')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

YR_BASE = 2016
MAX_IDX = (2027 - YR_BASE) * 12  # 132 slots


def ym_to_idx(ym):
    return (ym // 100 - YR_BASE) * 12 + (ym % 100 - 1)


def idx_to_ym(idx):
    yr = YR_BASE + idx // 12
    mo = idx % 12 + 1
    return yr * 100 + mo


def load_data(min_months=24, min_cells=50):
    """Load AIS + DFI cell data. Mirrors displacement.py loading."""
    pr("Loading AIS cell data...")
    ais = pd.read_parquet(AIS_FILE)
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # Filter EEZs
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id').apply(lambda g: g[['i_lat','i_lon']].drop_duplicates().shape[0])
    good = set(eez_mos[eez_mos >= min_months].index) & set(eez_cls[eez_cls >= min_cells].index)
    ais = ais[ais['eez_id'].isin(good)].copy()
    pr(f"Using {len(good)} EEZs")

    # Compute per-cell AIS z-scores (deseasonalized)
    pr("Computing AIS z-scores...")
    ais = ais.sort_values(['cell_key', 'yyyymm'])
    cell_ais = {}
    for ck, grp in ais.groupby('cell_key'):
        h = grp['ais_fishing_hours'].values.astype(float)
        fin = np.isfinite(h)
        if fin.sum() < 12: continue
        m_h, s_h = h[fin].mean(), h[fin].std(ddof=1)
        if s_h < 1e-10: continue
        z = (h - m_h) / s_h
        mo = grp['month'].values.astype(int)
        # Deseasonalize: subtract calendar-month mean
        for m in range(1, 13):
            mm = mo == m
            if mm.sum() > 0 and np.isfinite(z[mm]).sum() > 0:
                z[mm] -= np.nanmean(z[mm])
        cell_ais[int(ck)] = {
            'ym': grp['yyyymm'].values.astype(int),
            'z': z,
            'mo': mo,
            'eez': int(grp['eez_id'].iloc[0]),
        }

    ais_eez_set = good
    ais_cells = set(cell_ais.keys())
    del ais; gc.collect()
    pr(f"AIS: {len(cell_ais):,} cells")

    # Stream DFI
    pr("Streaming cell indices for DFI...")
    t0 = time()
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    ais_cell_arr = np.array(list(ais_cells))
    cell_dfi = {}

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(ais_eez_set)].copy()
        if len(df) == 0: del df; continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        ck = (df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64))
        in_ais = np.isin(ck, ais_cell_arr)
        if in_ais.sum() == 0: del df; continue

        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]
        v = compute_v2_for_month(df_sub)

        for j in range(len(ck_sub)):
            key = int(ck_sub[j])
            if key not in cell_ais: continue
            if key not in cell_dfi: cell_dfi[key] = []
            cell_dfi[key].append((ym, float(v['dfi_v2'][j])))

        del df, df_sub
        if (i+1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    pr(f"DFI: {len(cell_dfi):,} cells ({time()-t0:.0f}s)")
    return cell_ais, cell_dfi


def build_counterfactual(cell_ais, cell_dfi, pct=50, horizons=range(-2, 5)):
    """
    For each cell-month where AIS_z(t-1) > cell median AIS_z:
      - Group A (surge): DFI(t) > cell's DFI p50 threshold
      - Group B (no surge): DFI(t) <= threshold
    Track AIS_z at horizons relative to t.

    Returns DataFrame with columns: horizon, group, mean_ais_z, se, n
    """
    pr(f"Building counterfactual trajectories (surge threshold: p{pct})...")
    t0 = time()

    horizons = list(horizons)
    # Accumulate: for each (group, horizon), collect AIS_z values
    surge_vals = {h: [] for h in horizons}
    nosurge_vals = {h: [] for h in horizons}
    n_cells_used = 0

    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi: continue
        ym_ais = ais_data['ym']
        z_ais = ais_data['z']
        T = len(ym_ais)
        if T < 12: continue

        # Build AIS lookup: ym → z
        ais_lookup = np.full(MAX_IDX, np.nan)
        for i in range(T):
            idx = ym_to_idx(int(ym_ais[i]))
            if 0 <= idx < MAX_IDX:
                ais_lookup[idx] = z_ais[i]

        # Cell's AIS median (for "buildup" definition)
        fin_z = z_ais[np.isfinite(z_ais)]
        if len(fin_z) < 6: continue
        ais_median = np.median(fin_z)

        # Build DFI lookup and surge threshold
        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        dfi_yms = np.array([r[0] for r in records], dtype=int)
        dfi_vals = np.array([r[1] for r in records])
        fin_dfi = np.isfinite(dfi_vals)
        if fin_dfi.sum() < 6: continue
        dfi_thresh = np.nanpercentile(dfi_vals[fin_dfi], pct)

        dfi_lookup = np.full(MAX_IDX, np.nan)
        for i in range(len(dfi_yms)):
            if fin_dfi[i]:
                idx = ym_to_idx(int(dfi_yms[i]))
                if 0 <= idx < MAX_IDX:
                    dfi_lookup[idx] = dfi_vals[i]

        # Scan months: find t where AIS_z(t-1) > median AND DFI(t) is observed
        contributed = False
        for t_idx_abs in range(13, MAX_IDX - max(horizons)):
            ais_prev = ais_lookup[t_idx_abs - 1]
            dfi_now = dfi_lookup[t_idx_abs]

            if not (np.isfinite(ais_prev) and np.isfinite(dfi_now)):
                continue
            if ais_prev <= ais_median:
                continue

            # Check all horizons are observable
            all_ok = True
            hz_vals = {}
            for h in horizons:
                target = t_idx_abs + h
                if target < 0 or target >= MAX_IDX:
                    all_ok = False; break
                av = ais_lookup[target]
                if not np.isfinite(av):
                    all_ok = False; break
                hz_vals[h] = av
            if not all_ok:
                continue

            is_surge = dfi_now > dfi_thresh
            target_dict = surge_vals if is_surge else nosurge_vals
            for h in horizons:
                target_dict[h].append(hz_vals[h])
            contributed = True

        if contributed:
            n_cells_used += 1
            if n_cells_used % 20000 == 0:
                pr(f"  {n_cells_used:,} cells ({time()-t0:.0f}s)")

    pr(f"Done: {n_cells_used:,} cells contributed")
    pr(f"  Surge events: {len(surge_vals[0]):,}")
    pr(f"  No-surge events: {len(nosurge_vals[0]):,}")

    # Compute means and SEs
    rows = []
    for h in horizons:
        for group, vals in [('Dark surge arrives', surge_vals), ('No dark surge', nosurge_vals)]:
            arr = np.array(vals[h])
            rows.append({
                'horizon': h,
                'group': group,
                'mean_ais_z': np.mean(arr),
                'se': np.std(arr, ddof=1) / np.sqrt(len(arr)),
                'n': len(arr),
            })

    return pd.DataFrame(rows)


def plot_trajectory(df, outpath):
    """Plot the counterfactual trajectories."""
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {'Dark surge arrives': '#d62728', 'No dark surge': '#2ca02c'}
    markers = {'Dark surge arrives': 'o', 'No dark surge': 's'}

    for group in ['Dark surge arrives', 'No dark surge']:
        sub = df[df['group'] == group].sort_values('horizon')
        h = sub['horizon'].values
        m = sub['mean_ais_z'].values
        se = sub['se'].values

        ax.plot(h, m, marker=markers[group], color=colors[group],
                label=group, linewidth=2, markersize=7, zorder=3)
        ax.fill_between(h, m - 1.96*se, m + 1.96*se,
                        color=colors[group], alpha=0.15, zorder=2)

    ax.axvline(0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(0, color='gray', linestyle='-', alpha=0.3, linewidth=0.5)

    # Annotate event month
    ax.annotate('Event month (t=0)', xy=(0, ax.get_ylim()[0]),
                xytext=(0.3, ax.get_ylim()[0] + 0.02),
                fontsize=9, color='gray', style='italic')

    ax.set_xlabel('Months relative to event (t=0)', fontsize=11)
    ax.set_ylabel('Mean AIS z-score (deseasonalized)', fontsize=11)
    ax.set_title('Legal fishing trajectories conditional on AIS buildup at t\u22121\n'
                 'Split by whether a dark fishing surge arrives at t=0',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='best', framealpha=0.9, fontsize=10)
    ax.set_xticks(df['horizon'].unique())

    # Add sample sizes
    surge_n = df.loc[(df['group']=='Dark surge arrives') & (df['horizon']==0), 'n'].iloc[0]
    nosurge_n = df.loc[(df['group']=='No dark surge') & (df['horizon']==0), 'n'].iloc[0]
    ax.text(0.02, 0.02, f'Surge: n={surge_n:,}  |  No surge: n={nosurge_n:,}',
            transform=ax.transAxes, fontsize=9, color='gray')

    plt.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"Saved: {outpath}")


def compute_diff_at_horizons(df):
    """Compute the difference (surge - no surge) at each horizon with t-test."""
    rows = []
    for h in df['horizon'].unique():
        s = df[(df['group']=='Dark surge arrives') & (df['horizon']==h)].iloc[0]
        ns = df[(df['group']=='No dark surge') & (df['horizon']==h)].iloc[0]
        diff = s['mean_ais_z'] - ns['mean_ais_z']
        se_diff = np.sqrt(s['se']**2 + ns['se']**2)
        t_stat = diff / se_diff if se_diff > 0 else 0
        rows.append({
            'horizon': h,
            'diff_surge_minus_nosurge': diff,
            'se_diff': se_diff,
            't': t_stat,
        })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    cell_ais, cell_dfi = load_data()

    # Main specification: p50 surge threshold, horizons -2 to +4
    df = build_counterfactual(cell_ais, cell_dfi, pct=50, horizons=range(-2, 5))

    # Save
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_parquet(os.path.join(OUT_DIR, 'counterfactual_trajectory.parquet'), index=False)
    pr("\nTrajectory means:")
    for _, row in df.iterrows():
        pr(f"  h={row['horizon']:+d}  {row['group']:25s}  "
           f"mean={row['mean_ais_z']:+.4f}  se={row['se']:.4f}  n={row['n']:,}")

    # Difference test
    diffs = compute_diff_at_horizons(df)
    pr("\nDifference (surge - no surge):")
    for _, row in diffs.iterrows():
        sig = '***' if abs(row['t']) > 3.29 else '**' if abs(row['t']) > 2.58 else '*' if abs(row['t']) > 1.96 else ''
        pr(f"  h={int(row['horizon']):+d}  diff={row['diff_surge_minus_nosurge']:+.4f}  "
           f"t={row['t']:+.2f}{sig}")

    # Plot
    plot_trajectory(df, os.path.join(FIG_DIR, 'counterfactual_trajectory.png'))

    pr("\nDone.")
