#!/usr/bin/env python3
"""
Re-run all Section 4 results that currently use 33-EEZ sample on the
full 191+ EEZ panel. Compare spatial profile, conservation test, and
CHL targeting statistics.

Uses scipy cKDTree with Chebyshev (p=inf) metric for fast distance computation.
"""
import numpy as np
import pandas as pd
import os, sys, gc
from time import time
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'analysis', 'output', 'cell_panel_v2_cache.npz')
CHL_DIR = os.path.join(ROOT, 'chl_monthly_grid')

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12: yr += 1; mo -= 12
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


def main():
    t0 = time()

    # ── 1. Build cell coordinate mapping ─────────────────────────────
    pr("Loading AIS data for coordinate mapping...")
    ais = pd.read_parquet(
        os.path.join(ROOT, 'ais_cell_month_displacement.parquet'),
        columns=['i_lat', 'i_lon']
    )
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)
    coord_df = ais.groupby('cell_key')[['i_lat', 'i_lon']].first()
    coord_ilat = coord_df['i_lat'].to_dict()
    coord_ilon = coord_df['i_lon'].to_dict()
    del ais, coord_df; gc.collect()
    pr(f"  Coordinate map: {len(coord_ilat):,} cells ({time()-t0:.0f}s)")

    # ── 2. Load cached panel ─────────────────────────────────────────
    pr("Loading cached panel...")
    d = np.load(CACHE, allow_pickle=False)
    cell_id = d['cell_id']
    eez_id = d['eez_id']
    yyyymm = d['yyyymm']
    y = d['y']
    v2_50 = d['v2_50']   # (N, 6)

    N = len(y)
    pr(f"  Panel: {N:,} obs, {len(np.unique(cell_id)):,} cells, "
       f"{len(np.unique(eez_id))} EEZs")

    surge_mask = v2_50[:, 2] > 0
    pr(f"  Surge obs: {surge_mask.sum():,} / {N:,}")

    # ── 3. Build cell arrays ─────────────────────────────────────────
    pr("Building cell arrays...")
    t1 = time()

    unique_cells = np.unique(cell_id)
    n_uc = len(unique_cells)
    cell_ilat_arr = np.array([coord_ilat.get(int(c), np.nan) for c in unique_cells], dtype=np.float32)
    cell_ilon_arr = np.array([coord_ilon.get(int(c), np.nan) for c in unique_cells], dtype=np.float32)
    cell_to_idx = {}
    for i, c in enumerate(unique_cells):
        cell_to_idx[int(c)] = i

    # Cell → EEZ
    cell_eez_arr = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_to_idx[int(cell_id[i])]
        if cell_eez_arr[ci] == -1:
            cell_eez_arr[ci] = int(eez_id[i])

    # Dense y matrix: (n_cells, n_months)
    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)

    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_to_idx[int(cell_id[i])]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None:
            y_matrix[ci, yi] = y[i]

    del y, d; gc.collect()
    pr(f"  Built in {time()-t1:.0f}s")

    # ── 4. Identify surges ───────────────────────────────────────────
    pr("Grouping surge events...")
    # Build (eez, ym) → set of cell indices that surged
    surge_by_eez_ym = {}
    for i in range(N):
        if v2_50[i, 2] > 0:
            ci = cell_to_idx[int(cell_id[i])]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym:
                surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)

    del v2_50, surge_mask, cell_id, eez_id, yyyymm; gc.collect()

    # Convert to arrays
    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))

    n_eez_yms = len(surge_by_eez_ym)
    pr(f"  {n_eez_yms:,} EEZ-months with surges")

    # EEZ → cell indices
    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez_arr[ci])
        if eid < 0:
            continue
        if eid not in eez_cell_indices:
            eez_cell_indices[eid] = []
        eez_cell_indices[eid].append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    # Pre-build KDTree per EEZ (reused across months)
    pr("Building per-EEZ KDTrees...")
    eez_trees = {}
    eez_coords = {}
    for eid, ci_arr in eez_cell_indices.items():
        lats = cell_ilat_arr[ci_arr]
        lons = cell_ilon_arr[ci_arr]
        valid = np.isfinite(lats) & np.isfinite(lons)
        if valid.sum() < 2:
            continue
        coords = np.column_stack([lats[valid], lons[valid]])
        eez_trees[eid] = (ci_arr[valid], coords)
    pr(f"  {len(eez_trees)} EEZs with valid trees")

    # ── 5. Spatial profile ───────────────────────────────────────────
    pr("\n" + "=" * 70)
    pr("SPATIAL DISPLACEMENT PROFILE (full sample)")
    pr("=" * 70)

    bin_edges = np.array([0, 5, 10, 20, 50])  # bin i = [edges[i], edges[i+1]]
    bin_labels = ["0-50 km", "60-100 km", "110-200 km", "210-500 km"]
    horizons = [-2, -1, 0, 1, 2, 3]
    horizon_names = ["Lead 2", "Lead 1", "Surge", "Lag 1", "Lag 2", "Lag 3"]

    # Preallocate result arrays using lists (will extend)
    bin_accum = {(b, h): ([], 0.0, 0) for b in range(4) for h in range(6)}
    # (sum, count) for memory efficiency instead of storing all values
    bin_sum = np.zeros((4, 6), dtype=np.float64)
    bin_sumsq = np.zeros((4, 6), dtype=np.float64)
    bin_count = np.zeros((4, 6), dtype=np.int64)

    pr("Computing spatial profile...")
    t2 = time()
    processed = 0

    for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
        processed += 1
        if processed % 2000 == 0:
            pr(f"  {processed:,}/{n_eez_yms:,} EEZ-months ({time()-t2:.0f}s)")

        eid = int(eid)
        ym_surge = int(ym_surge)

        tree_data = eez_trees.get(eid)
        if tree_data is None:
            continue
        eez_ci, eez_coords_arr = tree_data

        # Surge cell coordinates
        s_lats = cell_ilat_arr[surge_cidx]
        s_lons = cell_ilon_arr[surge_cidx]
        valid_s = np.isfinite(s_lats)
        if valid_s.sum() == 0:
            continue
        surge_coords = np.column_stack([s_lats[valid_s], s_lons[valid_s]])

        # Build KDTree for surge cells using Chebyshev metric
        surge_tree = cKDTree(surge_coords)

        # Query distance from all EEZ cells to nearest surge cell (Chebyshev)
        dists, _ = surge_tree.query(eez_coords_arr, p=np.inf)
        min_dist_int = dists.astype(int)

        # Assign to bins
        bin_assign = np.full(len(min_dist_int), -1, dtype=np.int8)
        bin_assign[(min_dist_int >= 0)  & (min_dist_int <= 5)]  = 0
        bin_assign[(min_dist_int >= 6)  & (min_dist_int <= 10)] = 1
        bin_assign[(min_dist_int >= 11) & (min_dist_int <= 20)] = 2
        bin_assign[(min_dist_int >= 21) & (min_dist_int <= 50)] = 3

        # Collect ΔAIS at each horizon
        for hi, k in enumerate(horizons):
            ym_target = ym_add(ym_surge, k)
            ym_idx = ym_to_idx.get(ym_target)
            if ym_idx is None:
                continue

            y_vals = y_matrix[eez_ci, ym_idx]
            has_y = np.isfinite(y_vals)

            for bi in range(4):
                mask = (bin_assign == bi) & has_y
                if mask.any():
                    vals = y_vals[mask]
                    bin_sum[bi, hi] += vals.sum()
                    bin_sumsq[bi, hi] += (vals * vals).sum()
                    bin_count[bi, hi] += len(vals)

    pr(f"  Done in {time()-t2:.0f}s")

    # ── Report ───────────────────────────────────────────────────────
    pr(f"\n  Full-sample spatial profile (mean ΔAIS, OLS t-stat):")
    pr(f"  {'':>12}", end="")
    for hn in horizon_names:
        pr(f"  {hn:>12}", end="")
    pr()
    pr("  " + "-" * 88)

    for bi in range(4):
        pr(f"  {bin_labels[bi]:>12}", end="")
        for hi in range(6):
            n = int(bin_count[bi, hi])
            if n > 0:
                mean_val = bin_sum[bi, hi] / n
                var_val = bin_sumsq[bi, hi] / n - mean_val ** 2
                se = np.sqrt(max(var_val, 0) / n) if n > 1 else 0
                t_stat = mean_val / se if se > 1e-15 else 0
                s = sig(t_stat)
                pr(f"  {mean_val:+.4f}{s:>3}", end="")
            else:
                pr(f"  {'---':>12}", end="")
        pr()

    # N per bin
    pr(f"\n  Obs counts (lag 1):", end="")
    for bi in range(4):
        pr(f"  {bin_labels[bi]}: {int(bin_count[bi, 3]):,}", end="")
    pr()

    # Conservation test
    pr(f"\n  Conservation test (weighted mean across all bins):")
    for hi in range(6):
        total_sum = sum(bin_sum[bi, hi] for bi in range(4))
        total_n = sum(int(bin_count[bi, hi]) for bi in range(4))
        if total_n > 0:
            wm = total_sum / total_n
            pr(f"    {horizon_names[hi]:>8}: wt mean = {wm:+.5f}, N = {total_n:,}")

    # ── Key comparison ───────────────────────────────────────────────
    benchmarks_lag1 = [(-0.011, -4.2), (+0.012, +2.7), (+0.009, +2.3), (+0.002, +1.1)]
    benchmarks_surge = [(+0.013, +7.8), (-0.006, -1.2), (-0.006, -1.6), (-0.003, -1.4)]

    pr(f"\n  ══════ Key comparison: Lag 1 (displacement) ══════")
    pr(f"  {'Distance':>12}  {'33-EEZ β':>10} {'t':>6}  {'Full β':>10} {'t':>8} {'N':>12}")
    pr("  " + "-" * 62)
    for bi in range(4):
        bm = benchmarks_lag1[bi]
        n = int(bin_count[bi, 3])
        if n > 0:
            mean_v = bin_sum[bi, 3] / n
            var_v = bin_sumsq[bi, 3] / n - mean_v**2
            se = np.sqrt(max(var_v, 0) / n)
            t_v = mean_v / se if se > 1e-15 else 0
        else:
            mean_v, t_v = np.nan, np.nan
        pr(f"  {bin_labels[bi]:>12}  {bm[0]:>+10.3f} {bm[1]:>+6.1f}  "
           f"{mean_v:>+10.4f} {t_v:>+8.1f} {n:>12,}")

    pr(f"\n  ══════ Key comparison: Surge (k=0) ══════")
    pr(f"  {'Distance':>12}  {'33-EEZ β':>10} {'t':>6}  {'Full β':>10} {'t':>8} {'N':>12}")
    pr("  " + "-" * 62)
    for bi in range(4):
        bm = benchmarks_surge[bi]
        n = int(bin_count[bi, 2])
        if n > 0:
            mean_v = bin_sum[bi, 2] / n
            var_v = bin_sumsq[bi, 2] / n - mean_v**2
            se = np.sqrt(max(var_v, 0) / n)
            t_v = mean_v / se if se > 1e-15 else 0
        else:
            mean_v, t_v = np.nan, np.nan
        pr(f"  {bin_labels[bi]:>12}  {bm[0]:>+10.3f} {bm[1]:>+6.1f}  "
           f"{mean_v:>+10.4f} {t_v:>+8.1f} {n:>12,}")

    # ── 6. CHL Targeting ─────────────────────────────────────────────
    pr("\n" + "=" * 70)
    pr("CHL TARGETING (full sample)")
    pr("=" * 70)

    pr("Loading CHL data for targeting comparison...")
    t3 = time()

    unique_cells_set = set(int(c) for c in unique_cells)
    chl_sums_d = {}
    chl_counts_d = {}

    chl_files = sorted(f for f in os.listdir(CHL_DIR) if f.endswith('.parquet'))
    for fi, fname in enumerate(chl_files):
        df = pd.read_parquet(os.path.join(CHL_DIR, fname),
                             columns=['i_lat', 'i_lon', 'chl_mean'])
        ck = (df['i_lat'].values.astype(np.int64) * 10000
              + df['i_lon'].values.astype(np.int64))
        vals = df['chl_mean'].values
        for i in range(len(ck)):
            c = int(ck[i])
            if c in unique_cells_set and np.isfinite(vals[i]):
                chl_sums_d[c] = chl_sums_d.get(c, 0.0) + vals[i]
                chl_counts_d[c] = chl_counts_d.get(c, 0) + 1
        if (fi + 1) % 24 == 0:
            pr(f"  {fi+1}/{len(chl_files)} CHL files ({time()-t3:.0f}s)")

    chl_cell_mean = {}
    for c in chl_sums_d:
        if chl_counts_d[c] > 0:
            chl_cell_mean[c] = chl_sums_d[c] / chl_counts_d[c]
    del chl_sums_d, chl_counts_d; gc.collect()
    pr(f"  CHL for {len(chl_cell_mean):,} cells ({time()-t3:.0f}s)")

    # Surge vs non-surge CHL
    pr("Reloading surge mask...")
    d2 = np.load(CACHE, allow_pickle=False)
    v2_50_r = d2['v2_50']
    surge_r = v2_50_r[:, 2] > 0
    cid_r = d2['cell_id']

    surge_chl_sum, surge_chl_n = 0.0, 0
    ns_chl_sum, ns_chl_n = 0.0, 0
    surge_chl_sumsq, ns_chl_sumsq = 0.0, 0.0
    for i in range(len(cid_r)):
        c = int(cid_r[i])
        if c in chl_cell_mean:
            v = chl_cell_mean[c]
            if surge_r[i]:
                surge_chl_sum += v; surge_chl_sumsq += v*v; surge_chl_n += 1
            else:
                ns_chl_sum += v; ns_chl_sumsq += v*v; ns_chl_n += 1

    s_mean = surge_chl_sum / surge_chl_n if surge_chl_n > 0 else np.nan
    ns_mean = ns_chl_sum / ns_chl_n if ns_chl_n > 0 else np.nan
    pct = (s_mean - ns_mean) / ns_mean * 100 if ns_mean > 0 else np.nan
    s_var = surge_chl_sumsq / surge_chl_n - s_mean**2 if surge_chl_n > 0 else 0
    ns_var = ns_chl_sumsq / ns_chl_n - ns_mean**2 if ns_chl_n > 0 else 0
    t_chl = (s_mean - ns_mean) / np.sqrt(s_var/surge_chl_n + ns_var/ns_chl_n) if (surge_chl_n > 0 and ns_chl_n > 0) else np.nan

    pr(f"\n  CHL Targeting (cell-month level, all cells):")
    pr(f"    Surge:     {s_mean:.3f} mg/m³ (n = {surge_chl_n:,})")
    pr(f"    Non-surge: {ns_mean:.3f} mg/m³ (n = {ns_chl_n:,})")
    pr(f"    Diff:      {pct:+.0f}% (t = {t_chl:.1f})")
    pr(f"    33-EEZ:    0.77 vs 0.15, +409%, t=382")

    # CHL by distance bin — use running sums from spatial profile computation
    # Redo with CHL values instead of ΔAIS
    pr(f"\n  CHL by distance bin (recomputing)...")
    t4 = time()
    # Build CHL array for cells
    chl_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for c, v in chl_cell_mean.items():
        idx = cell_to_idx.get(c)
        if idx is not None:
            chl_arr[idx] = v

    # Run same spatial loop but collect CHL instead of ΔAIS
    chl_bin_sum = np.zeros(4, dtype=np.float64)
    chl_bin_count = np.zeros(4, dtype=np.int64)
    processed = 0

    for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
        processed += 1
        if processed % 5000 == 0:
            pr(f"    {processed:,}/{n_eez_yms:,} ({time()-t4:.0f}s)")

        eid = int(eid)
        tree_data = eez_trees.get(eid)
        if tree_data is None:
            continue
        eez_ci, eez_coords_arr = tree_data

        s_lats = cell_ilat_arr[surge_cidx]
        s_lons = cell_ilon_arr[surge_cidx]
        valid_s = np.isfinite(s_lats)
        if valid_s.sum() == 0:
            continue
        surge_coords = np.column_stack([s_lats[valid_s], s_lons[valid_s]])
        surge_tree = cKDTree(surge_coords)
        dists, _ = surge_tree.query(eez_coords_arr, p=np.inf)
        min_dist_int = dists.astype(int)

        chl_vals = chl_arr[eez_ci]
        has_chl = np.isfinite(chl_vals)

        for bi, (lo, hi) in enumerate([(0,5),(6,10),(11,20),(21,50)]):
            mask = (min_dist_int >= lo) & (min_dist_int <= hi) & has_chl
            if mask.any():
                chl_bin_sum[bi] += chl_vals[mask].sum()
                chl_bin_count[bi] += mask.sum()

    pr(f"    33-EEZ: intrusion=0.62, relocation(60-200)=0.17, far=0.08")
    for bi in range(4):
        n = int(chl_bin_count[bi])
        if n > 0:
            pr(f"    {bin_labels[bi]:>12}: {chl_bin_sum[bi]/n:.3f} mg/m³ (n={n:,})")

    del d2, v2_50_r, surge_r, cid_r; gc.collect()
    pr(f"\nTotal runtime: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
