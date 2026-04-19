#!/usr/bin/env python3
"""
Diagnostic: within-EEZ CHL targeting and revealed preference.
Tests whether computing CHL relative to each EEZ's mean recovers
a stronger signal than the global comparison.
"""
import numpy as np
import pandas as pd
import os, gc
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

    # ── Load data ───────────────────────────────────────────────────
    pr("Loading AIS coordinate mapping...")
    ais = pd.read_parquet(
        os.path.join(ROOT, 'ais_cell_month_displacement.parquet'),
        columns=['i_lat', 'i_lon']
    )
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)
    coord_df = ais.groupby('cell_key')[['i_lat', 'i_lon']].first()
    coord_ilat = coord_df['i_lat'].to_dict()
    coord_ilon = coord_df['i_lon'].to_dict()
    del ais, coord_df; gc.collect()

    pr("Loading cached panel...")
    d = np.load(CACHE, allow_pickle=False)
    cell_id = d['cell_id']
    eez_id  = d['eez_id']
    yyyymm  = d['yyyymm']
    y       = d['y']
    v2_50   = d['v2_50']
    dist_shore = d['dist_shore']
    N = len(y)

    offshore = dist_shore > 100
    pr(f"  Panel: {N:,} obs, offshore: {offshore.sum():,}")

    unique_cells = np.unique(cell_id)
    n_uc = len(unique_cells)
    cell_ilat = np.array([coord_ilat.get(int(c), np.nan) for c in unique_cells], dtype=np.float32)
    cell_ilon = np.array([coord_ilon.get(int(c), np.nan) for c in unique_cells], dtype=np.float32)
    cell_to_idx = {int(c): i for i, c in enumerate(unique_cells)}

    cell_eez_arr = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_to_idx[int(cell_id[i])]
        if cell_eez_arr[ci] == -1:
            cell_eez_arr[ci] = int(eez_id[i])

    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)
    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_to_idx[int(cell_id[i])]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None:
            y_matrix[ci, yi] = y[i]

    # ── CHL ─────────────────────────────────────────────────────────
    pr("Loading CHL...")
    t1 = time()
    N_LAT, N_LON = 1800, 3600
    N_CELLS = N_LAT * N_LON
    chl_sum_g = np.zeros(N_CELLS, dtype=np.float64)
    chl_cnt_g = np.zeros(N_CELLS, dtype=np.int32)
    for f in sorted(os.listdir(CHL_DIR)):
        if not f.endswith('.parquet'): continue
        yr = int(f.split('_')[-1][:4])
        if yr < 2017 or yr > 2025: continue
        df = pd.read_parquet(os.path.join(CHL_DIR, f), columns=['i_lat','i_lon','chl_mean'])
        lats = df['i_lat'].values.astype(np.int32)
        lons = df['i_lon'].values.astype(np.int32)
        vals = df['chl_mean'].values
        valid = np.isfinite(vals) & (lats>=0) & (lats<N_LAT) & (lons>=0) & (lons<N_LON)
        idx = lats[valid]*N_LON + lons[valid]
        chl_sum_g += np.bincount(idx, weights=vals[valid], minlength=N_CELLS)
        chl_cnt_g += np.bincount(idx, minlength=N_CELLS).astype(np.int32)

    chl_cell_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        ilat_v = coord_ilat.get(int(unique_cells[ci]))
        ilon_v = coord_ilon.get(int(unique_cells[ci]))
        if ilat_v is not None and ilon_v is not None:
            ilat_i, ilon_i = int(ilat_v), int(ilon_v)
            if 0 <= ilat_i < N_LAT and 0 <= ilon_i < N_LON:
                flat_idx = ilat_i * N_LON + ilon_i
                if chl_cnt_g[flat_idx] > 0:
                    chl_cell_arr[ci] = chl_sum_g[flat_idx] / chl_cnt_g[flat_idx]
    del chl_sum_g, chl_cnt_g; gc.collect()
    pr(f"  CHL for {np.isfinite(chl_cell_arr).sum():,} cells ({time()-t1:.0f}s)")

    # ── Within-EEZ CHL stats ────────────────────────────────────────
    pr("\nComputing within-EEZ CHL statistics...")

    # EEZ mean CHL
    eez_chl_sum = {}
    eez_chl_cnt = {}
    for ci in range(n_uc):
        eid = int(cell_eez_arr[ci])
        v = chl_cell_arr[ci]
        if eid >= 0 and np.isfinite(v):
            eez_chl_sum[eid] = eez_chl_sum.get(eid, 0.0) + v
            eez_chl_cnt[eid] = eez_chl_cnt.get(eid, 0) + 1
    eez_chl_mean = {eid: eez_chl_sum[eid] / eez_chl_cnt[eid]
                    for eid in eez_chl_sum if eez_chl_cnt[eid] > 0}

    # Within-EEZ CHL anomaly (ratio to EEZ mean)
    chl_ratio_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        eid = int(cell_eez_arr[ci])
        v = chl_cell_arr[ci]
        em = eez_chl_mean.get(eid)
        if em is not None and em > 0 and np.isfinite(v):
            chl_ratio_arr[ci] = v / em

    # Within-EEZ CHL percentile rank
    eez_cells = {}
    for ci in range(n_uc):
        eid = int(cell_eez_arr[ci])
        if eid >= 0 and np.isfinite(chl_cell_arr[ci]):
            eez_cells.setdefault(eid, []).append(ci)

    chl_pctile_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for eid, ci_list in eez_cells.items():
        ci_arr = np.array(ci_list)
        chl_vals = chl_cell_arr[ci_arr]
        ranks = np.argsort(np.argsort(chl_vals)).astype(np.float32) / (len(ci_arr) - 1) * 100
        chl_pctile_arr[ci_arr] = ranks

    pr(f"  CHL ratio: {np.nanmean(chl_ratio_arr):.3f} ± {np.nanstd(chl_ratio_arr):.3f}")
    pr(f"  CHL percentile: {np.nanmean(chl_pctile_arr):.1f} ± {np.nanstd(chl_pctile_arr):.1f}")

    # ══════════════════════════════════════════════════════════════════
    # PANEL A DIAGNOSTICS: Targeting across different measures
    # ══════════════════════════════════════════════════════════════════
    pr("\n" + "="*70)
    pr("PANEL A: CHL TARGETING DIAGNOSTICS")
    pr("="*70)

    surge_mask = v2_50[:, 2] > 0

    for measure_name, cell_measure in [
        ("Absolute CHL", chl_cell_arr),
        ("CHL ratio (cell/EEZ mean)", chl_ratio_arr),
        ("CHL within-EEZ percentile", chl_pctile_arr),
    ]:
        s_sum, s_sumsq, s_n = 0.0, 0.0, 0
        ns_sum, ns_sumsq, ns_n = 0.0, 0.0, 0
        for i in range(N):
            if not offshore[i]: continue
            ci = cell_to_idx[int(cell_id[i])]
            v = cell_measure[ci]
            if not np.isfinite(v): continue
            if surge_mask[i]:
                s_sum += v; s_sumsq += v*v; s_n += 1
            else:
                ns_sum += v; ns_sumsq += v*v; ns_n += 1

        if s_n > 0 and ns_n > 0:
            s_mean = s_sum / s_n
            ns_mean = ns_sum / ns_n
            s_var = s_sumsq / s_n - s_mean**2
            ns_var = ns_sumsq / ns_n - ns_mean**2
            diff_se = np.sqrt(s_var/s_n + ns_var/ns_n)
            t_val = (s_mean - ns_mean) / diff_se
            if ns_mean != 0:
                pct = (s_mean - ns_mean) / ns_mean * 100
            else:
                pct = 0
            pr(f"\n  {measure_name}:")
            pr(f"    Surge:     {s_mean:.4f} (n={s_n:,})")
            pr(f"    Non-surge: {ns_mean:.4f} (n={ns_n:,})")
            pr(f"    Diff: {pct:+.1f}%, t={t_val:.1f}{sig(t_val)}")

    # Also: fraction in top/bottom tercile within EEZ
    pr("\n  Within-EEZ tercile distribution of surge vs non-surge cells:")
    for label, smask_val in [("Surge", True), ("Non-surge", False)]:
        top, mid, bot, tot = 0, 0, 0, 0
        for i in range(N):
            if not offshore[i]: continue
            ci = cell_to_idx[int(cell_id[i])]
            v = chl_pctile_arr[ci]
            if not np.isfinite(v): continue
            if (smask_val and surge_mask[i]) or (not smask_val and not surge_mask[i]):
                tot += 1
                if v > 66.7: top += 1
                elif v < 33.3: bot += 1
                else: mid += 1
        if tot > 0:
            pr(f"    {label}: top={top/tot*100:.1f}% mid={mid/tot*100:.1f}% bot={bot/tot*100:.1f}% (n={tot:,})")

    # ══════════════════════════════════════════════════════════════════
    # PANEL B DIAGNOSTICS: Revealed preference with within-EEZ terciles
    # ══════════════════════════════════════════════════════════════════
    pr("\n" + "="*70)
    pr("PANEL B: REVEALED PREFERENCE DIAGNOSTICS")
    pr("="*70)

    # Build surge lookup and spatial trees
    pr("Building spatial structures...")
    surge_by_eez_ym = {}
    for i in range(N):
        if v2_50[i, 2] > 0:
            ci = cell_to_idx[int(cell_id[i])]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym:
                surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)
    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))
    n_eez_yms = len(surge_by_eez_ym)
    pr(f"  {n_eez_yms:,} EEZ-months with surges")

    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez_arr[ci])
        if eid >= 0:
            eez_cell_indices.setdefault(eid, []).append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    eez_trees = {}
    for eid, ci_arr in eez_cell_indices.items():
        lats = cell_ilat[ci_arr]; lons = cell_ilon[ci_arr]
        valid = np.isfinite(lats) & np.isfinite(lons)
        if valid.sum() >= 2:
            eez_trees[eid] = (ci_arr[valid], np.column_stack([lats[valid], lons[valid]]))

    # Within-EEZ CHL tercile boundaries per EEZ
    eez_chl_terciles = {}
    for eid, ci_list in eez_cells.items():
        ci_arr = np.array(ci_list)
        vals = chl_cell_arr[ci_arr]
        valid = np.isfinite(vals)
        if valid.sum() >= 10:
            eez_chl_terciles[eid] = (np.percentile(vals[valid], 33.3),
                                      np.percentile(vals[valid], 66.7))

    lags_to_compute = [1, 2, 3, 4]

    # Test BOTH global and within-EEZ tercile definitions
    for tercile_type in ["global", "within-EEZ"]:
        pr(f"\n  --- Revealed preference using {tercile_type} CHL terciles ---")

        if tercile_type == "global":
            valid_chl = chl_cell_arr[np.isfinite(chl_cell_arr)]
            g_p33 = np.percentile(valid_chl, 33.3)
            g_p67 = np.percentile(valid_chl, 66.7)

        ring1_data = {(terc, lag): [] for terc in ['low', 'mid', 'high'] for lag in lags_to_compute}

        processed = 0
        t3 = time()
        for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
            processed += 1
            if processed % 5000 == 0:
                pr(f"    {processed:,}/{n_eez_yms:,} ({time()-t3:.0f}s)")
            eid = int(eid); ym_surge = int(ym_surge)
            tree_data = eez_trees.get(eid)
            if tree_data is None: continue
            eez_ci, eez_coords = tree_data

            s_lats = cell_ilat[surge_cidx]; s_lons = cell_ilon[surge_cidx]
            valid_s = np.isfinite(s_lats)
            if valid_s.sum() == 0: continue
            surge_tree = cKDTree(np.column_stack([s_lats[valid_s], s_lons[valid_s]]))
            dists, _ = surge_tree.query(eez_coords, p=np.inf)
            ring1 = (dists >= 0.9) & (dists < 1.5)
            if not ring1.any(): continue

            r1_ci = eez_ci[ring1]
            r1_chl = chl_cell_arr[r1_ci]

            # Tercile classification
            if tercile_type == "within-EEZ":
                bounds = eez_chl_terciles.get(eid)
                if bounds is None: continue
                p33, p67 = bounds
            else:
                p33, p67 = g_p33, g_p67

            for lag_k in lags_to_compute:
                ym_t = ym_add(ym_surge, lag_k)
                yi = ym_to_idx.get(ym_t)
                if yi is None: continue
                yv = y_matrix[r1_ci, yi]

                for j in range(len(r1_ci)):
                    if not np.isfinite(yv[j]) or not np.isfinite(r1_chl[j]):
                        continue
                    if r1_chl[j] < p33: terc = 'low'
                    elif r1_chl[j] > p67: terc = 'high'
                    else: terc = 'mid'
                    ring1_data[(terc, lag_k)].append(yv[j])

        pr(f"    Done ({time()-t3:.0f}s)")

        for lag in lags_to_compute:
            for terc in ['low', 'mid', 'high']:
                vals = ring1_data[(terc, lag)]
                if vals:
                    m = np.mean(vals)
                    se = np.std(vals) / np.sqrt(len(vals))
                    t = m / se if se > 1e-15 else 0
                    pr(f"    Lag {lag}, {terc:>4} CHL: mean={m:+.5f}, SE={se:.5f}, "
                       f"t={t:+.1f}{sig(t)}, n={len(vals):,}")
            h_vals = ring1_data[('high', lag)]
            l_vals = ring1_data[('low', lag)]
            if h_vals and l_vals:
                hm, lm = np.mean(h_vals), np.mean(l_vals)
                h_se2 = np.var(h_vals) / len(h_vals)
                l_se2 = np.var(l_vals) / len(l_vals)
                diff_se = np.sqrt(h_se2 + l_se2)
                t_hl = (hm - lm) / diff_se if diff_se > 0 else 0
                pr(f"    Lag {lag}, H-L diff: {hm-lm:+.5f}, t={t_hl:+.1f}{sig(t_hl)}")

    pr(f"\nTotal runtime: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
