#!/usr/bin/env python3
"""
Regenerate Figure 3 (destination quality) with updated styling:
  Panel A: CHL targeting — surge (red) vs non-surge (gray), SE bars
  Panel B: Revealed preference — lag 0-4, high CHL green, others gray
"""
import numpy as np
import pandas as pd
import os, gc
from time import time
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'analysis', 'output', 'cell_panel_v2_cache.npz')
CHL_DIR = os.path.join(ROOT, 'chl_monthly_grid')
FIG_DIR = os.path.join(ROOT, 'figures')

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
    eez_id = d['eez_id']
    yyyymm = d['yyyymm']
    y = d['y']
    v2_50 = d['v2_50']
    dist_shore = d['dist_shore']
    N = len(y)

    # Offshore mask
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

    # ── Panel A: CHL targeting with SEs ─────────────────────────────
    pr("\nComputing CHL targeting (Panel A)...")
    surge_mask = v2_50[:, 2] > 0  # p50 surge at k=0

    # Use offshore subset, collecting per-cell CHL values
    s_sum, s_sumsq, s_n = 0.0, 0.0, 0
    ns_sum, ns_sumsq, ns_n = 0.0, 0.0, 0
    for i in range(N):
        if not offshore[i]:
            continue
        ci = cell_to_idx[int(cell_id[i])]
        v = chl_cell_arr[ci]
        if not np.isfinite(v): continue
        if surge_mask[i]:
            s_sum += v; s_sumsq += v*v; s_n += 1
        else:
            ns_sum += v; ns_sumsq += v*v; ns_n += 1

    s_mean = s_sum / s_n
    ns_mean = ns_sum / ns_n
    s_var = s_sumsq / s_n - s_mean**2
    ns_var = ns_sumsq / ns_n - ns_mean**2
    s_se = np.sqrt(s_var / s_n)
    ns_se = np.sqrt(ns_var / ns_n)
    diff_se = np.sqrt(s_var/s_n + ns_var/ns_n)
    t_val = (s_mean - ns_mean) / diff_se
    pct = (s_mean - ns_mean) / ns_mean * 100

    pr(f"  Surge: {s_mean:.4f} ± {s_se:.4f} (n={s_n:,})")
    pr(f"  Non-surge: {ns_mean:.4f} ± {ns_se:.4f} (n={ns_n:,})")
    pr(f"  Diff: {pct:+.1f}%, t={t_val:.1f}")

    # ── Spatial setup for ring-1 analysis ───────────────────────────
    pr("\nBuilding spatial structures...")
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

    # ── Panel B: Revealed preference — lags 0-4 by CHL tercile ─────
    pr("Computing revealed preference (ring-1 by CHL tercile, lags 0-4)...")
    t3 = time()

    valid_chl = chl_cell_arr[np.isfinite(chl_cell_arr)]
    chl_p33 = np.percentile(valid_chl, 33.3)
    chl_p67 = np.percentile(valid_chl, 66.7)
    pr(f"  CHL terciles: low < {chl_p33:.3f}, high > {chl_p67:.3f}")

    lags_to_compute = [0, 1, 2, 3, 4]
    ring1_data = {(terc, lag): [] for terc in ['low', 'mid', 'high'] for lag in lags_to_compute}

    processed = 0
    for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
        processed += 1
        if processed % 5000 == 0:
            pr(f"  {processed:,}/{n_eez_yms:,} ({time()-t3:.0f}s)")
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

        for lag_k in lags_to_compute:
            ym_t = ym_add(ym_surge, lag_k)
            yi = ym_to_idx.get(ym_t)
            if yi is None: continue
            yv = y_matrix[r1_ci, yi]

            for j in range(len(r1_ci)):
                if not np.isfinite(yv[j]) or not np.isfinite(r1_chl[j]):
                    continue
                if r1_chl[j] < chl_p33: terc = 'low'
                elif r1_chl[j] > chl_p67: terc = 'high'
                else: terc = 'mid'
                ring1_data[(terc, lag_k)].append(yv[j])

    pr(f"  Ring-1 revealed preference done ({time()-t3:.0f}s)")

    # Print results
    pr("\n  Revealed preference (ring-1 ΔAIS by CHL tercile):")
    for lag in lags_to_compute:
        for terc in ['low', 'mid', 'high']:
            vals = ring1_data[(terc, lag)]
            if vals:
                m = np.mean(vals)
                se = np.std(vals) / np.sqrt(len(vals))
                t = m / se if se > 1e-15 else 0
                pr(f"    Lag {lag}, {terc:>4} CHL: mean={m:+.5f}, SE={se:.5f}, "
                   f"t={t:+.1f}{sig(t)}, n={len(vals):,}")
        # H-L difference
        h_vals = ring1_data[('high', lag)]
        l_vals = ring1_data[('low', lag)]
        if h_vals and l_vals:
            hm, lm = np.mean(h_vals), np.mean(l_vals)
            h_se2 = np.var(h_vals) / len(h_vals)
            l_se2 = np.var(l_vals) / len(l_vals)
            diff_se = np.sqrt(h_se2 + l_se2)
            t_hl = (hm - lm) / diff_se if diff_se > 0 else 0
            pr(f"    Lag {lag}, H-L diff: {hm-lm:+.5f}, t={t_hl:+.1f}{sig(t_hl)}")

    # ══════════════════════════════════════════════════════════════════
    # FIGURE
    # ══════════════════════════════════════════════════════════════════
    pr("\nGenerating figure...")

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(12, 16),
                                      gridspec_kw={'height_ratios': [1, 1.5]})

    # ── Panel A: CHL targeting ──────────────────────────────────────
    x_bars = [0, 1]
    bar_vals = [s_mean, ns_mean]
    bar_ses = [s_se, ns_se]
    bar_colors = ['#D32F2F', '#9E9E9E']  # red, gray
    bar_labels = ['Surge cells', 'Non-surge cells']

    bars = ax_a.bar(x_bars, bar_vals, width=0.6, yerr=[1.96*se for se in bar_ses],
                    capsize=6, color=bar_colors, alpha=0.88, edgecolor='white',
                    linewidth=1.5, zorder=3, error_kw={'lw': 1.5, 'capthick': 1.5})

    # Value labels
    for i, (val, se) in enumerate(zip(bar_vals, bar_ses)):
        ax_a.text(x_bars[i], val + 1.96*se + 0.005, f"{val:.3f}",
                  ha='center', va='bottom', fontsize=25, fontweight='bold',
                  color=bar_colors[i])

    # Difference annotation
    mid_y = max(bar_vals) + 1.96*max(bar_ses) + 0.03
    ax_a.annotate(f"+{pct:.0f}% ($t = {t_val:.0f}$)",
                  xy=(0.5, mid_y), ha='center', fontsize=25, fontweight='bold',
                  color='#333')

    ax_a.set_xticks(x_bars)
    ax_a.set_xticklabels(bar_labels, fontsize=25)
    ax_a.set_ylabel("Mean chlorophyll-$a$ (mg/m$^3$)", fontsize=25)
    ax_a.set_title("Dark Fishing Targets Productive Waters", fontsize=28, fontweight='bold')
    ax_a.set_ylim(0, mid_y + 0.04)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)

    # ── Panel B: Revealed preference ────────────────────────────────
    tercile_styles = {
        'high': {'color': '#2E7D32', 'marker': '^', 'ms': 9, 'label': 'High CHL (top tercile)',
                 'lw': 2.5, 'zorder': 5},
        'mid':  {'color': '#757575', 'marker': 'o', 'ms': 8, 'label': 'Mid CHL',
                 'lw': 1.8, 'zorder': 4},
        'low':  {'color': '#BDBDBD', 'marker': 's', 'ms': 8, 'label': 'Low CHL (bottom tercile)',
                 'lw': 1.8, 'zorder': 3},
    }

    x_lags = lags_to_compute
    for terc in ['low', 'mid', 'high']:
        sty = tercile_styles[terc]
        means = []
        errs = []
        for lag in x_lags:
            vals = ring1_data[(terc, lag)]
            if vals:
                m = np.mean(vals)
                se = np.std(vals) / np.sqrt(len(vals))
                means.append(m); errs.append(1.96*se)
            else:
                means.append(np.nan); errs.append(0)
        ax_b.errorbar(x_lags, means, yerr=errs, marker=sty['marker'],
                      markersize=sty['ms'], lw=sty['lw'], capsize=4,
                      color=sty['color'], label=sty['label'], alpha=0.9,
                      zorder=sty['zorder'])

    ax_b.axhline(0, color='gray', ls='--', lw=0.8, zorder=0)
    ax_b.axvline(0, color='gray', ls=':', lw=0.8, alpha=0.4, zorder=0)
    ax_b.set_xticks(x_lags)
    ax_b.set_xticklabels(["Lag 0\n(surge)", "Lag 1", "Lag 2", "Lag 3", "Lag 4"], fontsize=25)
    ax_b.set_ylabel("Mean $\\Delta$AIS z-score (ring-1 cells)", fontsize=25)
    ax_b.set_xlabel("Months after dark-fishing surge", fontsize=25)
    ax_b.set_title("Legal Fishers Return to Productive Waters First", fontsize=28, fontweight='bold')
    ax_b.legend(fontsize=23, loc='lower right', frameon=True, framealpha=0.95)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'destination_quality_profile.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    pr(f"  Saved {out_path}")

    pr(f"\nTotal runtime: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
