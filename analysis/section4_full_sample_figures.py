#!/usr/bin/env python3
"""
Regenerate all Section 4 figures on the full 191+ EEZ sample.
Also test CHL targeting at p50, p75, p90 thresholds.

Outputs (draft versions for comparison):
  figures/draft_displacement_lag_profile.png
  figures/draft_within_eez_distance_decay.png
  figures/draft_within_eez_lag_evolution.png
  figures/draft_destination_quality_profile.png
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
os.makedirs(FIG_DIR, exist_ok=True)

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

    # ══════════════════════════════════════════════════════════════════
    # 1. LOAD DATA
    # ══════════════════════════════════════════════════════════════════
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
    ar1 = d['ar1']
    v2_50 = d['v2_50']
    v2_75 = d['v2_75']
    v2_90 = d['v2_90']
    dist_shore = d['dist_shore']
    N = len(y)
    pr(f"  Panel: {N:,} obs, {len(np.unique(cell_id)):,} cells")

    # Cell arrays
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

    # Dense y matrix
    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)
    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_to_idx[int(cell_id[i])]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None:
            y_matrix[ci, yi] = y[i]

    # Load CHL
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
    # Build cell-level CHL array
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

    # ══════════════════════════════════════════════════════════════════
    # 2. CHL TARGETING BY THRESHOLD (p50, p75, p90)
    # ══════════════════════════════════════════════════════════════════
    pr("\n" + "=" * 70)
    pr("CHL TARGETING BY SURGE THRESHOLD")
    pr("=" * 70)

    for label, varr in [("p50", v2_50), ("p75", v2_75), ("p90", v2_90)]:
        surge_m = varr[:, 2] > 0  # k=0 horizon, demeaned > 0 → surge
        s_sum, s_sumsq, s_n = 0.0, 0.0, 0
        ns_sum, ns_sumsq, ns_n = 0.0, 0.0, 0
        for i in range(N):
            ci = cell_to_idx[int(cell_id[i])]
            v = chl_cell_arr[ci]
            if not np.isfinite(v): continue
            if surge_m[i]:
                s_sum += v; s_sumsq += v*v; s_n += 1
            else:
                ns_sum += v; ns_sumsq += v*v; ns_n += 1
        s_mean = s_sum / s_n if s_n > 0 else np.nan
        ns_mean = ns_sum / ns_n if ns_n > 0 else np.nan
        pct = (s_mean - ns_mean) / ns_mean * 100 if ns_mean > 0 else np.nan
        s_var = s_sumsq/s_n - s_mean**2 if s_n > 0 else 0
        ns_var = ns_sumsq/ns_n - ns_mean**2 if ns_n > 0 else 0
        t_chl = (s_mean - ns_mean) / np.sqrt(s_var/s_n + ns_var/ns_n) if s_n > 0 else np.nan
        pr(f"  {label}: surge={s_mean:.3f} (n={s_n:,}), "
           f"non-surge={ns_mean:.3f} (n={ns_n:,}), "
           f"diff={pct:+.1f}%, t={t_chl:.1f}")

    # ══════════════════════════════════════════════════════════════════
    # 3. FIGURE 1: Displacement Lag Profile (impulse response)
    # ══════════════════════════════════════════════════════════════════
    pr("\nGenerating Figure 1: Impulse response...")

    # Use offshore subset with p50 baseline
    offshore = dist_shore > 100
    y_off = y[offshore]
    ar1_off = ar1[offshore]
    v2_50_off = v2_50[offshore]
    eez_off = eez_id[offshore].astype(str)

    # OLS with EEZ-clustered SEs
    X_irf = np.column_stack([v2_50_off, ar1_off])  # 6 horizons + AR(1)
    n_obs, k = X_irf.shape
    beta = np.linalg.lstsq(X_irf, y_off, rcond=None)[0]
    resid = y_off - X_irf @ beta
    bread = np.linalg.inv(X_irf.T @ X_irf)
    codes = pd.Categorical(eez_off).codes.astype(np.intp)
    G = codes.max() + 1
    scores = np.zeros((G, k))
    for j in range(k):
        scores[:, j] = np.bincount(codes, weights=X_irf[:, j] * resid, minlength=G)
    meat = scores.T @ scores
    dfc = (G / (G - 1)) * ((n_obs - 1) / (n_obs - k))
    V = dfc * bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t_stat = beta / np.where(se > 1e-15, se, np.nan)

    horizon_names = ["Lead 2", "Lead 1", "Surge", "Lag 1", "Lag 2", "Lag 3"]
    betas = beta[:6]
    ses = se[:6]
    ts = t_stat[:6]

    pr("  IRF coefficients:")
    for h in range(6):
        pr(f"    {horizon_names[h]:>8}: β={betas[h]:+.4f}, SE={ses[h]:.4f}, "
           f"t={ts[h]:+.2f}{sig(ts[h])}")

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    x = np.arange(6)
    colors = ['#9E9E9E', '#FFB74D', '#E53935', '#1E88E5', '#43A047', '#9E9E9E']
    ax.bar(x, betas, yerr=1.96 * ses, capsize=5, color=colors, edgecolor='white',
           linewidth=1.2, alpha=0.85, zorder=3)
    for i in range(6):
        y_pos = betas[i] + (1.96*ses[i]+0.001) * (1 if betas[i] >= 0 else -1)
        va = 'bottom' if betas[i] >= 0 else 'top'
        ax.text(i, y_pos, f"t={ts[i]:+.1f}{sig(ts[i])}", ha='center', va=va,
                fontsize=23, fontweight='bold', color='#333')
    ax.axhline(0, color='gray', ls='--', lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}\n($k={k}$)" for h, k in zip(horizon_names, [-2,-1,0,1,2,3])], fontsize=23)
    ax.set_ylabel("$\\hat{\\beta}_k$ (effect on $\\Delta$AIS z-score)", fontsize=25)
    ax.set_title("Impulse Response: Dark-Fishing Surges and Legal Fishing Effort\n"
                 f"(Full sample: {n_obs:,} obs, {G} EEZs)", fontsize=25, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'draft_displacement_lag_profile.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved draft_displacement_lag_profile.png")

    # ══════════════════════════════════════════════════════════════════
    # 4. SPATIAL PROFILE (for Figures 2a, 2b)
    # ══════════════════════════════════════════════════════════════════
    pr("\nComputing spatial profile...")

    # Build surge groups (p50)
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

    # EEZ → cell indices + KDTree data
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

    horizons = [-2, -1, 0, 1, 2, 3]
    bin_sum = np.zeros((4, 6)); bin_sumsq = np.zeros((4, 6)); bin_count = np.zeros((4, 6), dtype=np.int64)
    chl_bin_sum = np.zeros(4); chl_bin_count = np.zeros(4, dtype=np.int64)

    t2 = time()
    processed = 0
    for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
        processed += 1
        if processed % 4000 == 0:
            pr(f"  {processed:,}/{n_eez_yms:,} ({time()-t2:.0f}s)")
        eid = int(eid); ym_surge = int(ym_surge)
        tree_data = eez_trees.get(eid)
        if tree_data is None: continue
        eez_ci, eez_coords = tree_data

        s_lats = cell_ilat[surge_cidx]; s_lons = cell_ilon[surge_cidx]
        valid_s = np.isfinite(s_lats)
        if valid_s.sum() == 0: continue
        surge_tree = cKDTree(np.column_stack([s_lats[valid_s], s_lons[valid_s]]))
        dists, _ = surge_tree.query(eez_coords, p=np.inf)
        md = dists.astype(int)

        ba = np.full(len(md), -1, dtype=np.int8)
        ba[(md>=0)&(md<=5)] = 0; ba[(md>=6)&(md<=10)] = 1
        ba[(md>=11)&(md<=20)] = 2; ba[(md>=21)&(md<=50)] = 3

        # ΔAIS by horizon
        for hi, k in enumerate(horizons):
            ym_t = ym_add(ym_surge, k)
            yi = ym_to_idx.get(ym_t)
            if yi is None: continue
            yv = y_matrix[eez_ci, yi]
            has = np.isfinite(yv)
            for bi in range(4):
                m = (ba == bi) & has
                if m.any():
                    vals = yv[m]
                    bin_sum[bi, hi] += vals.sum()
                    bin_sumsq[bi, hi] += (vals*vals).sum()
                    bin_count[bi, hi] += len(vals)

        # CHL by distance bin
        cv = chl_cell_arr[eez_ci]
        has_c = np.isfinite(cv)
        for bi in range(4):
            m = (ba == bi) & has_c
            if m.any():
                chl_bin_sum[bi] += cv[m].sum()
                chl_bin_count[bi] += m.sum()

    pr(f"  Spatial profile done in {time()-t2:.0f}s")

    bin_labels = ["0-50 km", "60-100 km", "110-200 km", "210-500 km"]
    bin_short = ["0-5\n(~0-50km)", "6-10\n(~60-100km)", "11-20\n(~110-200km)", "21-50\n(~210-500km)"]

    # Print results
    pr("\n  Spatial profile (mean ΔAIS):")
    pr(f"  {'':>12}", end="")
    for hn in horizon_names:
        pr(f"  {hn:>12}", end="")
    pr()
    for bi in range(4):
        pr(f"  {bin_labels[bi]:>12}", end="")
        for hi in range(6):
            n = int(bin_count[bi, hi])
            if n > 0:
                m = bin_sum[bi, hi] / n
                v = bin_sumsq[bi, hi] / n - m**2
                se = np.sqrt(max(v, 0) / n)
                t = m / se if se > 1e-15 else 0
                pr(f"  {m:+.4f}{sig(t):>3}", end="")
            else:
                pr(f"  {'---':>12}", end="")
        pr()

    # CHL by distance
    pr("\n  CHL by distance bin:")
    chl_by_bin = []
    for bi in range(4):
        n = int(chl_bin_count[bi])
        m = chl_bin_sum[bi] / n if n > 0 else np.nan
        chl_by_bin.append(m)
        pr(f"    {bin_labels[bi]:>12}: {m:.3f} mg/m³ (n={n:,})")

    # ══════════════════════════════════════════════════════════════════
    # 5. FIGURE 2a: Distance decay with CHL overlay (lag 1)
    # ══════════════════════════════════════════════════════════════════
    pr("\nGenerating Figure 2a: Distance decay...")

    lag1_means = np.array([bin_sum[bi, 3] / bin_count[bi, 3] if bin_count[bi, 3] > 0 else 0 for bi in range(4)])
    lag1_vars = np.array([(bin_sumsq[bi, 3] / bin_count[bi, 3] - lag1_means[bi]**2) for bi in range(4)])
    lag1_ses = np.sqrt(np.maximum(lag1_vars, 0) / np.maximum(bin_count[:, 3], 1))
    lag1_ts = lag1_means / np.where(lag1_ses > 1e-15, lag1_ses, np.nan)
    chl_arr_bins = np.array(chl_by_bin)

    fig, ax1 = plt.subplots(1, 1, figsize=(12, 8))
    x_pos = np.arange(4)
    bw = 0.38

    colors_ais = ["#E53935", "#1E88E5", "#1E88E5", "#9E9E9E"]
    ax1.bar(x_pos - bw/2, lag1_means, width=bw, yerr=1.96*lag1_ses, capsize=4,
            color=colors_ais, alpha=0.85, edgecolor='white', lw=1.2,
            label="$\\Delta$AIS z-score (left)", zorder=3)
    for i in range(4):
        yp = lag1_means[i] + (1.96*lag1_ses[i]+0.001) * (-1 if lag1_means[i] < 0 else 1)
        va = 'top' if lag1_means[i] < 0 else 'bottom'
        ax1.text(x_pos[i]-bw/2, yp, f"t={lag1_ts[i]:+.1f}{sig(lag1_ts[i])}",
                 ha='center', va=va, fontsize=23, fontweight='bold', color='#333')
    ax1.axhline(0, color='gray', ls='--', lw=0.8, zorder=1)
    ax1.set_ylabel("Mean $\\Delta$AIS z-score (lag 1)", fontsize=25, color='#333')

    ax2 = ax1.twinx()
    chl_area_mean = np.average(chl_arr_bins, weights=np.maximum(chl_bin_count, 1))
    chl_dev = chl_arr_bins - chl_area_mean
    chl_colors = ["#2E7D32" if d >= 0 else "#81C784" for d in chl_dev]
    ax2.bar(x_pos + bw/2, chl_dev, width=bw, color=chl_colors, alpha=0.75,
            edgecolor='white', lw=1.2, label="CHL vs. area mean (right)", zorder=2)
    for i in range(4):
        offset = 0.01 if chl_dev[i] >= 0 else -0.01
        va = 'bottom' if chl_dev[i] >= 0 else 'top'
        ax2.text(x_pos[i]+bw/2, chl_dev[i]+offset, f"{chl_arr_bins[i]:.2f}",
                 ha='center', va=va, fontsize=23, fontweight='bold', color='#2E7D32')
    ax2.set_ylabel("CHL deviation from area mean (mg/m$^3$)", fontsize=25, color='#2E7D32')
    ax2.tick_params(axis='y', labelcolor='#2E7D32')

    # Align zeros
    ais_lo = min(lag1_means.min() - 2*lag1_ses.max(), 0) * 1.4
    ais_hi = max(lag1_means.max() + 2*lag1_ses.max(), 0) * 1.4
    chl_lo = min(chl_dev.min(), 0) * 1.4
    chl_hi = max(chl_dev.max(), 0) * 1.4
    ais_frac = abs(ais_lo) / (abs(ais_lo) + abs(ais_hi)) if (abs(ais_lo)+abs(ais_hi)) > 0 else 0.5
    chl_frac = abs(chl_lo) / (abs(chl_lo) + abs(chl_hi)) if (abs(chl_lo)+abs(chl_hi)) > 0 else 0.5
    frac = max(ais_frac, chl_frac)
    if ais_frac < frac: ais_lo = -frac * abs(ais_hi) / max(1-frac, 0.01)
    else: ais_hi = (1-frac) * abs(ais_lo) / max(frac, 0.01)
    if chl_frac < frac: chl_lo = -frac * abs(chl_hi) / max(1-frac, 0.01)
    else: chl_hi = (1-frac) * abs(chl_lo) / max(frac, 0.01)
    ax1.set_ylim(ais_lo, ais_hi)
    ax2.set_ylim(chl_lo, chl_hi)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bin_short, fontsize=23)
    ax1.set_xlabel("Distance from Nearest Surge Cell", fontsize=25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, l1+l2, loc='upper right', fontsize=23, frameon=True, framealpha=0.9)
    ax1.set_title("Effort vs. Productivity by Distance (Lag 1)\n"
                   f"(Full sample: {int(bin_count[:, 3].sum()):,} obs)", fontsize=25, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'draft_within_eez_distance_decay.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved draft_within_eez_distance_decay.png")

    # ══════════════════════════════════════════════════════════════════
    # 6. FIGURE 2b: Temporal evolution by distance band
    # ══════════════════════════════════════════════════════════════════
    pr("Generating Figure 2b: Lag evolution...")

    series = [
        (0, "0--50 km — Fishing ground", "#E53935", "s", 9),
        (1, "60--100 km — Relocation", "#1E88E5", "o", 8),
        (2, "110--200 km", "#43A047", "^", 8),
        (3, "210--500 km — Far field", "#9E9E9E", "D", 7),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(13, 8))
    x_vals = np.arange(6)
    x_labels = ["Lead 2\n($t_s-2$)", "Lead 1\n($t_s-1$)", "Lag 0\n(surge)",
                "Lag 1\n(+1 mo)", "Lag 2\n(+2 mo)", "Lag 3\n(+3 mo)"]

    for bi, label, color, marker, ms in series:
        means = []
        err = []
        t_vals = []
        for hi in range(6):
            n = int(bin_count[bi, hi])
            if n > 0:
                m = bin_sum[bi, hi] / n
                v = bin_sumsq[bi, hi] / n - m**2
                se = np.sqrt(max(v, 0) / n)
                t = m / se if se > 1e-15 else 0
            else:
                m, se, t = np.nan, np.nan, np.nan
            means.append(m); err.append(1.96 * se); t_vals.append(t)

        means = np.array(means); err = np.array(err)
        ax.errorbar(x_vals, means, yerr=err, marker=marker, markersize=ms,
                    lw=2, capsize=4, color=color, label=label, alpha=0.9)
        for i, (m, tv) in enumerate(zip(means, t_vals)):
            if abs(tv) > 1.96:
                yoff = 0.002 if m > 0 else -0.002
                ax.text(x_vals[i], m + yoff, sig(tv), ha='center',
                        va='bottom' if m > 0 else 'top',
                        fontsize=25, fontweight='bold', color=color)

    ax.axhline(0, color='gray', ls='--', lw=0.8, zorder=0)
    ax.axvline(2, color='gray', ls=':', lw=0.8, alpha=0.5, zorder=0)
    ax.set_xticks(x_vals)
    ax.set_xticklabels(x_labels, fontsize=23)
    ax.set_ylabel("Mean $\\Delta$AIS z-score", fontsize=25)
    ax.set_xlabel("Horizon Relative to Surge", fontsize=25)
    ax.set_title("Temporal Evolution of Displacement by Distance\n(Full sample)", fontsize=28)
    ax.legend(loc='upper left', fontsize=23, frameon=True, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'draft_within_eez_lag_evolution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved draft_within_eez_lag_evolution.png")

    # ══════════════════════════════════════════════════════════════════
    # 7. FIGURE 3: Destination quality (CHL targeting + revealed pref)
    # ══════════════════════════════════════════════════════════════════
    pr("Generating Figure 3: Destination quality...")

    # Panel A: CHL in surge vs non-surge (using p50 and p90 for comparison)
    surge_p50 = v2_50[:, 2] > 0
    surge_p90 = v2_90[:, 2] > 0

    # Collect CHL for surge/non-surge at each threshold
    targeting_data = {}
    for label, smask in [("p50", surge_p50), ("p90", surge_p90)]:
        s_vals = []; ns_vals = []
        for i in range(N):
            ci = cell_to_idx[int(cell_id[i])]
            v = chl_cell_arr[ci]
            if not np.isfinite(v): continue
            if smask[i]: s_vals.append(v)
            else: ns_vals.append(v)
        targeting_data[label] = (np.mean(s_vals), np.mean(ns_vals), len(s_vals), len(ns_vals))

    # Panel B: Revealed preference — ring-1 ΔAIS by CHL tercile at lags 1-3
    # For this we need ring-1 cells around surges and their CHL tercile
    pr("  Computing revealed preference (ring-1 by CHL tercile)...")
    t3 = time()

    # CHL tercile boundaries (of non-NaN cells)
    valid_chl = chl_cell_arr[np.isfinite(chl_cell_arr)]
    chl_p33 = np.percentile(valid_chl, 33.3)
    chl_p67 = np.percentile(valid_chl, 66.7)
    pr(f"    CHL terciles: low < {chl_p33:.3f}, mid, high > {chl_p67:.3f}")

    # For each surge event, find ring-1 cells and collect their ΔAIS by CHL tercile
    # Ring-1 = Chebyshev distance exactly 1 (adjacent 8 cells)
    ring1_data = {(terc, lag): [] for terc in ['low', 'mid', 'high'] for lag in [1, 2, 3]}

    processed = 0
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
        ring1 = (dists >= 0.9) & (dists < 1.5)  # exactly 1 in Chebyshev

        if not ring1.any(): continue

        r1_ci = eez_ci[ring1]
        r1_chl = chl_cell_arr[r1_ci]

        for lag_k in [1, 2, 3]:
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

    pr(f"    Ring-1 revealed preference done ({time()-t3:.0f}s)")

    # Print revealed preference results
    pr("\n  Revealed preference (ring-1 ΔAIS by CHL tercile):")
    for lag in [1, 2, 3]:
        for terc in ['low', 'mid', 'high']:
            vals = ring1_data[(terc, lag)]
            if vals:
                m = np.mean(vals)
                se = np.std(vals) / np.sqrt(len(vals))
                pr(f"    Lag {lag}, {terc:>4} CHL: mean={m:+.4f}, n={len(vals):,}")

    # Build figure
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(18, 7))

    # Panel A: CHL targeting
    for i, (label, (s_m, ns_m, s_n, ns_n)) in enumerate(targeting_data.items()):
        x = [i*3, i*3+1]
        bars = ax_a.bar(x, [s_m, ns_m], width=0.8,
                        color=['#E53935', '#1E88E5'], alpha=0.85, edgecolor='white')
        pct = (s_m - ns_m) / ns_m * 100
        ax_a.text(i*3+0.5, max(s_m, ns_m) + 0.02, f"+{pct:.0f}%",
                  ha='center', fontsize=25, fontweight='bold')
        ax_a.text(i*3, s_m + 0.01, f"{s_m:.3f}", ha='center', fontsize=23, va='bottom')
        ax_a.text(i*3+1, ns_m + 0.01, f"{ns_m:.3f}", ha='center', fontsize=23, va='bottom')
    ax_a.set_xticks([0.5, 3.5])
    ax_a.set_xticklabels(['p50 threshold', 'p90 threshold'], fontsize=25)
    ax_a.set_ylabel("Mean CHL-$a$ (mg/m$^3$)", fontsize=25)
    ax_a.set_title("A: Dark Fishing Targets Productive Waters", fontsize=25, fontweight='bold')
    ax_a.legend(['Surge cells', 'Non-surge cells'], loc='upper right', fontsize=23)

    # Panel B: Revealed preference
    x_lags = [1, 2, 3]
    for terc, color, marker, label in [
        ('low', '#E53935', 's', 'Low CHL'),
        ('mid', '#FFB74D', 'o', 'Mid CHL'),
        ('high', '#43A047', '^', 'High CHL')
    ]:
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
        ax_b.errorbar(x_lags, means, yerr=errs, marker=marker, ms=8,
                      lw=2, capsize=4, color=color, label=label, alpha=0.9)
    ax_b.axhline(0, color='gray', ls='--', lw=0.8)
    ax_b.set_xticks(x_lags)
    ax_b.set_xticklabels(["Lag 1", "Lag 2", "Lag 3"], fontsize=25)
    ax_b.set_ylabel("Mean $\\Delta$AIS z-score (ring-1 cells)", fontsize=25)
    ax_b.set_title("B: Legal Fishers Return to Productive\nWaters First", fontsize=25, fontweight='bold')
    ax_b.legend(fontsize=23, loc='lower right')

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'draft_destination_quality_profile.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved draft_destination_quality_profile.png")

    pr(f"\nTotal runtime: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
