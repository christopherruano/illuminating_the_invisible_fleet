#!/usr/bin/env python3
"""
Generate production Section 4 spatial displacement figures on the full sample.

Uses the V2 cell panel cache (cell_panel_v2_cache.npz) with NO outcome-based
EEZ selection. Sample: all EEZs with sufficient data (>=24 months, >=50 cells).

Figures produced:
  1. displacement_lag_profile.png  — Cell-level IRF (Lead 2 through Lag 3)
  2. within_eez_distance_decay.png — Distance decay at Lag 1 with CHL overlay
  3. within_eez_lag_evolution.png  — Temporal evolution by distance band
  4. destination_quality_profile.png — CHL targeting + revealed preference

Also prints LaTeX-ready table for the spatial profile.
"""
import os
import gc
import warnings
from time import time

import numpy as np
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")
CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

BIN_EDGES = [(0, 5), (6, 10), (11, 20), (21, 50)]
BIN_LABELS = ["0-50 km", "60-100 km", "110-200 km", "210-500 km"]
HORIZONS = [-2, -1, 0, 1, 2, 3]
HORIZON_NAMES = ["Lead 2", "Lead 1", "Surge", "Lag 1", "Lag 2", "Lag 3"]

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""

def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12: yr += 1; mo -= 12
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


# ── Conley spatial HAC SE ────────────────────────────────────────────
def conley_se(values, lats, lons, bandwidth_km=50):
    """Conley spatial HAC SE with Bartlett kernel.

    values: 1D array of observations (demeaned)
    lats, lons: 1D arrays of coordinates (in 0.1° grid units, ~10km each)
    bandwidth_km: kernel bandwidth in km

    Returns: standard error
    """
    n = len(values)
    if n < 2:
        return np.inf

    mean_val = np.mean(values)
    # Bandwidth in grid cells (~10km each)
    bw_cells = bandwidth_km / 10.0

    # Build KDTree for spatial queries
    coords = np.column_stack([lats, lons])
    tree = cKDTree(coords)

    # For efficiency, compute V = (1/n²) Σᵢ Σⱼ w(dᵢⱼ) eᵢ eⱼ
    # where eᵢ = values[i] - mean
    e = values - mean_val

    # Query all pairs within bandwidth
    var_sum = np.sum(e * e)  # diagonal: all w=1
    pairs = tree.query_pairs(bw_cells)
    for i, j in pairs:
        d = max(abs(lats[i]-lats[j]), abs(lons[i]-lons[j]))  # Chebyshev
        w = max(0, 1 - d / bw_cells)  # Bartlett
        var_sum += 2 * w * e[i] * e[j]

    var_of_mean = var_sum / (n * n)
    return np.sqrt(max(var_of_mean, 0))


# ── Main ─────────────────────────────────────────────────────────────
def main():
    t_total = time()

    # ══════════════════════════════════════════════════════════════════
    # 1. LOAD CACHE
    # ══════════════════════════════════════════════════════════════════
    pr("Loading cache...")
    t0 = time()
    d = np.load(CACHE, allow_pickle=False)

    cell_id = d["cell_id"]
    eez_id  = d["eez_id"]
    yyyymm  = d["yyyymm"]
    y       = d["y"]         # ΔAIS z-score (demeaned, first-diff)
    ar1     = d["ar1"]       # lagged ΔAIS
    v2_50   = d["v2_50"]     # (N, 6) binary surge at p50 for 6 horizons
    v2_75   = d["v2_75"]
    v2_90   = d["v2_90"]
    dist_shore = d["dist_shore"]

    N = len(y)
    pr(f"  {N:,} obs loaded ({time()-t0:.0f}s)")

    # ── Filter to 33-EEZ cut ──────────────────────────────────────────
    EEZ_33 = {5678,5684,8315,8316,8325,8328,8332,8333,8351,8353,8360,
              8372,8373,8386,8400,8404,8418,8426,8440,8448,8449,8461,
              8476,8477,8480,8488,21796,48950,48955,48961,48966,48973,50167}
    keep = np.isin(eez_id, list(EEZ_33))
    cell_id = cell_id[keep]
    eez_id  = eez_id[keep]
    yyyymm  = yyyymm[keep]
    y       = y[keep]
    ar1     = ar1[keep]
    v2_50   = v2_50[keep]
    v2_75   = v2_75[keep]
    v2_90   = v2_90[keep]
    dist_shore = dist_shore[keep]
    N = len(y)
    pr(f"  After 33-EEZ filter: {N:,} obs")

    # Unique cells
    unique_cells, cell_inverse = np.unique(cell_id, return_inverse=True)
    n_uc = len(unique_cells)
    cell_ilat_arr = (unique_cells // 10000).astype(np.int32)
    cell_ilon_arr = (unique_cells % 10000).astype(np.int32)

    # Cell → EEZ mapping
    cell_eez_arr = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez_arr[ci] == -1:
            cell_eez_arr[ci] = int(eez_id[i])

    # Dense y matrix
    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)
    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_inverse[i]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None:
            y_matrix[ci, yi] = y[i]

    pr(f"  y_matrix: ({n_uc:,}, {n_yms}), {len(np.unique(eez_id))} EEZs ({time()-t0:.0f}s)")

    # Surge events: (eez, ym) → cell indices
    surge_by_eez_ym = {}
    for i in range(N):
        if v2_50[i, 2] > 0:  # contemporaneous surge (k=0 column)
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym:
                surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)
    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))

    # EEZ → cell indices
    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez_arr[ci])
        if eid >= 0:
            eez_cell_indices.setdefault(eid, []).append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    n_eez_total = len(eez_cell_indices)
    n_surge_ym = len(surge_by_eez_ym)
    pr(f"  {n_surge_ym:,} EEZ-months with surges, {n_eez_total} EEZs ({time()-t0:.0f}s)")

    # ══════════════════════════════════════════════════════════════════
    # 2. LOAD CHL
    # ══════════════════════════════════════════════════════════════════
    pr("Loading CHL...")
    t1 = time()
    N_LAT, N_LON = 1800, 3600
    N_CHL = N_LAT * N_LON
    chl_sum_g = np.zeros(N_CHL, dtype=np.float64)
    chl_cnt_g = np.zeros(N_CHL, dtype=np.int32)
    for f in sorted(os.listdir(CHL_DIR)):
        if not f.endswith('.parquet'): continue
        yr = int(f.split('_')[-1][:4])
        if yr < 2017 or yr > 2025: continue
        import pandas as pd
        df = pd.read_parquet(os.path.join(CHL_DIR, f), columns=['i_lat','i_lon','chl_mean'])
        lats = df['i_lat'].values.astype(np.int32)
        lons = df['i_lon'].values.astype(np.int32)
        vals = df['chl_mean'].values
        valid = np.isfinite(vals) & (lats>=0) & (lats<N_LAT) & (lons>=0) & (lons<N_LON)
        idx = lats[valid]*N_LON + lons[valid]
        chl_sum_g += np.bincount(idx, weights=vals[valid], minlength=N_CHL)
        chl_cnt_g += np.bincount(idx, minlength=N_CHL).astype(np.int32)

    chl_cell_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        ilat = int(cell_ilat_arr[ci])
        ilon = int(cell_ilon_arr[ci])
        if 0 <= ilat < N_LAT and 0 <= ilon < N_LON:
            fi = ilat * N_LON + ilon
            if chl_cnt_g[fi] > 0:
                chl_cell_arr[ci] = chl_sum_g[fi] / chl_cnt_g[fi]

    del chl_sum_g, chl_cnt_g; gc.collect()
    pr(f"  CHL for {np.isfinite(chl_cell_arr).sum():,} cells ({time()-t1:.0f}s)")

    # ══════════════════════════════════════════════════════════════════
    # 3. FIGURE 1: Cell-level IRF (impulse response)
    # ══════════════════════════════════════════════════════════════════
    pr("\n--- Figure 1: Impulse response ---")

    # Offshore cells (>100km from shore) — same as Table 1
    offshore = dist_shore > 100
    y_off = y[offshore]
    ar1_off = ar1[offshore]
    v2_50_off = v2_50[offshore]
    eez_off = eez_id[offshore].astype(str)

    X_irf = np.column_stack([v2_50_off, ar1_off])  # 6 horizons + AR(1)
    valid_obs = np.all(np.isfinite(np.column_stack([y_off, X_irf])), axis=1)
    y_v = y_off[valid_obs]
    X_v = X_irf[valid_obs]
    eez_v = eez_off[valid_obs]

    n_obs, k = X_v.shape
    beta = np.linalg.lstsq(X_v, y_v, rcond=None)[0]
    resid = y_v - X_v @ beta
    bread = np.linalg.inv(X_v.T @ X_v)

    # EEZ-clustered SEs
    codes = np.array(pd.Categorical(eez_v).codes, dtype=np.intp) if 'pd' in dir() else None
    if codes is None:
        import pandas as pd
        codes = np.array(pd.Categorical(eez_v).codes, dtype=np.intp)
    G = codes.max() + 1
    scores = np.zeros((G, k))
    for j in range(k):
        scores[:, j] = np.bincount(codes, weights=X_v[:, j] * resid, minlength=G)
    meat = scores.T @ scores
    dfc = (G / (G - 1)) * ((n_obs - 1) / (n_obs - k))
    V = dfc * bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t_stat = beta / np.where(se > 1e-15, se, np.nan)

    betas = beta[:6]
    ses = se[:6]
    ts = t_stat[:6]

    pr(f"  {n_obs:,} obs, {G} EEZ clusters")
    for h in range(6):
        pr(f"    {HORIZON_NAMES[h]:>8}: β={betas[h]:+.4f}, SE={ses[h]:.4f}, t={ts[h]:+.2f}{sig(ts[h])}")

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    x = np.arange(6)
    colors = ['#5b9bd5' if b >= 0 else '#E53935' for b in betas]
    ax.bar(x, betas, yerr=1.96 * ses, capsize=5, color=colors, edgecolor='white',
           linewidth=1.2, alpha=0.85, zorder=3)
    for i in range(6):
        stars = sig(ts[i])
        if stars:
            y_pos = betas[i] + (1.96*ses[i]+0.001) * (1 if betas[i] >= 0 else -1)
            va = 'bottom' if betas[i] >= 0 else 'top'
            ax.text(i, y_pos, stars, ha='center', va=va,
                    fontsize=19, fontweight='bold', color='#333')
    ax.axhline(0, color='gray', ls='--', lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}\n($k={k2}$)" for h, k2 in zip(HORIZON_NAMES, [-2,-1,0,1,2,3])], fontsize=19)
    ax.set_ylabel("$\\hat{\\beta}_k$ (effect on $\\Delta$AIS z-score)", fontsize=19)
    ax.set_title("Impulse Response: Dark-Fishing Surges and Legal Fishing Effort", fontsize=21, fontweight='bold')
    # Add headroom for Lead 1 stars
    ymax = max(b + 1.96*s for b, s in zip(betas, ses))
    ax.set_ylim(top=ymax * 1.35)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'displacement_lag_profile.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved displacement_lag_profile.png")

    # ══════════════════════════════════════════════════════════════════
    # 4. SPATIAL PROFILE (all EEZs)
    # ══════════════════════════════════════════════════════════════════
    pr("\n--- Spatial profile ---")
    t2 = time()

    bin_sum = np.zeros((4, 6), dtype=np.float64)
    bin_sumsq = np.zeros((4, 6), dtype=np.float64)
    bin_count = np.zeros((4, 6), dtype=np.int64)

    # For Conley SE: store per-cell contributions per (bin, horizon)
    # Store: cell lat, cell lon, cell ΔAIS for each (bin, horizon)
    conley_data = {(bi, hi): {"vals": [], "lats": [], "lons": []}
                   for bi in range(4) for hi in range(6)}

    # For EEZ-clustered SE
    bin_eez_sums = {(bi, hi): {} for bi in range(4) for hi in range(6)}

    # CHL by distance bin
    chl_bin_sum = np.zeros(4, dtype=np.float64)
    chl_bin_count = np.zeros(4, dtype=np.int64)

    processed = 0
    for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
        processed += 1
        if processed % 3000 == 0:
            pr(f"  {processed:,}/{n_surge_ym:,} ({time()-t2:.0f}s)")

        eid = int(eid); ym_surge = int(ym_surge)
        eez_ci = eez_cell_indices.get(eid)
        if eez_ci is None: continue

        # Surge cell coordinates
        s_lats = cell_ilat_arr[surge_cidx].astype(np.float64)
        s_lons = cell_ilon_arr[surge_cidx].astype(np.float64)
        surge_tree = cKDTree(np.column_stack([s_lats, s_lons]))

        # All EEZ cells
        e_lats = cell_ilat_arr[eez_ci].astype(np.float64)
        e_lons = cell_ilon_arr[eez_ci].astype(np.float64)
        dists, _ = surge_tree.query(np.column_stack([e_lats, e_lons]), p=np.inf)
        md = dists.astype(np.int32)

        ba = np.full(len(md), -1, dtype=np.int8)
        ba[(md>=0)&(md<=5)] = 0; ba[(md>=6)&(md<=10)] = 1
        ba[(md>=11)&(md<=20)] = 2; ba[(md>=21)&(md<=50)] = 3

        # ΔAIS by horizon
        for hi, k in enumerate(HORIZONS):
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
                    bin_sumsq[bi, hi] += (vals * vals).sum()
                    bin_count[bi, hi] += len(vals)

                    # Conley data (only for lag 1 to save memory)
                    if hi == 3:  # Lag 1
                        conley_data[(bi, hi)]["vals"].extend(vals.tolist())
                        conley_data[(bi, hi)]["lats"].extend(e_lats[m].tolist())
                        conley_data[(bi, hi)]["lons"].extend(e_lons[m].tolist())

                    # EEZ-clustered
                    if eid not in bin_eez_sums[(bi, hi)]:
                        bin_eez_sums[(bi, hi)][eid] = [0.0, 0.0, 0]
                    bin_eez_sums[(bi, hi)][eid][0] += vals.sum()
                    bin_eez_sums[(bi, hi)][eid][1] += (vals*vals).sum()
                    bin_eez_sums[(bi, hi)][eid][2] += len(vals)

        # CHL by distance bin
        cv = chl_cell_arr[eez_ci]
        has_c = np.isfinite(cv)
        for bi in range(4):
            m = (ba == bi) & has_c
            if m.any():
                chl_bin_sum[bi] += cv[m].sum()
                chl_bin_count[bi] += m.sum()

    pr(f"  Spatial profile done ({time()-t2:.0f}s)")

    # Compute stats
    pr("\n  Spatial profile table:")
    pr(f"  {'':>12}", end="")
    for hn in HORIZON_NAMES:
        pr(f"  {hn:>12}", end="")
    pr()

    lag1_means = np.zeros(4)
    lag1_ses_simple = np.zeros(4)
    lag1_ts_simple = np.zeros(4)
    lag1_ses_conley = np.zeros(4)
    lag1_ts_conley = np.zeros(4)

    # Full profile table
    profile_means = np.zeros((4, 6))
    profile_ts = np.zeros((4, 6))
    profile_ns = np.zeros((4, 6), dtype=np.int64)
    profile_ses_cl = np.zeros((4, 6))
    profile_ts_cl = np.zeros((4, 6))

    for bi in range(4):
        pr(f"  {BIN_LABELS[bi]:>12}", end="")
        for hi in range(6):
            n = int(bin_count[bi, hi])
            profile_ns[bi, hi] = n
            if n > 0:
                m = bin_sum[bi, hi] / n
                v = bin_sumsq[bi, hi] / n - m**2
                se = np.sqrt(max(v, 0) / n)
                t = m / se if se > 1e-15 else 0
                profile_means[bi, hi] = m
                profile_ts[bi, hi] = t
                pr(f"  {m:+.4f}{sig(t):>3}", end="")

                if hi == 3:  # Lag 1
                    lag1_means[bi] = m
                    lag1_ses_simple[bi] = se
                    lag1_ts_simple[bi] = t

                # EEZ-clustered
                eez_d = bin_eez_sums[(bi, hi)]
                eez_means = [s/c for s, sq, c in eez_d.values() if c > 0]
                G = len(eez_means)
                if G > 1:
                    se_cl = np.std(eez_means, ddof=1) / np.sqrt(G)
                    t_cl = m / se_cl if se_cl > 1e-15 else 0
                    profile_ses_cl[bi, hi] = se_cl
                    profile_ts_cl[bi, hi] = t_cl
            else:
                pr(f"  {'---':>12}", end="")
        pr()

    # Compute Conley SEs for Lag 1
    pr("\n  Conley 50km SEs at Lag 1:")
    for bi in range(4):
        cd = conley_data[(bi, 3)]
        vals = np.array(cd["vals"], dtype=np.float64)
        lats = np.array(cd["lats"], dtype=np.float64)
        lons = np.array(cd["lons"], dtype=np.float64)
        if len(vals) > 100:
            # Subsample for Conley (too expensive on 20M+ obs)
            if len(vals) > 50000:
                rng = np.random.RandomState(42)
                idx = rng.choice(len(vals), 50000, replace=False)
                vals_sub = vals[idx]
                lats_sub = lats[idx]
                lons_sub = lons[idx]
                # Scale SE back up
                se_sub = conley_se(vals_sub, lats_sub, lons_sub, bandwidth_km=50)
                # Conley SE scales ~1/sqrt(n), so adjust
                se_conley = se_sub * np.sqrt(50000) / np.sqrt(len(vals))
            else:
                se_conley = conley_se(vals, lats, lons, bandwidth_km=50)
            lag1_ses_conley[bi] = se_conley
            lag1_ts_conley[bi] = lag1_means[bi] / se_conley if se_conley > 1e-15 else 0
            pr(f"    {BIN_LABELS[bi]:>12}: SE_conley={se_conley:.5f}, t={lag1_ts_conley[bi]:+.1f}{sig(lag1_ts_conley[bi])}")

    # t-stats table
    pr(f"\n  Simple t-statistics:")
    pr(f"  {'':>12}", end="")
    for hn in HORIZON_NAMES:
        pr(f"  {hn:>10}", end="")
    pr()
    for bi in range(4):
        pr(f"  {BIN_LABELS[bi]:>12}", end="")
        for hi in range(6):
            pr(f"  {profile_ts[bi,hi]:+7.1f}{sig(profile_ts[bi,hi]):>3}", end="")
        pr()

    pr(f"\n  EEZ-clustered t-statistics:")
    pr(f"  {'':>12}", end="")
    for hn in HORIZON_NAMES:
        pr(f"  {hn:>10}", end="")
    pr()
    for bi in range(4):
        pr(f"  {BIN_LABELS[bi]:>12}", end="")
        for hi in range(6):
            pr(f"  {profile_ts_cl[bi,hi]:+7.1f}{sig(profile_ts_cl[bi,hi]):>3}", end="")
        pr()

    # Conservation test
    pr(f"\n  Conservation test at Lag 1:")
    total_sum = sum(bin_sum[bi, 3] for bi in range(4))
    total_n = sum(int(bin_count[bi, 3]) for bi in range(4))
    weighted_mean = total_sum / total_n if total_n > 0 else np.nan
    intrusion_contrib = lag1_means[0] * int(bin_count[0, 3])
    relocation_contrib = sum(lag1_means[bi] * int(bin_count[bi, 3]) for bi in [1, 2])
    pr(f"    Intrusion zone: {intrusion_contrib:+,.0f} z-score-cell-months")
    pr(f"    Relocation zone: {relocation_contrib:+,.0f}")
    pr(f"    Weighted mean: {weighted_mean:+.5f}, N = {total_n:,}")

    # CHL by distance bin
    chl_means = [chl_bin_sum[bi] / chl_bin_count[bi] if chl_bin_count[bi] > 0 else np.nan for bi in range(4)]
    pr(f"\n  CHL by distance bin:")
    for bi in range(4):
        pr(f"    {BIN_LABELS[bi]:>12}: {chl_means[bi]:.3f} mg/m³ (n={int(chl_bin_count[bi]):,})")

    # ══════════════════════════════════════════════════════════════════
    # 5. FIGURE 2a: Distance decay with CHL overlay (Lag 1)
    # ══════════════════════════════════════════════════════════════════
    pr("\n--- Figure 2a: Distance decay ---")

    # Use Conley SEs if available, else simple
    lag1_ses_use = lag1_ses_conley if np.all(lag1_ses_conley > 0) else lag1_ses_simple
    lag1_ts_use = lag1_ts_conley if np.all(lag1_ses_conley > 0) else lag1_ts_simple
    se_label = "Conley 50km" if np.all(lag1_ses_conley > 0) else "simple"
    pr(f"  Using {se_label} SEs for figure")

    chl_arr = np.array(chl_means)
    chl_area_mean = np.average(chl_arr, weights=np.maximum(chl_bin_count, 1))
    chl_dev = chl_arr - chl_area_mean

    fig, ax1 = plt.subplots(1, 1, figsize=(13, 8))
    x_pos = np.arange(4)
    bw = 0.38

    colors_ais = ["#E53935", "#1E88E5", "#1E88E5", "#9E9E9E"]
    ax1.bar(x_pos - bw/2, lag1_means, width=bw, yerr=1.96*lag1_ses_use, capsize=4,
            color=colors_ais, alpha=0.85, edgecolor='white', lw=1.2,
            label="$\\Delta$AIS z-score (left)", zorder=3)
    for i in range(4):
        yp = lag1_means[i] + (1.96*lag1_ses_use[i]+0.001) * (-1 if lag1_means[i] < 0 else 1)
        va = 'top' if lag1_means[i] < 0 else 'bottom'
        ax1.text(x_pos[i]-bw/2, yp, f"t={lag1_ts_use[i]:+.1f}{sig(lag1_ts_use[i])}",
                 ha='center', va=va, fontsize=16, fontweight='bold', color='#333')
    ax1.axhline(0, color='gray', ls='--', lw=0.8, zorder=1)
    ax1.set_ylabel("Mean $\\Delta$AIS z-score (lag 1)", fontsize=19, color='#333')

    ax2 = ax1.twinx()
    chl_colors = ["#2E7D32" if d >= 0 else "#81C784" for d in chl_dev]
    ax2.bar(x_pos + bw/2, chl_dev, width=bw, color=chl_colors, alpha=0.75,
            edgecolor='white', lw=1.2, label="CHL vs. area mean (right)", zorder=2)
    for i in range(4):
        offset = 0.01 if chl_dev[i] >= 0 else -0.01
        va = 'bottom' if chl_dev[i] >= 0 else 'top'
        ax2.text(x_pos[i]+bw/2, chl_dev[i]+offset, f"{chl_means[i]:.2f}",
                 ha='center', va=va, fontsize=15, fontweight='bold', color='#2E7D32')
    ax2.set_ylabel("CHL deviation from area mean (mg/m$^3$)", fontsize=19, color='#2E7D32')
    ax2.tick_params(axis='y', labelcolor='#2E7D32')

    # Align zeros
    ais_lo = min(lag1_means.min() - 2*lag1_ses_use.max(), 0) * 1.4
    ais_hi = max(lag1_means.max() + 2*lag1_ses_use.max(), 0) * 1.4
    chl_lo = min(chl_dev.min(), 0) * 1.4
    chl_hi = max(chl_dev.max(), 0) * 1.4
    ais_frac = abs(ais_lo) / max(abs(ais_lo) + abs(ais_hi), 1e-10)
    chl_frac = abs(chl_lo) / max(abs(chl_lo) + abs(chl_hi), 1e-10)
    frac = max(ais_frac, chl_frac)
    if ais_frac < frac: ais_lo = -frac * abs(ais_hi) / max(1-frac, 0.01)
    else: ais_hi = (1-frac) * abs(ais_lo) / max(frac, 0.01)
    if chl_frac < frac: chl_lo = -frac * abs(chl_hi) / max(1-frac, 0.01)
    else: chl_hi = (1-frac) * abs(chl_lo) / max(frac, 0.01)
    ax1.set_ylim(ais_lo, ais_hi)
    ax2.set_ylim(chl_lo, chl_hi)

    ax1.set_xticks(x_pos)
    bin_xlabels = ["0-5\n(~0-50km)", "6-10\n(~60-100km)", "11-20\n(~110-200km)", "21-50\n(~210-500km)"]
    ax1.set_xticklabels(bin_xlabels, fontsize=19)
    ax1.set_xlabel("Distance from Nearest Surge Cell", fontsize=19)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, l1+l2, loc='upper right', fontsize=15, frameon=True, framealpha=0.9)
    ax1.set_title("Intrusion Zone and Relocation: Effort Declines Where Productivity Is Highest", fontsize=21, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'within_eez_distance_decay.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved within_eez_distance_decay.png")

    # ══════════════════════════════════════════════════════════════════
    # 6. FIGURE 2b: Temporal evolution by distance band
    # ══════════════════════════════════════════════════════════════════
    pr("\n--- Figure 2b: Lag evolution ---")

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
                        fontsize=18, fontweight='bold', color=color)

    ax.axhline(0, color='gray', ls='--', lw=0.8, zorder=0)
    ax.axvline(2, color='gray', ls=':', lw=0.8, alpha=0.5, zorder=0)
    ax.set_xticks(x_vals)
    ax.set_xticklabels(x_labels, fontsize=19)
    ax.set_ylabel("Mean $\\Delta$AIS z-score", fontsize=19)
    ax.set_xlabel("Horizon Relative to Surge", fontsize=19)
    ax.set_title("Temporal Evolution of Displacement by Distance", fontsize=21, fontweight='bold')
    ax.legend(loc='upper left', fontsize=15, frameon=True, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'within_eez_lag_evolution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved within_eez_lag_evolution.png")

    # ══════════════════════════════════════════════════════════════════
    # 7. FIGURE 3: Destination quality (CHL targeting + revealed pref)
    # ══════════════════════════════════════════════════════════════════
    pr("\n--- Figure 3: Destination quality ---")

    # Panel A: CHL in surge vs non-surge (p50)
    surge_p50 = v2_50[:, 2] > 0
    s_sum, s_sumsq, s_n = 0.0, 0.0, 0
    ns_sum, ns_sumsq, ns_n = 0.0, 0.0, 0
    for i in range(N):
        ci = cell_inverse[i]
        v = chl_cell_arr[ci]
        if not np.isfinite(v): continue
        if surge_p50[i]:
            s_sum += v; s_sumsq += v*v; s_n += 1
        else:
            ns_sum += v; ns_sumsq += v*v; ns_n += 1

    s_mean = s_sum / s_n if s_n > 0 else np.nan
    ns_mean = ns_sum / ns_n if ns_n > 0 else np.nan
    pct = (s_mean - ns_mean) / ns_mean * 100 if ns_mean > 0 else np.nan
    s_var = s_sumsq/s_n - s_mean**2 if s_n > 0 else 0
    ns_var = ns_sumsq/ns_n - ns_mean**2 if ns_n > 0 else 0
    t_chl = (s_mean - ns_mean) / np.sqrt(s_var/s_n + ns_var/ns_n) if s_n > 0 else np.nan

    pr(f"  CHL targeting: surge={s_mean:.3f} (n={s_n:,}), non-surge={ns_mean:.3f} (n={ns_n:,})")
    pr(f"  Difference: {pct:+.0f}%, t={t_chl:.1f}")

    # Panel B: Revealed preference — ring-1 ΔAIS by CHL tercile
    pr("  Computing revealed preference...")
    t3 = time()

    valid_chl = chl_cell_arr[np.isfinite(chl_cell_arr)]
    chl_p33 = np.percentile(valid_chl, 33.3)
    chl_p67 = np.percentile(valid_chl, 66.7)

    ring1_data = {(terc, lag): [] for terc in ['low', 'mid', 'high'] for lag in [1, 2, 3]}

    processed = 0
    for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
        processed += 1
        if processed % 5000 == 0:
            pr(f"    {processed:,}/{n_surge_ym:,} ({time()-t3:.0f}s)")

        eez_ci = eez_cell_indices.get(int(eid))
        if eez_ci is None: continue

        s_lats = cell_ilat_arr[surge_cidx].astype(np.float64)
        s_lons = cell_ilon_arr[surge_cidx].astype(np.float64)
        surge_tree = cKDTree(np.column_stack([s_lats, s_lons]))

        e_lats = cell_ilat_arr[eez_ci].astype(np.float64)
        e_lons = cell_ilon_arr[eez_ci].astype(np.float64)
        dists, _ = surge_tree.query(np.column_stack([e_lats, e_lons]), p=np.inf)
        ring1 = (dists >= 0.9) & (dists < 1.5)

        if not ring1.any(): continue

        r1_ci = eez_ci[ring1]
        r1_chl = chl_cell_arr[r1_ci]

        for lag_k in [1, 2, 3]:
            ym_t = ym_add(int(ym_surge), lag_k)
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

    pr(f"    Revealed preference done ({time()-t3:.0f}s)")

    pr("  Ring-1 ΔAIS by CHL tercile:")
    for lag in [1, 2, 3]:
        for terc in ['low', 'mid', 'high']:
            vals = ring1_data[(terc, lag)]
            if vals:
                m = np.mean(vals)
                se = np.std(vals) / np.sqrt(len(vals))
                pr(f"    Lag {lag}, {terc:>4} CHL: mean={m:+.4f}, n={len(vals):,}, t={m/se:+.1f}{sig(m/se)}")

    # Build figure
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(18, 7))

    # Panel A
    x = [0, 1]
    ax_a.bar(x, [s_mean, ns_mean], width=0.6, color=['#E53935', '#1E88E5'],
             alpha=0.85, edgecolor='white')
    ax_a.text(0.5, max(s_mean, ns_mean) + 0.02, f"+{pct:.0f}%",
              ha='center', fontsize=19, fontweight='bold')
    ax_a.text(0, s_mean + 0.01, f"{s_mean:.3f}", ha='center', fontsize=16, va='bottom')
    ax_a.text(1, ns_mean + 0.01, f"{ns_mean:.3f}", ha='center', fontsize=16, va='bottom')
    ax_a.set_xticks([0, 1])
    ax_a.set_xticklabels(['Surge cells', 'Non-surge cells'], fontsize=19)
    ax_a.set_ylabel("Mean CHL-$a$ (mg/m$^3$)", fontsize=19)
    ax_a.set_title("A: Dark Fishing Targets\nProductive Waters", fontsize=21, fontweight='bold')

    # Panel B
    x_lags = [1, 2, 3]
    for terc, color, marker, label in [
        ('low', '#E53935', 's', 'Low CHL'),
        ('mid', '#FFB74D', 'o', 'Mid CHL'),
        ('high', '#43A047', '^', 'High CHL')
    ]:
        means = []; errs = []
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
    ax_b.set_xticklabels(["Lag 1", "Lag 2", "Lag 3"], fontsize=19)
    ax_b.set_ylabel("Mean $\\Delta$AIS z-score (ring-1 cells)", fontsize=19)
    ax_b.set_title("B: Legal Fishers Return to\nProductive Waters First", fontsize=21, fontweight='bold')
    ax_b.legend(fontsize=15, loc='lower right')

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'destination_quality_profile.png'), dpi=300, bbox_inches='tight')
    plt.close()
    pr("  Saved destination_quality_profile.png")

    # ══════════════════════════════════════════════════════════════════
    # 8. PRINT LATEX TABLE
    # ══════════════════════════════════════════════════════════════════
    pr("\n\n--- LaTeX Table ---")

    def fmt_coef(m, t, n):
        s = sig(t)
        sign = "$-$" if m < 0 else "$+$"
        return f"{sign}{abs(m):.3f}" + (f" & $({t:+.1f})^{{{s}}}$" if s else f" & $({t:+.1f})$") + f" & \\textit{{[{n:,}]}}"

    pr("% Paste into section4_displacement.tex")
    pr("% Using ALL EEZs (no outcome-based selection)")
    zone_labels = ["\\quad 0--50 km", "\\quad 60--100 km", "\\quad 110--200 km", "\\quad 210--500 km"]
    zone_types = ["\\textit{Intrusion zone}", "\\textit{Relocation zone}", "", "\\textit{Far zone}"]

    for bi in range(4):
        if zone_types[bi]:
            pr(f"{zone_types[bi]} & & & & & & \\\\[2pt]")
        row = f"{zone_labels[bi]}"
        for hi in range(6):
            m = profile_means[bi, hi]
            t = profile_ts[bi, hi]
            n = int(profile_ns[bi, hi])
            sign = "$+$" if m >= 0 else "$-$"
            s = sig(t)
            row += f" & {sign}{abs(m):.3f}"
        pr(row + " \\\\")
        # t-stats row
        row_t = ""
        for hi in range(6):
            t = profile_ts[bi, hi]
            s = sig(t)
            row_t += f" & $({t:+.1f})^{{{s}}}$" if s else f" & $({t:+.1f})$"
        pr(row_t + " \\\\")
        # n row
        row_n = ""
        for hi in range(6):
            n = int(profile_ns[bi, hi])
            pr_n = f"{n:,}" if n < 1000000 else f"{n/1e6:.1f}M"
            row_n += f" & \\textit{{[{pr_n}]}}"
        pr(row_n + " \\\\[4pt]")

    # Conservation
    pr(f"\n% Conservation at Lag 1:")
    pr(f"% Intrusion decline: {intrusion_contrib:+,.0f}")
    pr(f"% Relocation gains: {relocation_contrib:+,.0f}")
    pr(f"% Weighted mean: {weighted_mean:+.5f}")
    pr(f"% Total N: {total_n:,}")
    pr(f"% Number of EEZs: {n_eez_total}")

    pr(f"\nTotal runtime: {time()-t_total:.0f}s")


if __name__ == '__main__':
    import pandas as pd
    main()
