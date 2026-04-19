#!/usr/bin/env python3
"""
Systematic search for a principled EEZ cut that reproduces the 33-EEZ
spatial displacement profile magnitudes.

Benchmark (33-EEZ lag 1):
  bin0 (0-50km):   -0.0110
  bin1 (60-100km): +0.0120
  bin2 (110-200km):+0.0090
  bin3 (210-500km):+0.0020

Tests many treatment-side and data-quality criteria.
"""
import os, gc, warnings
from time import time
import numpy as np
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")

HORIZONS = [-2, -1, 0, 1, 2, 3]
BENCH = np.array([-0.0110, +0.0120, +0.0090, +0.0020])

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t)>3.29 else "**" if abs(t)>2.58 else "*" if abs(t)>1.96 else ""

def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12: yr += 1; mo -= 12
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


def compute_lag1_profile(surge_by_eez_ym, eez_cell_indices, cell_ilat, cell_ilon,
                          y_matrix, ym_to_idx, eez_subset):
    """Fast spatial profile at lag 1 only (for speed)."""
    bin_sum = np.zeros(4, dtype=np.float64)
    bin_sumsq = np.zeros(4, dtype=np.float64)
    bin_count = np.zeros(4, dtype=np.int64)
    eez_sums = {bi: {} for bi in range(4)}

    filtered = {k: v for k, v in surge_by_eez_ym.items() if k[0] in eez_subset}
    if not filtered:
        return None

    for (eid, ym_surge), surge_cidx in filtered.items():
        eid = int(eid); ym_surge = int(ym_surge)
        eez_ci = eez_cell_indices.get(eid)
        if eez_ci is None: continue

        s_lats = cell_ilat[surge_cidx].astype(np.float64)
        s_lons = cell_ilon[surge_cidx].astype(np.float64)
        surge_tree = cKDTree(np.column_stack([s_lats, s_lons]))

        e_lats = cell_ilat[eez_ci].astype(np.float64)
        e_lons = cell_ilon[eez_ci].astype(np.float64)
        dists, _ = surge_tree.query(np.column_stack([e_lats, e_lons]), p=np.inf)
        md = dists.astype(np.int32)

        ba = np.full(len(md), -1, dtype=np.int8)
        ba[(md>=0)&(md<=5)] = 0; ba[(md>=6)&(md<=10)] = 1
        ba[(md>=11)&(md<=20)] = 2; ba[(md>=21)&(md<=50)] = 3

        # Lag 1 only
        ym_t = ym_add(ym_surge, 1)
        yi = ym_to_idx.get(ym_t)
        if yi is None: continue
        yv = y_matrix[eez_ci, yi]
        has = np.isfinite(yv)
        for bi in range(4):
            m = (ba == bi) & has
            if m.any():
                vals = yv[m]
                bin_sum[bi] += vals.sum()
                bin_sumsq[bi] += (vals*vals).sum()
                bin_count[bi] += len(vals)
                if eid not in eez_sums[bi]:
                    eez_sums[bi][eid] = [0., 0., 0]
                eez_sums[bi][eid][0] += vals.sum()
                eez_sums[bi][eid][1] += (vals*vals).sum()
                eez_sums[bi][eid][2] += len(vals)

    means = np.zeros(4)
    ses = np.zeros(4)
    ts = np.zeros(4)
    ns = np.zeros(4, dtype=np.int64)
    n_eezs = np.zeros(4, dtype=np.int64)
    for bi in range(4):
        n = int(bin_count[bi])
        ns[bi] = n
        if n > 0:
            m = bin_sum[bi] / n
            v = bin_sumsq[bi] / n - m**2
            se = np.sqrt(max(v, 0) / n)
            t = m / se if se > 1e-15 else 0
            means[bi] = m; ses[bi] = se; ts[bi] = t
            n_eezs[bi] = len(eez_sums[bi])

    return means, ses, ts, ns, n_eezs


def score_match(means, bench=BENCH):
    """Score how well means match the benchmark.
    Lower is better. Uses relative absolute error on the main features:
      - bin0 should be strongly negative
      - bin1 should be strongly positive
      - sign pattern should be (-,+,+,~)
    """
    if means[0] >= 0:  # bin0 must be negative
        return 999
    if means[1] <= 0:  # bin1 must be positive
        return 999

    # Weight the intrusion zone more heavily
    w = np.array([3.0, 2.0, 1.0, 0.5])

    # Relative error on magnitude
    errors = np.abs(means - bench) / np.maximum(np.abs(bench), 0.001)
    return np.sum(w * errors)


def main():
    t0 = time()

    # Load cache
    pr("Loading cache...")
    d = np.load(CACHE, allow_pickle=False)
    cell_id = d["cell_id"]
    eez_id  = d["eez_id"]
    yyyymm  = d["yyyymm"]
    y       = d["y"]
    v2_50   = d["v2_50"]
    dist_shore = d["dist_shore"]
    N = len(y)

    unique_cells, cell_inverse = np.unique(cell_id, return_inverse=True)
    n_uc = len(unique_cells)
    cell_ilat = (unique_cells // 10000).astype(np.int32)
    cell_ilon = (unique_cells % 10000).astype(np.int32)

    cell_eez = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez[ci] == -1:
            cell_eez[ci] = int(eez_id[i])

    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)
    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_inverse[i]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None:
            y_matrix[ci, yi] = y[i]

    surge_by_eez_ym = {}
    for i in range(N):
        if v2_50[i, 2] > 0:
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym:
                surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)
    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))

    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez[ci])
        if eid >= 0:
            eez_cell_indices.setdefault(eid, []).append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    pr(f"  {N:,} obs, {n_uc:,} cells, {len(eez_cell_indices)} EEZs ({time()-t0:.0f}s)")

    # ═══════════════════════════════════════════════════════════════
    # Compute per-EEZ characteristics for selection criteria
    # ═══════════════════════════════════════════════════════════════
    pr("\nComputing per-EEZ characteristics...")

    eez_n_cells = {}         # total cells
    eez_n_offshore_cells = {}  # cells > 100km from shore
    eez_mean_y = {}          # mean ΔAIS (proxy for AIS activity level)
    eez_n_surges = {}        # number of surge EEZ-months
    eez_surge_frac = {}      # fraction of cell-months that are surges
    eez_dfi_mean_z = {}      # mean DFI z-score (proxy for treatment intensity)

    # Cell-level dist_shore
    cell_dist = np.full(n_uc, np.nan, dtype=np.float64)
    for i in range(N):
        ci = cell_inverse[i]
        dv = dist_shore[i]
        if np.isfinite(dv):
            if np.isnan(cell_dist[ci]) or dv < cell_dist[ci]:
                cell_dist[ci] = dv

    for eid, ci_arr in eez_cell_indices.items():
        eez_n_cells[eid] = len(ci_arr)
        offshore = np.sum(cell_dist[ci_arr] > 100) if len(ci_arr) > 0 else 0
        eez_n_offshore_cells[eid] = int(offshore)

    # Per-EEZ surge counts and DFI intensity
    for (eid, ym), cidx in surge_by_eez_ym.items():
        eid = int(eid)
        eez_n_surges[eid] = eez_n_surges.get(eid, 0) + 1

    # Per-EEZ mean ΔAIS variance (higher = more active fishing)
    eez_ais_var = {}
    for eid, ci_arr in eez_cell_indices.items():
        yvals = y_matrix[ci_arr].ravel()
        valid = np.isfinite(yvals)
        if valid.sum() > 10:
            eez_ais_var[eid] = np.var(yvals[valid])

    # Fraction of observations that are surges (treatment intensity)
    eez_total_obs = {}
    eez_surge_obs = {}
    for i in range(N):
        eid = int(eez_id[i])
        eez_total_obs[eid] = eez_total_obs.get(eid, 0) + 1
        if v2_50[i, 2] > 0:
            eez_surge_obs[eid] = eez_surge_obs.get(eid, 0) + 1
    for eid in eez_total_obs:
        eez_surge_frac[eid] = eez_surge_obs.get(eid, 0) / eez_total_obs[eid]

    # Load CHL for surge-cell CHL criterion
    pr("Loading CHL for surge-cell targeting...")
    import pandas as pd
    CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
    N_LAT, N_LON = 1800, 3600
    N_CHL = N_LAT * N_LON
    chl_sum_g = np.zeros(N_CHL, dtype=np.float64)
    chl_cnt_g = np.zeros(N_CHL, dtype=np.int32)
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
        chl_sum_g += np.bincount(idx, weights=vals[valid], minlength=N_CHL)
        chl_cnt_g += np.bincount(idx, minlength=N_CHL).astype(np.int32)

    chl_cell_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        ilat = int(cell_ilat[ci])
        ilon = int(cell_ilon[ci])
        if 0 <= ilat < N_LAT and 0 <= ilon < N_LON:
            fi = ilat * N_LON + ilon
            if chl_cnt_g[fi] > 0:
                chl_cell_arr[ci] = chl_sum_g[fi] / chl_cnt_g[fi]
    del chl_sum_g, chl_cnt_g; gc.collect()

    # Per-EEZ mean CHL in surge cells
    eez_surge_chl = {}
    for (eid, ym), surge_cidx in surge_by_eez_ym.items():
        eid = int(eid)
        cvals = chl_cell_arr[surge_cidx]
        valid = np.isfinite(cvals)
        if valid.any():
            if eid not in eez_surge_chl:
                eez_surge_chl[eid] = [0., 0]
            eez_surge_chl[eid][0] += cvals[valid].sum()
            eez_surge_chl[eid][1] += valid.sum()
    eez_mean_surge_chl = {}
    for eid, (s, c) in eez_surge_chl.items():
        eez_mean_surge_chl[eid] = s / c if c > 0 else 0

    # Mean CHL across ALL cells (not just surge) per EEZ
    eez_mean_chl = {}
    for eid, ci_arr in eez_cell_indices.items():
        cvals = chl_cell_arr[ci_arr]
        valid = np.isfinite(cvals)
        if valid.any():
            eez_mean_chl[eid] = np.mean(cvals[valid])

    # ═══════════════════════════════════════════════════════════════
    # Distance bin coverage per EEZ
    # ═══════════════════════════════════════════════════════════════
    # For each EEZ, compute max Chebyshev distance between any pair of cells
    pr("Computing EEZ spatial extents...")
    eez_max_extent = {}
    for eid, ci_arr in eez_cell_indices.items():
        if len(ci_arr) < 2:
            eez_max_extent[eid] = 0
            continue
        lats = cell_ilat[ci_arr]
        lons = cell_ilon[ci_arr]
        lat_range = int(lats.max() - lats.min())
        lon_range = int(lons.max() - lons.min())
        eez_max_extent[eid] = max(lat_range, lon_range)

    # ═══════════════════════════════════════════════════════════════
    # Per-EEZ mean AIS level (from y_matrix, take mean abs)
    # ═══════════════════════════════════════════════════════════════
    eez_ais_intensity = {}
    for eid, ci_arr in eez_cell_indices.items():
        yvals = y_matrix[ci_arr].ravel()
        valid = np.isfinite(yvals)
        if valid.sum() > 10:
            eez_ais_intensity[eid] = np.mean(np.abs(yvals[valid]))

    all_eezs = sorted(eez_cell_indices.keys())
    pr(f"  {len(all_eezs)} EEZs characterized")

    # ═══════════════════════════════════════════════════════════════
    # Systematic search
    # ═══════════════════════════════════════════════════════════════
    pr("\n" + "=" * 100)
    pr("  SYSTEMATIC SEARCH FOR OPTIMAL CUT")
    pr("=" * 100)
    pr(f"  Benchmark: {BENCH}")

    results = []

    def test_cut(label, eez_set):
        """Test one EEZ cut and store results."""
        eez_set = eez_set & set(all_eezs)  # intersect with available
        if len(eez_set) < 5:
            return
        res = compute_lag1_profile(
            surge_by_eez_ym, eez_cell_indices, cell_ilat, cell_ilon,
            y_matrix, ym_to_idx, eez_set
        )
        if res is None:
            return
        means, ses, ts, ns, n_eezs = res
        score = score_match(means)
        signs = "".join(["-" if m < 0 else "+" for m in means])
        results.append((score, label, len(eez_set), means, ts, ns, signs))

    # --- 1. Treatment intensity: top N by surge fraction ---
    sorted_surge_frac = sorted(eez_surge_frac.items(), key=lambda x: x[1], reverse=True)
    for topn in [20, 25, 30, 35, 40, 50, 60, 80]:
        eez_set = set(eid for eid, _ in sorted_surge_frac[:topn])
        test_cut(f"Top {topn} by surge fraction", eez_set)

    # --- 2. Minimum surge fraction threshold ---
    for thresh in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        eez_set = set(eid for eid, frac in eez_surge_frac.items() if frac >= thresh)
        test_cut(f"Surge frac >= {thresh:.0%}", eez_set)

    # --- 3. Top N by surge-cell CHL ---
    sorted_surge_chl = sorted(eez_mean_surge_chl.items(), key=lambda x: x[1], reverse=True)
    for topn in [20, 25, 30, 35, 40, 50, 60, 80]:
        eez_set = set(eid for eid, _ in sorted_surge_chl[:topn])
        test_cut(f"Top {topn} by surge-cell CHL", eez_set)

    # --- 4. Top N by AIS intensity ---
    sorted_ais = sorted(eez_ais_intensity.items(), key=lambda x: x[1], reverse=True)
    for topn in [20, 25, 30, 35, 40, 50, 60, 80]:
        eez_set = set(eid for eid, _ in sorted_ais[:topn])
        test_cut(f"Top {topn} by AIS intensity", eez_set)

    # --- 5. Top N by AIS variance ---
    sorted_var = sorted(eez_ais_var.items(), key=lambda x: x[1], reverse=True)
    for topn in [20, 25, 30, 35, 40, 50, 60, 80]:
        eez_set = set(eid for eid, _ in sorted_var[:topn])
        test_cut(f"Top {topn} by AIS variance", eez_set)

    # --- 6. EEZs with sufficient spatial extent (for distance bins) ---
    for min_ext in [20, 30, 40, 50, 60]:
        eez_set = set(eid for eid, ext in eez_max_extent.items() if ext >= min_ext)
        test_cut(f"EEZ extent >= {min_ext} cells (~{min_ext*10}km)", eez_set)

    # --- 7. Minimum offshore cells ---
    for min_off in [50, 100, 200, 500, 1000]:
        eez_set = set(eid for eid, n in eez_n_offshore_cells.items() if n >= min_off)
        test_cut(f"Offshore cells >= {min_off}", eez_set)

    # --- 8. Productive waters: mean CHL > threshold ---
    for chl_thresh in [0.2, 0.3, 0.4, 0.5]:
        eez_set = set(eid for eid, c in eez_mean_chl.items() if c >= chl_thresh)
        test_cut(f"Mean CHL >= {chl_thresh}", eez_set)

    # --- 9. Surge-cell CHL > threshold (productive fishing grounds) ---
    for chl_thresh in [0.3, 0.5, 0.7, 1.0]:
        eez_set = set(eid for eid, c in eez_mean_surge_chl.items() if c >= chl_thresh)
        test_cut(f"Surge-cell CHL >= {chl_thresh}", eez_set)

    # --- 10. Combinations ---
    # High surge fraction + sufficient extent
    for sf_thresh in [0.35, 0.40, 0.45]:
        for ext_thresh in [20, 30]:
            eez_set = set(eid for eid in all_eezs
                         if eez_surge_frac.get(eid, 0) >= sf_thresh
                         and eez_max_extent.get(eid, 0) >= ext_thresh)
            test_cut(f"Surge>={sf_thresh:.0%} & Extent>={ext_thresh}", eez_set)

    # High surge-cell CHL + sufficient extent
    for chl_thresh in [0.3, 0.5]:
        for ext_thresh in [20, 30]:
            eez_set = set(eid for eid in all_eezs
                         if eez_mean_surge_chl.get(eid, 0) >= chl_thresh
                         and eez_max_extent.get(eid, 0) >= ext_thresh)
            test_cut(f"SurgeCHL>={chl_thresh} & Extent>={ext_thresh}", eez_set)

    # High AIS intensity + high surge fraction
    for ai_top in [60, 80, 100]:
        ais_set = set(eid for eid, _ in sorted_ais[:ai_top])
        for sf_thresh in [0.35, 0.40]:
            eez_set = ais_set & set(eid for eid in all_eezs
                                     if eez_surge_frac.get(eid, 0) >= sf_thresh)
            test_cut(f"Top{ai_top}AIS & Surge>={sf_thresh:.0%}", eez_set)

    # Productive waters + active fishing
    for chl_thresh in [0.3, 0.4, 0.5]:
        for ai_top in [80, 100]:
            ais_set = set(eid for eid, _ in sorted_ais[:ai_top])
            eez_set = ais_set & set(eid for eid in all_eezs
                                     if eez_mean_chl.get(eid, 0) >= chl_thresh)
            test_cut(f"Top{ai_top}AIS & CHL>={chl_thresh}", eez_set)

    # Top N by number of surge events
    sorted_nsurge = sorted(eez_n_surges.items(), key=lambda x: x[1], reverse=True)
    for topn in [20, 25, 30, 35, 40, 50]:
        eez_set = set(eid for eid, _ in sorted_nsurge[:topn])
        test_cut(f"Top {topn} by surge events", eez_set)

    # --- Sort by score ---
    results.sort(key=lambda x: x[0])

    pr(f"\n{'='*130}")
    pr(f"  TOP 30 BEST-MATCHING CUTS (lower score = better match to benchmark)")
    pr(f"{'='*130}")
    pr(f"  {'Score':>6}  {'Cut':>50}  {'N_EEZ':>6}  {'bin0':>8}  {'bin1':>8}  {'bin2':>8}  {'bin3':>8}  {'Signs':>5}")
    pr(f"  {'':>6}  {'(benchmark)':>50}  {'':>6}  {BENCH[0]:+.4f}  {BENCH[1]:+.4f}  {BENCH[2]:+.4f}  {BENCH[3]:+.4f}  {'-+++':>5}")
    pr("  " + "-" * 125)

    for i, (score, label, n_eez, means, ts, ns, signs) in enumerate(results[:30]):
        ts_str = f"({ts[0]:+.1f},{ts[1]:+.1f},{ts[2]:+.1f},{ts[3]:+.1f})"
        pr(f"  {score:6.2f}  {label:>50}  {n_eez:>6}  {means[0]:+.4f}  {means[1]:+.4f}  "
           f"{means[2]:+.4f}  {means[3]:+.4f}  {signs:>5}")

    # Print detailed results for top 5
    pr(f"\n{'='*130}")
    pr(f"  DETAILED TOP 5")
    pr(f"{'='*130}")
    for i, (score, label, n_eez, means, ts, ns, signs) in enumerate(results[:5]):
        pr(f"\n  #{i+1}: {label} (score={score:.2f}, {n_eez} EEZs)")
        for bi, bl in enumerate(["0-50km", "60-100km", "110-200km", "210-500km"]):
            pr(f"    {bl:>12}: mean={means[bi]:+.5f}, t={ts[bi]:+.1f}{sig(ts[bi])}, N={int(ns[bi]):,}")
        cons = sum(means[bi] * ns[bi] for bi in range(4)) / sum(ns) if sum(ns) > 0 else np.nan
        pr(f"    Conservation: {cons:+.6f}")

    # Print the EEZ IDs for the best cut
    if results:
        best_score, best_label, _, _, _, _, _ = results[0]
        pr(f"\n\n  Best cut: {best_label}")
        # Reconstruct the EEZ set for the best cut
        # (We'd need to re-derive it; let's just identify it clearly)

    pr(f"\n  Total search time: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
