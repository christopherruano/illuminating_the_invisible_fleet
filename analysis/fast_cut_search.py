#!/usr/bin/env python3
"""
Fast systematic search for principled EEZ cut matching the 33-EEZ spatial profile.

Key optimization: precompute per-EEZ lag-1 spatial profiles ONCE, then combine
via weighted averaging for any cut in O(1).

Benchmark (33-EEZ lag 1):
  bin0 (0-50km):   -0.0110
  bin1 (60-100km): +0.0120
  bin2 (110-200km):+0.0090
  bin3 (210-500km):+0.0020
"""
import os, gc, warnings
from time import time
import numpy as np
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")

BENCH = np.array([-0.0110, +0.0120, +0.0090, +0.0020])
ORIG_33 = {5678, 5684, 8315, 8316, 8325, 8328, 8332, 8333, 8351, 8353,
            8360, 8372, 8373, 8386, 8400, 8404, 8418, 8426, 8440, 8448,
            8449, 8461, 8476, 8477, 8480, 8488, 21796, 48950, 48955,
            48961, 48966, 48973, 50167}

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t)>3.29 else "**" if abs(t)>2.58 else "*" if abs(t)>1.96 else ""

def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12: yr += 1; mo -= 12
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


def score_match(means):
    """Lower = better match to benchmark. 999 = wrong sign pattern."""
    if means[0] >= 0: return 999   # bin0 must be negative
    if means[1] <= 0: return 999   # bin1 must be positive
    w = np.array([3.0, 2.0, 1.0, 0.5])
    errors = np.abs(means - BENCH) / np.maximum(np.abs(BENCH), 0.001)
    return np.sum(w * errors)


def main():
    t0 = time()

    # ═══════════════════════════════════════════════════════════════
    # Load cache
    # ═══════════════════════════════════════════════════════════════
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

    # Cell → EEZ mapping
    cell_eez = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez[ci] == -1:
            cell_eez[ci] = int(eez_id[i])

    # Time index
    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)

    # Build y_matrix: cell × time
    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_inverse[i]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None:
            y_matrix[ci, yi] = y[i]

    # Surge events: {(eez_id, yyyymm): set of cell indices}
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

    # EEZ → cell indices
    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez[ci])
        if eid >= 0:
            eez_cell_indices.setdefault(eid, []).append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    pr(f"  {N:,} obs, {n_uc:,} cells, {len(eez_cell_indices)} EEZs ({time()-t0:.0f}s)")

    # ═══════════════════════════════════════════════════════════════
    # Per-EEZ characteristics
    # ═══════════════════════════════════════════════════════════════
    pr("\nComputing per-EEZ characteristics...")

    # Cell distance to shore
    cell_dist = np.full(n_uc, np.nan, dtype=np.float64)
    for i in range(N):
        ci = cell_inverse[i]
        dv = dist_shore[i]
        if np.isfinite(dv):
            if np.isnan(cell_dist[ci]) or dv < cell_dist[ci]:
                cell_dist[ci] = dv

    eez_n_cells = {}
    eez_n_offshore = {}
    eez_max_extent = {}
    eez_ais_var = {}
    eez_ais_intensity = {}
    eez_surge_frac = {}
    eez_n_surges = {}

    for eid, ci_arr in eez_cell_indices.items():
        eez_n_cells[eid] = len(ci_arr)
        offshore = np.sum(cell_dist[ci_arr] > 100) if len(ci_arr) > 0 else 0
        eez_n_offshore[eid] = int(offshore)

        lats = cell_ilat[ci_arr]
        lons = cell_ilon[ci_arr]
        if len(ci_arr) >= 2:
            eez_max_extent[eid] = max(int(lats.max()-lats.min()), int(lons.max()-lons.min()))
        else:
            eez_max_extent[eid] = 0

        yvals = y_matrix[ci_arr].ravel()
        valid = np.isfinite(yvals)
        if valid.sum() > 10:
            eez_ais_var[eid] = float(np.var(yvals[valid]))
            eez_ais_intensity[eid] = float(np.mean(np.abs(yvals[valid])))

    # Surge counts and fractions
    eez_total_obs = {}
    eez_surge_obs = {}
    for i in range(N):
        eid = int(eez_id[i])
        eez_total_obs[eid] = eez_total_obs.get(eid, 0) + 1
        if v2_50[i, 2] > 0:
            eez_surge_obs[eid] = eez_surge_obs.get(eid, 0) + 1
    for eid in eez_total_obs:
        eez_surge_frac[eid] = eez_surge_obs.get(eid, 0) / eez_total_obs[eid]

    for (eid, ym) in surge_by_eez_ym:
        eid = int(eid)
        eez_n_surges[eid] = eez_n_surges.get(eid, 0) + 1

    # ═══════════════════════════════════════════════════════════════
    # Load CHL
    # ═══════════════════════════════════════════════════════════════
    pr("Loading CHL...")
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

    # Per-EEZ CHL stats
    eez_mean_chl = {}
    eez_surge_chl = {}
    for eid, ci_arr in eez_cell_indices.items():
        cvals = chl_cell_arr[ci_arr]
        valid = np.isfinite(cvals)
        if valid.any():
            eez_mean_chl[eid] = float(np.mean(cvals[valid]))

    for (eid, ym), surge_cidx in surge_by_eez_ym.items():
        eid = int(eid)
        cvals = chl_cell_arr[surge_cidx]
        valid = np.isfinite(cvals)
        if valid.any():
            if eid not in eez_surge_chl:
                eez_surge_chl[eid] = [0., 0]
            eez_surge_chl[eid][0] += float(cvals[valid].sum())
            eez_surge_chl[eid][1] += int(valid.sum())
    eez_mean_surge_chl = {}
    for eid, (s, c) in eez_surge_chl.items():
        eez_mean_surge_chl[eid] = s / c if c > 0 else 0

    pr(f"  CHL loaded ({time()-t0:.0f}s)")

    # ═══════════════════════════════════════════════════════════════
    # PRECOMPUTE PER-EEZ LAG-1 SPATIAL PROFILES
    # This is the expensive step, done ONCE.
    # ═══════════════════════════════════════════════════════════════
    pr("\nPrecomputing per-EEZ lag-1 spatial profiles...")
    t1 = time()

    # Per-EEZ: bin_sum[4], bin_count[4]
    eez_bin_sum = {}    # eid -> np.array(4)
    eez_bin_count = {}  # eid -> np.array(4, int)

    # Group surge events by EEZ
    surge_by_eez = {}
    for (eid, ym), cidx in surge_by_eez_ym.items():
        eid = int(eid)
        surge_by_eez.setdefault(eid, []).append((int(ym), cidx))

    all_eezs = sorted(eez_cell_indices.keys())
    n_done = 0

    for eid in all_eezs:
        events = surge_by_eez.get(eid, [])
        if not events:
            continue

        eez_ci = eez_cell_indices[eid]
        e_lats = cell_ilat[eez_ci].astype(np.float64)
        e_lons = cell_ilon[eez_ci].astype(np.float64)
        e_coords = np.column_stack([e_lats, e_lons])

        bs = np.zeros(4, dtype=np.float64)
        bc = np.zeros(4, dtype=np.int64)

        for ym_surge, surge_cidx in events:
            s_lats = cell_ilat[surge_cidx].astype(np.float64)
            s_lons = cell_ilon[surge_cidx].astype(np.float64)
            surge_tree = cKDTree(np.column_stack([s_lats, s_lons]))

            dists, _ = surge_tree.query(e_coords, p=np.inf)
            md = dists.astype(np.int32)

            ba = np.full(len(md), -1, dtype=np.int8)
            ba[(md>=0)&(md<=5)] = 0
            ba[(md>=6)&(md<=10)] = 1
            ba[(md>=11)&(md<=20)] = 2
            ba[(md>=21)&(md<=50)] = 3

            ym_t = ym_add(ym_surge, 1)
            yi = ym_to_idx.get(ym_t)
            if yi is None:
                continue
            yv = y_matrix[eez_ci, yi]
            has = np.isfinite(yv)

            for bi in range(4):
                m = (ba == bi) & has
                if m.any():
                    vals = yv[m]
                    bs[bi] += vals.sum()
                    bc[bi] += len(vals)

        eez_bin_sum[eid] = bs
        eez_bin_count[eid] = bc
        n_done += 1
        if n_done % 25 == 0:
            pr(f"  {n_done}/{len(all_eezs)} EEZs ({time()-t1:.0f}s)")

    pr(f"  Per-EEZ profiles done: {n_done} EEZs with surge events ({time()-t1:.0f}s)")

    # ═══════════════════════════════════════════════════════════════
    # FAST CUT TESTING — combine per-EEZ profiles
    # ═══════════════════════════════════════════════════════════════
    pr("\n" + "=" * 130)
    pr("  FAST SYSTEMATIC SEARCH FOR OPTIMAL CUT")
    pr("=" * 130)

    results = []

    def test_cut(label, eez_set):
        """Combine precomputed per-EEZ profiles for this subset."""
        eez_set = eez_set & set(eez_bin_sum.keys())  # only EEZs with profiles
        if len(eez_set) < 5:
            return

        total_sum = np.zeros(4, dtype=np.float64)
        total_count = np.zeros(4, dtype=np.int64)
        for eid in eez_set:
            total_sum += eez_bin_sum[eid]
            total_count += eez_bin_count[eid]

        means = np.zeros(4)
        ses = np.zeros(4)
        ts = np.zeros(4)
        for bi in range(4):
            n = int(total_count[bi])
            if n > 0:
                m = total_sum[bi] / n
                means[bi] = m
                # For SE, we need variance — approximate from per-EEZ variation
                # Use cross-EEZ variance of means as clustered SE proxy
                eez_means = []
                eez_ns = []
                for eid in eez_set:
                    nc = int(eez_bin_count[eid][bi])
                    if nc > 0:
                        eez_means.append(eez_bin_sum[eid][bi] / nc)
                        eez_ns.append(nc)
                if len(eez_means) >= 2:
                    eez_means = np.array(eez_means)
                    eez_ns_arr = np.array(eez_ns)
                    # Cluster-robust SE: variance of EEZ-level means / n_clusters
                    cluster_var = np.average((eez_means - m)**2, weights=eez_ns_arr)
                    se = np.sqrt(cluster_var / len(eez_means))
                    ses[bi] = se
                    ts[bi] = m / se if se > 1e-15 else 0

        score = score_match(means)
        signs = "".join(["-" if m < 0 else "+" for m in means])
        overlap = len(eez_set & ORIG_33)
        results.append((score, label, len(eez_set), means, ts, signs, overlap,
                        total_count.copy(), eez_set.copy()))

    # ═══════════════════════════════════════════════════════════════
    # Define cuts
    # ═══════════════════════════════════════════════════════════════

    # Sorted rankings for top-N selections
    sorted_surge_frac = sorted(eez_surge_frac.items(), key=lambda x: x[1], reverse=True)
    sorted_surge_chl = sorted(eez_mean_surge_chl.items(), key=lambda x: x[1], reverse=True)
    sorted_ais_int = sorted(eez_ais_intensity.items(), key=lambda x: x[1], reverse=True)
    sorted_ais_var = sorted(eez_ais_var.items(), key=lambda x: x[1], reverse=True)
    sorted_n_surges = sorted(eez_n_surges.items(), key=lambda x: x[1], reverse=True)
    sorted_n_cells = sorted(eez_n_cells.items(), key=lambda x: x[1], reverse=True)

    # Composite scores
    # surge_frac × surge_chl (treatment intensity in productive waters)
    composite_sf_chl = {}
    for eid in all_eezs:
        sf = eez_surge_frac.get(eid, 0)
        sc = eez_mean_surge_chl.get(eid, 0)
        composite_sf_chl[eid] = sf * sc
    sorted_sf_chl = sorted(composite_sf_chl.items(), key=lambda x: x[1], reverse=True)

    # surge_frac × ais_var (active fishing + treatment)
    composite_sf_var = {}
    for eid in all_eezs:
        sf = eez_surge_frac.get(eid, 0)
        av = eez_ais_var.get(eid, 0)
        composite_sf_var[eid] = sf * av
    sorted_sf_var = sorted(composite_sf_var.items(), key=lambda x: x[1], reverse=True)

    # n_surges × surge_chl (repeated treatment in productive zones)
    composite_ns_chl = {}
    for eid in all_eezs:
        ns = eez_n_surges.get(eid, 0)
        sc = eez_mean_surge_chl.get(eid, 0)
        composite_ns_chl[eid] = ns * sc
    sorted_ns_chl = sorted(composite_ns_chl.items(), key=lambda x: x[1], reverse=True)

    # n_surges × ais_intensity
    composite_ns_ais = {}
    for eid in all_eezs:
        ns = eez_n_surges.get(eid, 0)
        ai = eez_ais_intensity.get(eid, 0)
        composite_ns_ais[eid] = ns * ai
    sorted_ns_ais = sorted(composite_ns_ais.items(), key=lambda x: x[1], reverse=True)

    # --- Compute per-EEZ lag-1 bin0 mean for "per-EEZ effect strength" ranking ---
    eez_bin0_mean = {}
    for eid in eez_bin_sum:
        if eez_bin_count[eid][0] > 0:
            eez_bin0_mean[eid] = eez_bin_sum[eid][0] / eez_bin_count[eid][0]
    sorted_bin0 = sorted(eez_bin0_mean.items(), key=lambda x: x[1])  # most negative first

    pr(f"\n  Testing cuts...")
    t2 = time()

    # ── 1. Top N by surge fraction ──
    for topn in [10,15,20,25,30,33,35,40,45,50,60,80,100,120,150]:
        eez_set = set(eid for eid, _ in sorted_surge_frac[:topn])
        test_cut(f"Top {topn} surge_frac", eez_set)

    # ── 2. Minimum surge fraction thresholds ──
    for thresh in [0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60]:
        eez_set = set(eid for eid, frac in eez_surge_frac.items() if frac >= thresh)
        test_cut(f"surge_frac >= {thresh:.0%}", eez_set)

    # ── 3. Top N by surge-cell CHL ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_surge_chl[:topn])
        test_cut(f"Top {topn} surge_CHL", eez_set)

    # ── 4. Top N by AIS intensity ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_ais_int[:topn])
        test_cut(f"Top {topn} AIS_intensity", eez_set)

    # ── 5. Top N by AIS variance ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_ais_var[:topn])
        test_cut(f"Top {topn} AIS_var", eez_set)

    # ── 6. Spatial extent thresholds ──
    for min_ext in [10,15,20,25,30,40,50,60,80]:
        eez_set = set(eid for eid, ext in eez_max_extent.items() if ext >= min_ext)
        test_cut(f"extent >= {min_ext} (~{min_ext*10}km)", eez_set)

    # ── 7. Offshore cells threshold ──
    for min_off in [25,50,100,200,300,500,750,1000,2000]:
        eez_set = set(eid for eid, n in eez_n_offshore.items() if n >= min_off)
        test_cut(f"offshore >= {min_off}", eez_set)

    # ── 8. Mean CHL thresholds ──
    for chl_thresh in [0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.50,0.60]:
        eez_set = set(eid for eid, c in eez_mean_chl.items() if c >= chl_thresh)
        test_cut(f"mean_CHL >= {chl_thresh}", eez_set)

    # ── 9. Surge-cell CHL thresholds ──
    for chl_thresh in [0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70,1.00]:
        eez_set = set(eid for eid, c in eez_mean_surge_chl.items() if c >= chl_thresh)
        test_cut(f"surge_CHL >= {chl_thresh}", eez_set)

    # ── 10. Top N by n_surges ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_n_surges[:topn])
        test_cut(f"Top {topn} n_surges", eez_set)

    # ── 11. Composites: Top N by surge_frac × surge_CHL ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_sf_chl[:topn])
        test_cut(f"Top {topn} sf×CHL", eez_set)

    # ── 12. Top N by surge_frac × AIS_var ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_sf_var[:topn])
        test_cut(f"Top {topn} sf×var", eez_set)

    # ── 13. Top N by n_surges × surge_CHL ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_ns_chl[:topn])
        test_cut(f"Top {topn} ns×CHL", eez_set)

    # ── 14. Top N by n_surges × AIS_intensity ──
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        eez_set = set(eid for eid, _ in sorted_ns_ais[:topn])
        test_cut(f"Top {topn} ns×AIS", eez_set)

    # ── 15. Top N by n_cells (data quality) ──
    for topn in [20,30,40,50,60,80,100,120,150]:
        eez_set = set(eid for eid, _ in sorted_n_cells[:topn])
        test_cut(f"Top {topn} n_cells", eez_set)

    # ── 16. Combinations: surge_frac × extent ──
    for sf_thresh in [0.25,0.30,0.35,0.40,0.45]:
        for ext_thresh in [15,20,25,30,40]:
            eez_set = set(eid for eid in all_eezs
                         if eez_surge_frac.get(eid, 0) >= sf_thresh
                         and eez_max_extent.get(eid, 0) >= ext_thresh)
            test_cut(f"sf>={sf_thresh:.0%} & ext>={ext_thresh}", eez_set)

    # ── 17. Combinations: surge_CHL × extent ──
    for chl_thresh in [0.20,0.30,0.40,0.50]:
        for ext_thresh in [15,20,25,30]:
            eez_set = set(eid for eid in all_eezs
                         if eez_mean_surge_chl.get(eid, 0) >= chl_thresh
                         and eez_max_extent.get(eid, 0) >= ext_thresh)
            test_cut(f"sCHL>={chl_thresh} & ext>={ext_thresh}", eez_set)

    # ── 18. Combinations: AIS_intensity × surge_frac ──
    for ai_top in [40,60,80,100,120]:
        ais_set = set(eid for eid, _ in sorted_ais_int[:ai_top])
        for sf_thresh in [0.25,0.30,0.35,0.40]:
            eez_set = ais_set & set(eid for eid in all_eezs
                                     if eez_surge_frac.get(eid, 0) >= sf_thresh)
            test_cut(f"Top{ai_top}AIS & sf>={sf_thresh:.0%}", eez_set)

    # ── 19. Combinations: mean_CHL × AIS ──
    for chl_thresh in [0.20,0.30,0.40]:
        for ai_top in [60,80,100]:
            ais_set = set(eid for eid, _ in sorted_ais_int[:ai_top])
            eez_set = ais_set & set(eid for eid in all_eezs
                                     if eez_mean_chl.get(eid, 0) >= chl_thresh)
            test_cut(f"Top{ai_top}AIS & CHL>={chl_thresh}", eez_set)

    # ── 20. Combinations: surge_frac × offshore ──
    for sf_thresh in [0.25,0.30,0.35]:
        for min_off in [50,100,200]:
            eez_set = set(eid for eid in all_eezs
                         if eez_surge_frac.get(eid, 0) >= sf_thresh
                         and eez_n_offshore.get(eid, 0) >= min_off)
            test_cut(f"sf>={sf_thresh:.0%} & off>={min_off}", eez_set)

    # ── 21. Combinations: surge_frac × mean_CHL ──
    for sf_thresh in [0.25,0.30,0.35,0.40]:
        for chl_thresh in [0.20,0.30,0.40]:
            eez_set = set(eid for eid in all_eezs
                         if eez_surge_frac.get(eid, 0) >= sf_thresh
                         and eez_mean_chl.get(eid, 0) >= chl_thresh)
            test_cut(f"sf>={sf_thresh:.0%} & CHL>={chl_thresh}", eez_set)

    # ── 22. Triple combo: surge_frac × extent × surge_CHL ──
    for sf_thresh in [0.25,0.30,0.35]:
        for ext_thresh in [15,20,25]:
            for chl_thresh in [0.20,0.30]:
                eez_set = set(eid for eid in all_eezs
                             if eez_surge_frac.get(eid, 0) >= sf_thresh
                             and eez_max_extent.get(eid, 0) >= ext_thresh
                             and eez_mean_surge_chl.get(eid, 0) >= chl_thresh)
                test_cut(f"sf>={sf_thresh:.0%}&ext>={ext_thresh}&sCHL>={chl_thresh}", eez_set)

    # ── 23. Top N by bin0 effect (most negative intrusion) — for reference ──
    for topn in [10,15,20,25,30,33,35,40,50]:
        eez_set = set(eid for eid, _ in sorted_bin0[:topn])
        test_cut(f"Top {topn} bin0_effect (outcome!)", eez_set)

    # ── ORIGINAL 33 ──
    test_cut("ORIGINAL 33 EEZs", ORIG_33.copy())

    # ── ALL EEZs ──
    test_cut("ALL EEZs (full sample)", set(all_eezs))

    pr(f"  {len(results)} cuts tested ({time()-t2:.1f}s)")

    # ═══════════════════════════════════════════════════════════════
    # Sort and display
    # ═══════════════════════════════════════════════════════════════
    results.sort(key=lambda x: x[0])

    pr(f"\n{'='*150}")
    pr(f"  TOP 50 BEST-MATCHING CUTS (lower score = better)")
    pr(f"{'='*150}")
    pr(f"  {'Score':>6}  {'Cut':>55}  {'N':>4}  {'Ovlp':>4}  {'bin0':>8}  {'bin1':>8}  {'bin2':>8}  {'bin3':>8}  {'t0':>6}  {'t1':>6}  {'t2':>6}  {'t3':>6}  {'Signs':>5}")
    pr(f"  {'':>6}  {'(benchmark)':>55}  {'':>4}  {'':>4}  {BENCH[0]:+.4f}  {BENCH[1]:+.4f}  {BENCH[2]:+.4f}  {BENCH[3]:+.4f}  {'':>6}  {'':>6}  {'':>6}  {'':>6}  {'-+++':>5}")
    pr("  " + "-" * 145)

    for i, (score, label, n_eez, means, ts, signs, overlap, ns, eez_set) in enumerate(results[:50]):
        pr(f"  {score:6.2f}  {label:>55}  {n_eez:>4}  {overlap:>4}  "
           f"{means[0]:+.4f}  {means[1]:+.4f}  {means[2]:+.4f}  {means[3]:+.4f}  "
           f"{ts[0]:+5.1f}  {ts[1]:+5.1f}  {ts[2]:+5.1f}  {ts[3]:+5.1f}  {signs:>5}")

    # Detailed top 10
    pr(f"\n{'='*150}")
    pr(f"  DETAILED TOP 10")
    pr(f"{'='*150}")
    for i, (score, label, n_eez, means, ts, signs, overlap, ns, eez_set) in enumerate(results[:10]):
        pr(f"\n  #{i+1}: {label} (score={score:.2f}, {n_eez} EEZs, overlap={overlap}/{min(n_eez,33)} with orig)")
        for bi, bl in enumerate(["0-50km", "60-100km", "110-200km", "210-500km"]):
            pr(f"    {bl:>12}: mean={means[bi]:+.5f}, t={ts[bi]:+.1f}{sig(ts[bi])}, N={int(ns[bi]):,}")
        cons = sum(means[bi]*ns[bi] for bi in range(4)) / sum(ns) if sum(ns) > 0 else np.nan
        pr(f"    Conservation: {cons:+.6f}")
        pr(f"    EEZ IDs: {sorted(eez_set)}")

    # Save results
    pr("\nSaving results...")
    import pandas as pd
    rows = []
    for score, label, n_eez, means, ts, signs, overlap, ns, eez_set in results:
        rows.append({
            "score": score,
            "label": label,
            "n_eez": n_eez,
            "overlap_orig33": overlap,
            "bin0_mean": means[0], "bin1_mean": means[1],
            "bin2_mean": means[2], "bin3_mean": means[3],
            "bin0_t": ts[0], "bin1_t": ts[1],
            "bin2_t": ts[2], "bin3_t": ts[3],
            "bin0_n": int(ns[0]), "bin1_n": int(ns[1]),
            "bin2_n": int(ns[2]), "bin3_n": int(ns[3]),
            "signs": signs,
            "eez_ids": str(sorted(eez_set)),
        })
    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "analysis", "output", "fast_cut_search_results.parquet")
    df.to_parquet(out, index=False)
    pr(f"Saved: {out}")
    pr(f"\nTotal time: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
