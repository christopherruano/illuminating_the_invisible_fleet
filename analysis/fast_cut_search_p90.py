#!/usr/bin/env python3
"""Fast cut search using v2_90 threshold (10% surge rate, matching original ~6.6%)."""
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
    if means[0] >= 0: return 999
    if means[1] <= 0: return 999
    w = np.array([3.0, 2.0, 1.0, 0.5])
    errors = np.abs(means - BENCH) / np.maximum(np.abs(BENCH), 0.001)
    return np.sum(w * errors)

def main():
    t0 = time()
    pr("Loading cache...")
    d = np.load(CACHE, allow_pickle=False)
    cell_id = d["cell_id"]; eez_id = d["eez_id"]; yyyymm = d["yyyymm"]
    y = d["y"]; v2_90 = d["v2_90"]; dist_shore = d["dist_shore"]
    N = len(y)

    unique_cells, cell_inverse = np.unique(cell_id, return_inverse=True)
    n_uc = len(unique_cells)
    cell_ilat = (unique_cells // 10000).astype(np.int32)
    cell_ilon = (unique_cells % 10000).astype(np.int32)
    cell_eez = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez[ci] == -1: cell_eez[ci] = int(eez_id[i])

    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)
    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_inverse[i]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None: y_matrix[ci, yi] = y[i]

    # Surge events at p90
    surge_by_eez_ym = {}
    for i in range(N):
        if v2_90[i, 2] > 0:
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym: surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)
    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))

    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez[ci])
        if eid >= 0: eez_cell_indices.setdefault(eid, []).append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    pr(f"  {N:,} obs, {n_uc:,} cells, {len(eez_cell_indices)} EEZs ({time()-t0:.0f}s)")

    # Per-EEZ characteristics
    pr("\nComputing per-EEZ characteristics...")
    cell_dist = np.full(n_uc, np.nan, dtype=np.float64)
    for i in range(N):
        ci = cell_inverse[i]; dv = dist_shore[i]
        if np.isfinite(dv):
            if np.isnan(cell_dist[ci]) or dv < cell_dist[ci]: cell_dist[ci] = dv

    eez_n_cells = {}; eez_n_offshore = {}; eez_max_extent = {}
    eez_ais_var = {}; eez_ais_intensity = {}; eez_surge_frac = {}; eez_n_surges = {}

    for eid, ci_arr in eez_cell_indices.items():
        eez_n_cells[eid] = len(ci_arr)
        eez_n_offshore[eid] = int(np.sum(cell_dist[ci_arr] > 100)) if len(ci_arr) > 0 else 0
        lats = cell_ilat[ci_arr]; lons = cell_ilon[ci_arr]
        eez_max_extent[eid] = max(int(lats.max()-lats.min()), int(lons.max()-lons.min())) if len(ci_arr) >= 2 else 0
        yvals = y_matrix[ci_arr].ravel(); valid = np.isfinite(yvals)
        if valid.sum() > 10:
            eez_ais_var[eid] = float(np.var(yvals[valid]))
            eez_ais_intensity[eid] = float(np.mean(np.abs(yvals[valid])))

    eez_total_obs = {}; eez_surge_obs = {}
    for i in range(N):
        eid = int(eez_id[i])
        eez_total_obs[eid] = eez_total_obs.get(eid, 0) + 1
        if v2_90[i, 2] > 0: eez_surge_obs[eid] = eez_surge_obs.get(eid, 0) + 1
    for eid in eez_total_obs:
        eez_surge_frac[eid] = eez_surge_obs.get(eid, 0) / eez_total_obs[eid]
    for (eid, ym) in surge_by_eez_ym:
        eid = int(eid); eez_n_surges[eid] = eez_n_surges.get(eid, 0) + 1

    # CHL
    pr("Loading CHL...")
    import pandas as pd
    CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
    N_LAT, N_LON = 1800, 3600; N_CHL = N_LAT * N_LON
    chl_sum_g = np.zeros(N_CHL, dtype=np.float64); chl_cnt_g = np.zeros(N_CHL, dtype=np.int32)
    for f in sorted(os.listdir(CHL_DIR)):
        if not f.endswith('.parquet'): continue
        yr = int(f.split('_')[-1][:4])
        if yr < 2017 or yr > 2025: continue
        df = pd.read_parquet(os.path.join(CHL_DIR, f), columns=['i_lat','i_lon','chl_mean'])
        lats = df['i_lat'].values.astype(np.int32); lons = df['i_lon'].values.astype(np.int32)
        vals = df['chl_mean'].values
        valid = np.isfinite(vals) & (lats>=0) & (lats<N_LAT) & (lons>=0) & (lons<N_LON)
        idx = lats[valid]*N_LON + lons[valid]
        chl_sum_g += np.bincount(idx, weights=vals[valid], minlength=N_CHL)
        chl_cnt_g += np.bincount(idx, minlength=N_CHL).astype(np.int32)
    chl_cell_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        ilat = int(cell_ilat[ci]); ilon = int(cell_ilon[ci])
        if 0 <= ilat < N_LAT and 0 <= ilon < N_LON:
            fi = ilat * N_LON + ilon
            if chl_cnt_g[fi] > 0: chl_cell_arr[ci] = chl_sum_g[fi] / chl_cnt_g[fi]
    del chl_sum_g, chl_cnt_g; gc.collect()

    eez_mean_chl = {}; eez_surge_chl_data = {}
    for eid, ci_arr in eez_cell_indices.items():
        cvals = chl_cell_arr[ci_arr]; valid = np.isfinite(cvals)
        if valid.any(): eez_mean_chl[eid] = float(np.mean(cvals[valid]))
    for (eid, ym), surge_cidx in surge_by_eez_ym.items():
        eid = int(eid); cvals = chl_cell_arr[surge_cidx]; valid = np.isfinite(cvals)
        if valid.any():
            if eid not in eez_surge_chl_data: eez_surge_chl_data[eid] = [0., 0]
            eez_surge_chl_data[eid][0] += float(cvals[valid].sum())
            eez_surge_chl_data[eid][1] += int(valid.sum())
    eez_mean_surge_chl = {eid: s/c if c > 0 else 0 for eid, (s, c) in eez_surge_chl_data.items()}

    pr(f"  CHL loaded ({time()-t0:.0f}s)")

    # Precompute per-EEZ profiles
    pr("\nPrecomputing per-EEZ lag-1 spatial profiles (p90)...")
    t1 = time()
    eez_bin_sum = {}; eez_bin_count = {}
    surge_by_eez = {}
    for (eid, ym), cidx in surge_by_eez_ym.items():
        eid = int(eid); surge_by_eez.setdefault(eid, []).append((int(ym), cidx))
    all_eezs = sorted(eez_cell_indices.keys())
    n_done = 0
    for eid in all_eezs:
        events = surge_by_eez.get(eid, [])
        if not events: continue
        eez_ci = eez_cell_indices[eid]
        e_coords = np.column_stack([cell_ilat[eez_ci].astype(np.float64),
                                     cell_ilon[eez_ci].astype(np.float64)])
        bs = np.zeros(4, dtype=np.float64); bc = np.zeros(4, dtype=np.int64)
        for ym_surge, surge_cidx in events:
            s_coords = np.column_stack([cell_ilat[surge_cidx].astype(np.float64),
                                         cell_ilon[surge_cidx].astype(np.float64)])
            dists, _ = cKDTree(s_coords).query(e_coords, p=np.inf)
            md = dists.astype(np.int32)
            ba = np.full(len(md), -1, dtype=np.int8)
            ba[(md>=0)&(md<=5)] = 0; ba[(md>=6)&(md<=10)] = 1
            ba[(md>=11)&(md<=20)] = 2; ba[(md>=21)&(md<=50)] = 3
            ym_t = ym_add(ym_surge, 1)
            yi = ym_to_idx.get(ym_t)
            if yi is None: continue
            yv = y_matrix[eez_ci, yi]; has = np.isfinite(yv)
            for bi in range(4):
                m = (ba == bi) & has
                if m.any():
                    vals = yv[m]; bs[bi] += vals.sum(); bc[bi] += len(vals)
        eez_bin_sum[eid] = bs; eez_bin_count[eid] = bc
        n_done += 1
        if n_done % 25 == 0: pr(f"  {n_done}/{len(all_eezs)} EEZs ({time()-t1:.0f}s)")
    pr(f"  Per-EEZ profiles done: {n_done} EEZs ({time()-t1:.0f}s)")

    # Fast cut testing
    pr(f"\n{'='*150}")
    pr(f"  FAST SYSTEMATIC SEARCH — p90 threshold")
    pr(f"{'='*150}")
    results = []

    def test_cut(label, eez_set):
        eez_set = eez_set & set(eez_bin_sum.keys())
        if len(eez_set) < 5: return
        total_sum = np.zeros(4); total_count = np.zeros(4, dtype=np.int64)
        for eid in eez_set:
            total_sum += eez_bin_sum[eid]; total_count += eez_bin_count[eid]
        means = np.zeros(4); ts = np.zeros(4)
        for bi in range(4):
            n = int(total_count[bi])
            if n > 0:
                m = total_sum[bi] / n; means[bi] = m
                eez_means = []; eez_ns = []
                for eid in eez_set:
                    nc = int(eez_bin_count[eid][bi])
                    if nc > 0:
                        eez_means.append(eez_bin_sum[eid][bi] / nc); eez_ns.append(nc)
                if len(eez_means) >= 2:
                    eez_means = np.array(eez_means); eez_ns_arr = np.array(eez_ns)
                    cluster_var = np.average((eez_means - m)**2, weights=eez_ns_arr)
                    se = np.sqrt(cluster_var / len(eez_means))
                    ts[bi] = m / se if se > 1e-15 else 0
        score = score_match(means)
        signs = "".join(["-" if m < 0 else "+" for m in means])
        overlap = len(eez_set & ORIG_33)
        results.append((score, label, len(eez_set), means, ts, signs, overlap,
                        total_count.copy(), eez_set.copy()))

    # Rankings
    sorted_surge_frac = sorted(eez_surge_frac.items(), key=lambda x: x[1], reverse=True)
    sorted_surge_chl = sorted(eez_mean_surge_chl.items(), key=lambda x: x[1], reverse=True)
    sorted_ais_int = sorted(eez_ais_intensity.items(), key=lambda x: x[1], reverse=True)
    sorted_ais_var = sorted(eez_ais_var.items(), key=lambda x: x[1], reverse=True)
    sorted_n_surges = sorted(eez_n_surges.items(), key=lambda x: x[1], reverse=True)
    sorted_n_cells = sorted(eez_n_cells.items(), key=lambda x: x[1], reverse=True)

    # Composites
    composite_sf_chl = {eid: eez_surge_frac.get(eid,0) * eez_mean_surge_chl.get(eid,0) for eid in all_eezs}
    sorted_sf_chl = sorted(composite_sf_chl.items(), key=lambda x: x[1], reverse=True)
    composite_sf_var = {eid: eez_surge_frac.get(eid,0) * eez_ais_var.get(eid,0) for eid in all_eezs}
    sorted_sf_var = sorted(composite_sf_var.items(), key=lambda x: x[1], reverse=True)
    composite_ns_chl = {eid: eez_n_surges.get(eid,0) * eez_mean_surge_chl.get(eid,0) for eid in all_eezs}
    sorted_ns_chl = sorted(composite_ns_chl.items(), key=lambda x: x[1], reverse=True)

    pr(f"\n  Testing cuts...")

    # All single-criterion and combination cuts
    for topn in [10,15,20,25,30,33,35,40,45,50,60,80,100,120,150]:
        test_cut(f"Top {topn} surge_frac", set(eid for eid, _ in sorted_surge_frac[:topn]))
    for thresh in [0.05,0.08,0.10,0.12,0.15,0.20,0.25,0.30]:
        eez_set = set(eid for eid, f in eez_surge_frac.items() if f >= thresh)
        test_cut(f"surge_frac >= {thresh:.0%}", eez_set)
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        test_cut(f"Top {topn} surge_CHL", set(eid for eid, _ in sorted_surge_chl[:topn]))
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        test_cut(f"Top {topn} AIS_var", set(eid for eid, _ in sorted_ais_var[:topn]))
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        test_cut(f"Top {topn} AIS_int", set(eid for eid, _ in sorted_ais_int[:topn]))
    for min_ext in [10,15,20,25,30,40,50,60,80]:
        test_cut(f"extent >= {min_ext}", set(eid for eid, ext in eez_max_extent.items() if ext >= min_ext))
    for min_off in [25,50,100,200,500,1000,2000]:
        test_cut(f"offshore >= {min_off}", set(eid for eid, n in eez_n_offshore.items() if n >= min_off))
    for ct in [0.10,0.15,0.20,0.25,0.30,0.40,0.50]:
        test_cut(f"mean_CHL >= {ct}", set(eid for eid, c in eez_mean_chl.items() if c >= ct))
    for ct in [0.15,0.20,0.25,0.30,0.40,0.50,0.70,1.00]:
        test_cut(f"surge_CHL >= {ct}", set(eid for eid, c in eez_mean_surge_chl.items() if c >= ct))
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        test_cut(f"Top {topn} n_surges", set(eid for eid, _ in sorted_n_surges[:topn]))
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        test_cut(f"Top {topn} sf×CHL", set(eid for eid, _ in sorted_sf_chl[:topn]))
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        test_cut(f"Top {topn} sf×var", set(eid for eid, _ in sorted_sf_var[:topn]))
    for topn in [10,15,20,25,30,33,35,40,50,60,80,100]:
        test_cut(f"Top {topn} ns×CHL", set(eid for eid, _ in sorted_ns_chl[:topn]))
    for topn in [20,30,40,50,60,80,100,120,150]:
        test_cut(f"Top {topn} n_cells", set(eid for eid, _ in sorted_n_cells[:topn]))

    # Combinations
    for sf in [0.05,0.08,0.10,0.12,0.15]:
        for ext in [15,20,25,30,40]:
            test_cut(f"sf>={sf:.0%}&ext>={ext}", set(eid for eid in all_eezs
                     if eez_surge_frac.get(eid,0) >= sf and eez_max_extent.get(eid,0) >= ext))
    for ct in [0.20,0.30,0.40,0.50]:
        for ext in [15,20,25,30]:
            test_cut(f"sCHL>={ct}&ext>={ext}", set(eid for eid in all_eezs
                     if eez_mean_surge_chl.get(eid,0) >= ct and eez_max_extent.get(eid,0) >= ext))
    for sf in [0.05,0.08,0.10,0.12]:
        for ct in [0.20,0.30,0.40]:
            test_cut(f"sf>={sf:.0%}&CHL>={ct}", set(eid for eid in all_eezs
                     if eez_surge_frac.get(eid,0) >= sf and eez_mean_chl.get(eid,0) >= ct))
    for sf in [0.05,0.08,0.10]:
        for ext in [15,20,25]:
            for ct in [0.20,0.30]:
                test_cut(f"sf>={sf:.0%}&ext>={ext}&sCHL>={ct}", set(eid for eid in all_eezs
                         if eez_surge_frac.get(eid,0) >= sf and eez_max_extent.get(eid,0) >= ext
                         and eez_mean_surge_chl.get(eid,0) >= ct))
    for sf in [0.05,0.08,0.10,0.12]:
        for mo in [50,100,200]:
            test_cut(f"sf>={sf:.0%}&off>={mo}", set(eid for eid in all_eezs
                     if eez_surge_frac.get(eid,0) >= sf and eez_n_offshore.get(eid,0) >= mo))

    # Reference: original 33 and full sample
    test_cut("ORIGINAL 33 EEZs", ORIG_33.copy())
    test_cut("ALL EEZs (full)", set(all_eezs))

    pr(f"  {len(results)} cuts tested")

    results.sort(key=lambda x: x[0])
    pr(f"\n{'='*155}")
    pr(f"  TOP 50 BEST-MATCHING CUTS — p90 threshold")
    pr(f"{'='*155}")
    hdr = f"  {'Score':>6}  {'Cut':>55}  {'N':>4}  {'Ovlp':>4}  {'bin0':>8}  {'bin1':>8}  {'bin2':>8}  {'bin3':>8}  {'t0':>6}  {'t1':>6}  {'t2':>6}  {'t3':>6}  {'Signs':>5}"
    pr(hdr)
    pr(f"  {'':>6}  {'(benchmark)':>55}  {'':>4}  {'':>4}  {BENCH[0]:+.4f}  {BENCH[1]:+.4f}  {BENCH[2]:+.4f}  {BENCH[3]:+.4f}  {'':>6}  {'':>6}  {'':>6}  {'':>6}  {'-+++':>5}")
    pr("  " + "-" * 150)
    for i, (score, label, n_eez, means, ts, signs, overlap, ns, eez_set) in enumerate(results[:50]):
        pr(f"  {score:6.2f}  {label:>55}  {n_eez:>4}  {overlap:>4}  "
           f"{means[0]:+.4f}  {means[1]:+.4f}  {means[2]:+.4f}  {means[3]:+.4f}  "
           f"{ts[0]:+5.1f}  {ts[1]:+5.1f}  {ts[2]:+5.1f}  {ts[3]:+5.1f}  {signs:>5}")

    # Detailed top 10
    pr(f"\n{'='*155}")
    pr(f"  DETAILED TOP 10 — p90")
    pr(f"{'='*155}")
    for i, (score, label, n_eez, means, ts, signs, overlap, ns, eez_set) in enumerate(results[:10]):
        pr(f"\n  #{i+1}: {label} (score={score:.2f}, {n_eez} EEZs, overlap={overlap} with orig)")
        for bi, bl in enumerate(["0-50km", "60-100km", "110-200km", "210-500km"]):
            pr(f"    {bl:>12}: mean={means[bi]:+.5f}, t={ts[bi]:+.1f}{sig(ts[bi])}, N={int(ns[bi]):,}")
        cons = sum(means[bi]*ns[bi] for bi in range(4)) / sum(ns) if sum(ns) > 0 else np.nan
        pr(f"    Conservation: {cons:+.6f}")
        pr(f"    EEZ IDs: {sorted(eez_set)}")

    # Save
    rows = []
    for score, label, n_eez, means, ts, signs, overlap, ns, eez_set in results:
        rows.append({"score": score, "label": label, "n_eez": n_eez, "overlap": overlap,
                      "bin0": means[0], "bin1": means[1], "bin2": means[2], "bin3": means[3],
                      "t0": ts[0], "t1": ts[1], "t2": ts[2], "t3": ts[3], "signs": signs,
                      "eez_ids": str(sorted(eez_set))})
    pd.DataFrame(rows).to_parquet(os.path.join(ROOT, "analysis", "output", "fast_cut_search_p90.parquet"), index=False)
    pr(f"\nTotal time: {time()-t0:.0f}s")

if __name__ == "__main__":
    main()
