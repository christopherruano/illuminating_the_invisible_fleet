#!/usr/bin/env python3
"""
Within-EEZ Spatial Displacement — Corrected Methodology
========================================================
Replaces the original shift-based lag analysis with forward-calendar-lag
arithmetic that correctly handles panel gaps.

BUG FIX: The original script used .shift(k) to compute lags. When cells
have gaps in the monthly panel (~50% of cells have <50 of 96 months),
shift(k) pairs the wrong calendar months. Forward-calendar lags compute
target_month = surge_month + lag explicitly, ensuring correct alignment.

Analyses:
  1. Ring × Lag table (forward calendar lags, rings 0-3, lags 0-4)
  2. Extended distance bins (intrusion zone + relocation zone discovery)
  3. EEZ-level effort accounting (null result: effort stays within EEZ)
  4. EEZ size moderator (cross-sectional, doesn't use shift lags)

Robustness:
  R1. Lag 2 distance bins
  R2. Alternative bin boundaries
  R3. Large vs small EEZ subset stability
  R4. Permutation test for 60-200km relocation signal
  R5. Absolute hours (not z-scored)
"""
import os, sys, gc, warnings
from time import time
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
OUT_DIR = os.path.dirname(__file__)
os.makedirs(FIG_DIR, exist_ok=True)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def pr(*a, **kw):
    print(*a, **kw, flush=True)

def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""


def ols_cluster(y, X, clusters):
    """OLS with Cameron-Miller clustered standard errors."""
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, cl = y[mask], X[mask], clusters[mask]
    n, k = X.shape
    if n < k + 2:
        return np.full(k, np.nan), np.full(k, np.nan), np.full(k, np.nan), n, 0
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    uids = np.unique(cl)
    G = len(uids)
    meat = np.zeros((k, k))
    for uid in uids:
        idx = cl == uid
        Xu = X[idx]
        eu = resid[idx]
        s = Xu.T @ eu
        meat += np.outer(s, s)
    bread = np.linalg.inv(X.T @ X)
    scale = G / (G - 1) * (n - 1) / (n - k)
    V = scale * bread @ meat @ bread
    se = np.sqrt(np.diag(V))
    t = beta / se
    return beta, se, t, n, G


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two points (decimal degrees)."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def conley_se_mean(vals, lats_deg, lons_deg, bandwidths=[50, 100]):
    """Conley spatial HAC SE for testing H0: mean(vals) = 0.

    Equivalent to intercept-only OLS: y = alpha + epsilon.
    Scores are aggregated to unique cells, then weighted by Bartlett kernel.

    Args:
        vals: 1-d array of outcome values
        lats_deg, lons_deg: decimal degree coordinates per observation
        bandwidths: list of bandwidths in km
    Returns:
        dict {bw_km: se}
    """
    vals = np.asarray(vals, dtype=float)
    lats_deg = np.asarray(lats_deg, dtype=float)
    lons_deg = np.asarray(lons_deg, dtype=float)
    N = len(vals)
    mean_val = np.mean(vals)
    resids = vals - mean_val

    # Aggregate residual scores to unique cells
    # Cell key: rounded to 1 decimal (i_lat/i_lon grid = 0.1 degree)
    cell_keys = np.round(lats_deg * 10).astype(int) * 100000 + np.round(lons_deg * 10).astype(int)
    unique_keys, inverse = np.unique(cell_keys, return_inverse=True)
    n_cells = len(unique_keys)

    cell_scores = np.zeros(n_cells)
    cell_lats = np.zeros(n_cells)
    cell_lons = np.zeros(n_cells)
    cell_counts = np.zeros(n_cells, dtype=int)

    for i in range(N):
        c = inverse[i]
        cell_scores[c] += resids[i]
        cell_lats[c] += lats_deg[i]
        cell_lons[c] += lons_deg[i]
        cell_counts[c] += 1

    # Average coords per cell (all obs in a cell have same coords, but average is safe)
    cell_lats /= cell_counts
    cell_lons /= cell_counts

    # Build KD-tree on Cartesian coordinates
    lat_rad = np.radians(cell_lats)
    lon_rad = np.radians(cell_lons)
    cart = np.column_stack([
        np.cos(lat_rad) * np.cos(lon_rad),
        np.cos(lat_rad) * np.sin(lon_rad),
        np.sin(lat_rad),
    ])
    tree = KDTree(cart)

    R_earth = 6371.0
    results = {}
    for bw in bandwidths:
        angle = bw / R_earth
        chord = 2 * np.sin(angle / 2)

        meat = 0.0
        for i in range(n_cells):
            si = cell_scores[i]
            if si == 0:
                continue
            neighbors = tree.query_ball_point(cart[i], chord)
            for j in neighbors:
                d = haversine_km(cell_lats[i], cell_lons[i],
                                 cell_lats[j], cell_lons[j])
                if d > bw:
                    continue
                w = max(0.0, 1.0 - d / bw)
                meat += w * si * cell_scores[j]

        # V = (1/N^2) * meat;  SE = sqrt(V)
        variance = meat / (N * N)
        results[bw] = np.sqrt(max(0.0, variance))

    return results


def forward_month(year, month, lag):
    """Compute (target_year, target_month) = (year, month) + lag months."""
    target_month = month + lag
    target_year = year
    while target_month > 12:
        target_month -= 12
        target_year += 1
    return target_year, target_month


def load_data():
    pr("Loading cell_ais_dfi_merged.parquet...")
    t0 = time()
    cols = ["eez_id", "i_lat", "i_lon", "year", "month",
            "surge", "d_ais_z", "ais_fishing_hours"]
    df = pd.read_parquet(os.path.join(ROOT, "cell_ais_dfi_merged.parquet"),
                         columns=cols)
    pr(f"  {len(df):,} rows, {df['eez_id'].nunique()} EEZs, loaded in {time()-t0:.1f}s")
    return df


def build_lookups(df):
    """Build dict-based lookups for fast forward-lag queries.

    Returns:
      ais_lookup: (eez_id, i_lat, i_lon, year, month) → d_ais_z
      hrs_lookup: (eez_id, i_lat, i_lon, year, month) → ais_fishing_hours
      surge_events: list of (eez_id, i_lat, i_lon, year, month) where surge==1
      eez_cells: dict eez_id → set of (i_lat, i_lon)
    """
    pr("Building lookup dicts...")
    t0 = time()

    eez = df["eez_id"].values
    lat = df["i_lat"].values
    lon = df["i_lon"].values
    yr = df["year"].values
    mo = df["month"].values
    dz = df["d_ais_z"].values
    hrs = df["ais_fishing_hours"].values
    surge = df["surge"].values

    ais_lookup = {}
    hrs_lookup = {}
    surge_events = []
    eez_cells = {}

    for i in range(len(df)):
        key = (int(eez[i]), int(lat[i]), int(lon[i]), int(yr[i]), int(mo[i]))
        dz_val = dz[i]
        if np.isfinite(dz_val):
            ais_lookup[key] = dz_val
        hrs_val = hrs[i]
        if np.isfinite(hrs_val):
            hrs_lookup[key] = hrs_val
        if surge[i] == 1:
            surge_events.append(key)
        # EEZ cell sets
        eid = int(eez[i])
        if eid not in eez_cells:
            eez_cells[eid] = set()
        eez_cells[eid].add((int(lat[i]), int(lon[i])))

    pr(f"  ais_lookup: {len(ais_lookup):,} entries")
    pr(f"  hrs_lookup: {len(hrs_lookup):,} entries")
    pr(f"  surge_events: {len(surge_events):,}")
    pr(f"  eez_cells: {len(eez_cells)} EEZs, built in {time()-t0:.0f}s")
    return ais_lookup, hrs_lookup, surge_events, eez_cells


# ============================================================================
# ANALYSIS 1: CORRECTED RING × LAG TABLE (forward calendar lags)
# ============================================================================
def analysis_1_ring_lag(surge_events, ais_lookup, eez_cells):
    """For each surge event, compute mean ΔAIS_z at rings 0-3, lags 0-4."""
    pr("\n" + "=" * 70)
    pr("ANALYSIS 1: CORRECTED RING × LAG TABLE (forward calendar lags)")
    pr("=" * 70)

    max_ring = 3
    max_lag = 4
    # Accumulate sums and counts for each (ring, lag)
    sums = np.zeros((max_ring + 1, max_lag + 1))
    counts = np.zeros((max_ring + 1, max_lag + 1), dtype=int)
    # For clustered SEs, collect per-EEZ sums
    eez_ids_all = sorted(set(e[0] for e in surge_events))
    eez_sums = {eid: np.zeros((max_ring + 1, max_lag + 1)) for eid in eez_ids_all}
    eez_counts = {eid: np.zeros((max_ring + 1, max_lag + 1), dtype=int) for eid in eez_ids_all}

    # Pre-build surge set per EEZ-month for deduplication
    # (avoid counting same neighbor from multiple surges)
    # Instead, for each surge we look at each ring neighbor at each lag
    t0 = time()
    n_surges = len(surge_events)
    for idx, (eid, slat, slon, syear, smonth) in enumerate(surge_events):
        if idx % 10000 == 0 and idx > 0:
            pr(f"  Processing surge {idx:,}/{n_surges:,} ({time()-t0:.0f}s)")

        cells_in_eez = eez_cells.get(eid, set())

        for lag in range(max_lag + 1):
            ty, tm = forward_month(syear, smonth, lag)
            for ring in range(max_ring + 1):
                # Chebyshev ring: all cells at exactly this distance
                if ring == 0:
                    neighbors = [(slat, slon)]
                else:
                    neighbors = []
                    for di in range(-ring, ring + 1):
                        for dj in range(-ring, ring + 1):
                            if max(abs(di), abs(dj)) == ring:
                                neighbors.append((slat + di, slon + dj))

                for nlat, nlon in neighbors:
                    if (nlat, nlon) not in cells_in_eez:
                        continue
                    val = ais_lookup.get((eid, nlat, nlon, ty, tm))
                    if val is not None:
                        sums[ring, lag] += val
                        counts[ring, lag] += 1
                        eez_sums[eid][ring, lag] += val
                        eez_counts[eid][ring, lag] += 1

    pr(f"  Ring-lag computation done in {time()-t0:.0f}s")

    # Compute means and clustered SEs
    results = []
    pr(f"\n  {'Ring':>4} {'Lag':>4} {'Mean ΔAIS_z':>12} {'SE(cl)':>10} {'t':>8} {'N':>10}")
    pr("  " + "-" * 55)

    for ring in range(max_ring + 1):
        for lag in range(max_lag + 1):
            n = counts[ring, lag]
            if n < 10:
                continue
            mean_val = sums[ring, lag] / n

            # Clustered SE: treat each EEZ as a cluster
            # cluster mean of d_ais_z, then SE of cluster means
            cluster_means = []
            for eid in eez_ids_all:
                cn = eez_counts[eid][ring, lag]
                if cn > 0:
                    cluster_means.append(eez_sums[eid][ring, lag] / cn)
            cluster_means = np.array(cluster_means)
            G = len(cluster_means)
            if G > 1:
                se_cl = np.std(cluster_means, ddof=1) / np.sqrt(G)
            else:
                se_cl = np.nan
            t_stat = mean_val / se_cl if se_cl > 0 else 0

            results.append({
                "ring": ring, "lag": lag,
                "mean_d_ais_z": mean_val, "se_cl": se_cl,
                "t": t_stat, "n": n, "G": G
            })
            pr(f"  {ring:>4} {lag:>4} {mean_val:>+12.6f} {se_cl:>10.6f} "
               f"{t_stat:>+8.2f}{sig(t_stat)} {n:>10,}")

    res_df = pd.DataFrame(results)
    out_path = os.path.join(OUT_DIR, "gravity_ring_lag_correct.parquet")
    res_df.to_parquet(out_path, index=False)
    pr(f"\n  Saved: {out_path}")
    return res_df


# ============================================================================
# ANALYSIS 2: CLUSTER DISTANCE BINS (intrusion zone + relocation gradient)
# ============================================================================
def analysis_2_extended_distance(surge_events, ais_lookup, hrs_lookup, eez_cells,
                                 lag=1, use_hours=False, label="",
                                 demean_eez_month=False):
    """Distance from nearest surge, binned at fishing-ground scale.

    Bins: 0-5 (~0-50km, the cluster/fishing ground), 6-10 (~60-100km),
    11-20 (~110-200km), 21-50 (~210-500km).

    The 0-5 bin pools the surge cell with its immediate neighborhood,
    treating the ~50km radius as a single fishing ground. This eliminates
    the exposure-weighting ambiguity: each cell counts once per EEZ-month.

    Args:
        lag: forward calendar lag (1 or 2)
        use_hours: if True, use raw ΔAIS_hours instead of z-scored d_ais_z
        label: label for printout (e.g., "R1", "R5")
        demean_eez_month: if True, subtract EEZ-month mean (time FE)
    """
    header = f"ANALYSIS 2: CLUSTER DISTANCE BINS — lag {lag}"
    if use_hours:
        header += " (raw hours)"
    if demean_eez_month:
        header += " [EEZ-month FE]"
    if label:
        header = f"ROBUSTNESS {label}: {header}"
    pr(f"\n{'=' * 70}")
    pr(header)
    pr("=" * 70)

    lookup = hrs_lookup if use_hours else ais_lookup
    outcome_name = "d_ais_hrs" if use_hours else "d_ais_z"

    # Group surge events by EEZ-month
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = []
        surge_by_eez_ym[key].append((slat, slon))

    # Cluster-scale bins: 0-5 is the fishing ground (~50km),
    # then 6-10, 11-20, 21-50 are the spatial gradient outward
    bin_edges = [(0, 5), (6, 10), (11, 20), (21, 50)]
    bin_labels = ["0-5", "6-10", "11-20", "21-50"]
    bin_km = ["~0-50", "~60-100", "~110-200", "~210-500"]

    bin_vals = {b: [] for b in range(len(bin_edges))}
    bin_eez = {b: [] for b in range(len(bin_edges))}
    bin_lat = {b: [] for b in range(len(bin_edges))}
    bin_lon = {b: [] for b in range(len(bin_edges))}

    t0 = time()
    n_eez_yms = len(surge_by_eez_ym)
    for idx, ((eid, syear, smonth), surge_locs) in enumerate(surge_by_eez_ym.items()):
        if idx % 500 == 0 and idx > 0:
            pr(f"  Processing EEZ-month {idx:,}/{n_eez_yms:,} ({time()-t0:.0f}s)")

        ty, tm = forward_month(syear, smonth, lag)
        surge_arr = np.array(surge_locs, dtype=float)

        cells = eez_cells.get(eid, set())

        # If demeaning, compute EEZ-month mean first
        eez_month_mean = 0.0
        if demean_eez_month:
            eez_vals = []
            for clat, clon in cells:
                val = lookup.get((eid, clat, clon, ty, tm))
                if val is not None:
                    eez_vals.append(val)
            if not eez_vals:
                continue
            eez_month_mean = np.mean(eez_vals)

        for clat, clon in cells:
            dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
            min_dist = int(np.min(dists))

            for b_idx, (lo, hi) in enumerate(bin_edges):
                if lo <= min_dist <= hi:
                    val = lookup.get((eid, clat, clon, ty, tm))
                    if val is not None:
                        bin_vals[b_idx].append(val - eez_month_mean)
                        bin_eez[b_idx].append(eid)
                        bin_lat[b_idx].append(clat / 10.0)
                        bin_lon[b_idx].append(clon / 10.0)
                    break

    pr(f"  Distance bin computation done in {time()-t0:.0f}s")

    # Compute means and all four SE specifications
    results = []
    pr(f"\n  {'Bin':>6} {'~km':>8} {'Mean':>10} {'Simple(t)':>12} {'CM-EEZ(t)':>12} "
       f"{'Con50(t)':>12} {'Con100(t)':>12} {'N':>10}")
    pr("  " + "-" * 90)

    for b_idx in range(len(bin_edges)):
        vals = np.array(bin_vals[b_idx])
        eezs = np.array(bin_eez[b_idx])
        lats = np.array(bin_lat[b_idx])
        lons = np.array(bin_lon[b_idx])
        n = len(vals)
        if n < 10:
            continue
        mean_val = np.nanmean(vals)

        # --- SE 1: Simple (SD / sqrt(N)) ---
        se_simple = np.nanstd(vals, ddof=1) / np.sqrt(n)
        t_simple = mean_val / se_simple if se_simple > 0 else 0.0

        # --- SE 2: Cameron-Miller EEZ-clustered ---
        cluster_means = []
        for eid in np.unique(eezs):
            mask = eezs == eid
            if mask.sum() > 0:
                cluster_means.append(np.nanmean(vals[mask]))
        cluster_means = np.array(cluster_means)
        G = len(cluster_means)
        se_cl = np.std(cluster_means, ddof=1) / np.sqrt(G) if G > 1 else np.nan
        t_cl = mean_val / se_cl if (se_cl and se_cl > 0) else 0.0

        # --- SE 3 & 4: Conley spatial HAC (50km, 100km) ---
        conley_ses = conley_se_mean(vals, lats, lons, bandwidths=[50, 100])
        se_c50 = conley_ses[50]
        se_c100 = conley_ses[100]
        t_c50 = mean_val / se_c50 if se_c50 > 0 else 0.0
        t_c100 = mean_val / se_c100 if se_c100 > 0 else 0.0

        results.append({
            "bin": bin_labels[b_idx], "bin_lo": bin_edges[b_idx][0],
            "bin_hi": bin_edges[b_idx][1], "bin_km": bin_km[b_idx],
            "mean": mean_val,
            "se_simple": se_simple, "t_simple": t_simple,
            "se_cl": se_cl, "t_cl": t_cl,
            "se_conley50": se_c50, "t_conley50": t_c50,
            "se_conley100": se_c100, "t_conley100": t_c100,
            "n": n, "G": G, "lag": lag, "outcome": outcome_name,
            "demean": demean_eez_month
        })
        zone = "CLUSTER" if b_idx == 0 else ("RELOC" if b_idx <= 2 else "FAR")
        pr(f"  {bin_labels[b_idx]:>6} {bin_km[b_idx]:>8} {mean_val:>+10.5f} "
           f"{t_simple:>+5.1f}{sig(t_simple):3s}     "
           f"{t_cl:>+5.1f}{sig(t_cl):3s}     "
           f"{t_c50:>+5.1f}{sig(t_c50):3s}     "
           f"{t_c100:>+5.1f}{sig(t_c100):3s}  "
           f"{n:>10,}  [{zone}]")

    res_df = pd.DataFrame(results)
    if not label:
        suffix = "_fe" if demean_eez_month else ""
        out_path = os.path.join(OUT_DIR, f"gravity_cluster_distance_lag{lag}{suffix}.parquet")
        res_df.to_parquet(out_path, index=False)
        pr(f"\n  Saved: {out_path}")
    return res_df


# ============================================================================
# ROBUSTNESS R2: ALTERNATIVE BIN BOUNDARIES
# ============================================================================
def robustness_r2_alt_bins(surge_events, ais_lookup, eez_cells, lag=1):
    """Shift bin edges to verify intrusion zone isn't artifact of bin choice."""
    pr(f"\n{'=' * 70}")
    pr("ROBUSTNESS R2: ALTERNATIVE BIN BOUNDARIES (lag 1)")
    pr("=" * 70)

    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = []
        surge_by_eez_ym[key].append((slat, slon))

    bin_edges = [(0, 3), (4, 7), (8, 15), (16, 30), (31, 50)]
    bin_labels = ["0-3", "4-7", "8-15", "16-30", "31-50"]
    bin_km = ["~0-30", "~40-70", "~80-150", "~160-300", "~310-500"]

    bin_vals = {b: [] for b in range(len(bin_edges))}
    bin_eez = {b: [] for b in range(len(bin_edges))}

    t0 = time()
    for (eid, syear, smonth), surge_locs in surge_by_eez_ym.items():
        ty, tm = forward_month(syear, smonth, lag)
        surge_arr = np.array(surge_locs, dtype=float)
        cells = eez_cells.get(eid, set())
        for clat, clon in cells:
            dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
            min_dist = int(np.min(dists))
            for b_idx, (lo, hi) in enumerate(bin_edges):
                if lo <= min_dist <= hi:
                    val = ais_lookup.get((eid, clat, clon, ty, tm))
                    if val is not None:
                        bin_vals[b_idx].append(val)
                        bin_eez[b_idx].append(eid)
                    break

    pr(f"  Done in {time()-t0:.0f}s")
    results = []
    pr(f"\n  {'Bin':>8} {'~km':>10} {'Mean ΔAIS_z':>12} {'SE(cl)':>10} {'t':>8} {'N':>10}")
    pr("  " + "-" * 65)
    for b_idx in range(len(bin_edges)):
        vals = np.array(bin_vals[b_idx])
        eezs = np.array(bin_eez[b_idx])
        n = len(vals)
        if n < 10:
            continue
        mean_val = np.nanmean(vals)
        cluster_means = []
        for eid in np.unique(eezs):
            cluster_means.append(np.nanmean(vals[eezs == eid]))
        cluster_means = np.array(cluster_means)
        G = len(cluster_means)
        se_cl = np.std(cluster_means, ddof=1) / np.sqrt(G) if G > 1 else np.nan
        t_stat = mean_val / se_cl if se_cl > 0 else 0
        results.append({
            "bin": bin_labels[b_idx], "bin_km": bin_km[b_idx],
            "mean": mean_val, "se_cl": se_cl, "t": t_stat, "n": n, "G": G
        })
        pr(f"  {bin_labels[b_idx]:>8} {bin_km[b_idx]:>10} {mean_val:>+12.6f} "
           f"{se_cl:>10.6f} {t_stat:>+8.2f}{sig(t_stat)} {n:>10,}")
    return pd.DataFrame(results)


# ============================================================================
# ROBUSTNESS R3: LARGE vs SMALL EEZ SUBSET STABILITY
# ============================================================================
def robustness_r3_eez_size_split(surge_events, ais_lookup, eez_cells, lag=1):
    """Split EEZs into large (>500 cells) vs small (<500). Does relocation
    signal come from large EEZs only?"""
    pr(f"\n{'=' * 70}")
    pr("ROBUSTNESS R3: LARGE vs SMALL EEZ SUBSET (lag 1)")
    pr("=" * 70)

    large_eezs = {eid for eid, cells in eez_cells.items() if len(cells) > 500}
    small_eezs = {eid for eid, cells in eez_cells.items() if len(cells) <= 500}
    pr(f"  Large EEZs (>500 cells): {len(large_eezs)}")
    pr(f"  Small EEZs (<=500 cells): {len(small_eezs)}")

    for subset_name, subset_eezs in [("LARGE", large_eezs), ("SMALL", small_eezs)]:
        surge_sub = [(e, la, lo, y, m) for e, la, lo, y, m in surge_events if e in subset_eezs]
        pr(f"\n  --- {subset_name} EEZs ({len(subset_eezs)} EEZs, {len(surge_sub):,} surges) ---")

        surge_by_eez_ym = {}
        for eid, slat, slon, syear, smonth in surge_sub:
            key = (eid, syear, smonth)
            if key not in surge_by_eez_ym:
                surge_by_eez_ym[key] = []
            surge_by_eez_ym[key].append((slat, slon))

        bin_edges = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 50)]
        bin_labels = ["0", "1-2", "3-5", "6-10", "11-20", "21-50"]

        bin_vals = {b: [] for b in range(len(bin_edges))}
        bin_eez = {b: [] for b in range(len(bin_edges))}

        for (eid, syear, smonth), surge_locs in surge_by_eez_ym.items():
            ty, tm = forward_month(syear, smonth, lag)
            surge_arr = np.array(surge_locs, dtype=float)
            cells = eez_cells.get(eid, set())
            for clat, clon in cells:
                dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
                min_dist = int(np.min(dists))
                for b_idx, (lo, hi) in enumerate(bin_edges):
                    if lo <= min_dist <= hi:
                        val = ais_lookup.get((eid, clat, clon, ty, tm))
                        if val is not None:
                            bin_vals[b_idx].append(val)
                            bin_eez[b_idx].append(eid)
                        break

        pr(f"  {'Bin':>8} {'Mean ΔAIS_z':>12} {'t':>8} {'N':>10}")
        pr("  " + "-" * 45)
        for b_idx in range(len(bin_edges)):
            vals = np.array(bin_vals[b_idx])
            eezs = np.array(bin_eez[b_idx])
            n = len(vals)
            if n < 10:
                continue
            mean_val = np.nanmean(vals)
            cluster_means = []
            for eid in np.unique(eezs):
                cluster_means.append(np.nanmean(vals[eezs == eid]))
            cluster_means = np.array(cluster_means)
            G = len(cluster_means)
            se_cl = np.std(cluster_means, ddof=1) / np.sqrt(G) if G > 1 else np.nan
            t_stat = mean_val / se_cl if se_cl > 0 else 0
            pr(f"  {bin_labels[b_idx]:>8} {mean_val:>+12.6f} {t_stat:>+8.2f}{sig(t_stat)} {n:>10,}")


# ============================================================================
# ROBUSTNESS R4: PERMUTATION TEST FOR 60-200km RELOCATION SIGNAL
# ============================================================================
def robustness_r4_permutation(df, surge_events, ais_lookup, eez_cells,
                              n_perm=500, lag=1, seed=42):
    """Permutation test for relocation signal (ring 6-20).

    Strategy: precompute each cell's outcome at lag, then for each EEZ-month
    shuffle which cells are "surges" and recompute min-distance bins.
    Only recomputes distances, not outcomes — much faster than full rebuild.
    """
    pr(f"\n{'=' * 70}")
    pr(f"ROBUSTNESS R4: PERMUTATION TEST — ring 6-20 relocation (n={n_perm})")
    pr("=" * 70)

    rng = np.random.RandomState(seed)

    # Precompute: for each EEZ-month, collect cell locations + outcomes at lag
    pr("  Precomputing cell outcomes at target lag...")
    t0 = time()

    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = set()
        surge_by_eez_ym[key].add((slat, slon))

    # For each EEZ-month with surges, precompute cell list + outcomes
    # Structure: eez_ym_data[(eid, yr, mo)] = {
    #   "cells": [(lat, lon), ...],
    #   "outcomes": [val, ...],  # ΔAIS_z at lag
    #   "surge_mask": [True/False, ...],
    #   "n_surge": int
    # }
    eez_ym_data = {}
    for (eid, syear, smonth), surge_set in surge_by_eez_ym.items():
        ty, tm = forward_month(syear, smonth, lag)
        cells = list(eez_cells.get(eid, set()))
        outcomes = []
        for clat, clon in cells:
            val = ais_lookup.get((eid, clat, clon, ty, tm))
            outcomes.append(val)  # may be None

        surge_mask = [(c in surge_set) for c in cells]
        outcome_arr = np.array([v if v is not None else np.nan for v in outcomes])
        eez_ym_data[(eid, syear, smonth)] = {
            "cells": np.array(cells, dtype=float),   # (n_cells, 2)
            "outcome_arr": outcome_arr,                # (n_cells,) with nan
            "surge_mask": np.array(surge_mask),
            "n_surge": int(sum(surge_mask)),
        }

    pr(f"  Precomputed {len(eez_ym_data)} EEZ-months in {time()-t0:.0f}s")

    def compute_relocation_from_mask(data_dict):
        """Given precomputed data, compute mean ΔAIS_z at ring 6-20.
        Vectorized: compute all cell distances to all surges at once."""
        all_vals = []
        for key, d in data_dict.items():
            cells = d["cells"]           # (n_cells, 2)
            outcomes = d["outcome_arr"]  # (n_cells,) with nan for missing
            mask = d["current_mask"]     # boolean array
            if mask.sum() == 0:
                continue
            surge_locs = cells[mask]  # (n_surge, 2)
            # Vectorized distance: (n_cells, n_surge, 2)
            diff = np.abs(cells[:, None, :] - surge_locs[None, :, :])
            # Chebyshev: max of lat/lon diffs
            cheb = np.max(diff, axis=2)  # (n_cells, n_surge)
            min_dist = np.min(cheb, axis=1).astype(int)  # (n_cells,)
            # Select ring 6-20 with valid outcomes
            ring_mask = (min_dist >= 6) & (min_dist <= 20) & np.isfinite(outcomes)
            if ring_mask.any():
                all_vals.append(outcomes[ring_mask])
        if all_vals:
            return float(np.mean(np.concatenate(all_vals)))
        return np.nan

    # Real statistic
    for key, d in eez_ym_data.items():
        d["current_mask"] = d["surge_mask"]
    real_stat = compute_relocation_from_mask(eez_ym_data)
    pr(f"  Real statistic (mean ΔAIS_z, ring 6-20): {real_stat:+.6f}")

    # Permutation loop
    t0 = time()
    perm_stats = []
    for p in range(n_perm):
        if p % 50 == 0:
            pr(f"  Permutation {p}/{n_perm} ({time()-t0:.0f}s)")

        # Shuffle surge labels within each EEZ-month
        for key, d in eez_ym_data.items():
            n = len(d["cells"])
            ns = d["n_surge"]
            perm_mask = np.zeros(n, dtype=bool)
            perm_mask[rng.choice(n, size=ns, replace=False)] = True
            d["current_mask"] = perm_mask

        perm_stat = compute_relocation_from_mask(eez_ym_data)
        perm_stats.append(perm_stat)

    perm_stats = np.array(perm_stats)
    p_value = np.mean(perm_stats >= real_stat)
    pr(f"\n  Real: {real_stat:+.6f}")
    pr(f"  Perm mean: {np.nanmean(perm_stats):+.6f}")
    pr(f"  Perm SD: {np.nanstd(perm_stats):.6f}")
    z = (real_stat - np.nanmean(perm_stats)) / np.nanstd(perm_stats) if np.nanstd(perm_stats) > 0 else 0
    pr(f"  Z-score: {z:+.2f}")
    pr(f"  Empirical p-value (one-sided, real >= perm): {p_value:.4f}")
    pr(f"  Permutation test done in {time()-t0:.0f}s")

    return {"real": real_stat, "perm_mean": float(np.nanmean(perm_stats)),
            "perm_sd": float(np.nanstd(perm_stats)), "p_value": float(p_value),
            "z_score": float(z), "n_perm": n_perm}


# ============================================================================
# ANALYSIS 3: EEZ-LEVEL EFFORT ACCOUNTING
# ============================================================================
def analysis_3_eez_accounting(df, surge_events):
    """Regression: EEZ mean(ΔAIS_z) ~ surge_frac(t-1) + EEZ FE.
    Confirms effort doesn't leave the EEZ (null result)."""
    pr(f"\n{'=' * 70}")
    pr("ANALYSIS 3: EEZ-LEVEL EFFORT ACCOUNTING")
    pr("=" * 70)

    # Compute EEZ-month means of ΔAIS_z
    eez_month = df.groupby(["eez_id", "year", "month"]).agg(
        mean_d_ais_z=("d_ais_z", "mean"),
        mean_hrs=("ais_fishing_hours", "mean"),
        n_cells=("d_ais_z", "count")
    ).reset_index()

    # Compute surge fraction per EEZ-month
    surge_count = df[df["surge"] == 1].groupby(["eez_id", "year", "month"]).size().reset_index(name="n_surge")
    total_count = df.groupby(["eez_id", "year", "month"]).size().reset_index(name="n_total")
    surge_frac = surge_count.merge(total_count, on=["eez_id", "year", "month"])
    surge_frac["surge_frac"] = surge_frac["n_surge"] / surge_frac["n_total"]

    eez_month = eez_month.merge(surge_frac[["eez_id", "year", "month", "surge_frac"]],
                                on=["eez_id", "year", "month"], how="left")
    eez_month["surge_frac"] = eez_month["surge_frac"].fillna(0)

    # Forward calendar lag 1 for surge_frac
    eez_month["ym"] = eez_month["year"] * 100 + eez_month["month"]
    eez_month = eez_month.sort_values(["eez_id", "ym"])

    # Build lag via calendar arithmetic (not shift)
    lag_map = {}
    for _, row in eez_month.iterrows():
        lag_map[(int(row["eez_id"]), int(row["year"]), int(row["month"]))] = row["surge_frac"]

    lag_surge = []
    for _, row in eez_month.iterrows():
        # Look back 1 month
        prev_month = int(row["month"]) - 1
        prev_year = int(row["year"])
        if prev_month < 1:
            prev_month = 12
            prev_year -= 1
        val = lag_map.get((int(row["eez_id"]), prev_year, prev_month))
        lag_surge.append(val if val is not None else np.nan)

    eez_month["surge_frac_lag1"] = lag_surge

    # EEZ FE demeaning
    valid = eez_month.dropna(subset=["mean_d_ais_z", "surge_frac_lag1"]).copy()
    pr(f"  EEZ-months: {len(valid):,}, EEZs: {valid['eez_id'].nunique()}")

    for col in ["mean_d_ais_z", "surge_frac_lag1"]:
        valid[col] -= valid.groupby("eez_id")[col].transform("mean")

    y = valid["mean_d_ais_z"].values
    X = np.column_stack([valid["surge_frac_lag1"].values, np.ones(len(valid))])
    cl = valid["eez_id"].values
    beta, se, t_stat, n, G = ols_cluster(y, X, cl)
    pr(f"\n  Regression: mean(ΔAIS_z) ~ surge_frac(t-1) + EEZ FE")
    pr(f"    β = {beta[0]:+.4f}, SE = {se[0]:.4f}, t = {t_stat[0]:+.2f}{sig(t_stat[0])}")
    pr(f"    n = {n}, G = {G}")
    if abs(t_stat[0]) < 1.96:
        pr("    → NULL: effort does NOT leave the EEZ. Spatial reallocation, not effort loss.")
    else:
        pr("    → Significant: EEZ-level effort changes with surge fraction.")

    # Also: compare total AIS hours in high vs low surge months
    eez_month_orig = df.groupby(["eez_id", "year", "month"]).agg(
        total_hrs=("ais_fishing_hours", "sum"),
        surge_frac=("surge", "mean")
    ).reset_index()
    high = eez_month_orig[eez_month_orig["surge_frac"] > eez_month_orig["surge_frac"].quantile(0.75)]
    low = eez_month_orig[eez_month_orig["surge_frac"] <= eez_month_orig["surge_frac"].quantile(0.25)]
    pr(f"\n  High-surge months: mean AIS hrs = {high['total_hrs'].mean():,.0f}")
    pr(f"  Low-surge months:  mean AIS hrs = {low['total_hrs'].mean():,.0f}")
    pr(f"  Ratio: {high['total_hrs'].mean() / low['total_hrs'].mean():.3f}")

    # Save
    out = pd.DataFrame([{
        "beta": beta[0], "se": se[0], "t": t_stat[0], "n": n, "G": G,
        "high_surge_hrs": high["total_hrs"].mean(),
        "low_surge_hrs": low["total_hrs"].mean()
    }])
    out_path = os.path.join(OUT_DIR, "gravity_eez_accounting.parquet")
    out.to_parquet(out_path, index=False)
    pr(f"  Saved: {out_path}")
    return out


# ============================================================================
# ANALYSIS 4: EEZ SIZE MODERATOR (cross-sectional, doesn't use shift lags)
# ============================================================================
def analysis_4_eez_size_moderator(df, surge_events, ais_lookup, eez_cells):
    """Per-EEZ displacement β (using forward lags) vs n_active_cells."""
    pr(f"\n{'=' * 70}")
    pr("ANALYSIS 4: EEZ SIZE MODERATOR")
    pr("=" * 70)

    # Compute per-EEZ displacement beta using forward calendar lag 2
    eez_ids = sorted(eez_cells.keys())
    n_cells_per_eez = {eid: len(cells) for eid, cells in eez_cells.items()}

    # Group surges by EEZ
    surges_by_eez = {}
    for eid, slat, slon, syear, smonth in surge_events:
        if eid not in surges_by_eez:
            surges_by_eez[eid] = []
        surges_by_eez[eid].append((slat, slon, syear, smonth))

    eez_betas = []
    for eid in eez_ids:
        if eid not in surges_by_eez:
            continue
        # For each surge, get d_ais_z at lag 2 of the SAME cell
        y_vals = []
        x_vals = []
        for slat, slon, syear, smonth in surges_by_eez[eid]:
            ty, tm = forward_month(syear, smonth, 2)
            val = ais_lookup.get((eid, slat, slon, ty, tm))
            if val is not None:
                y_vals.append(val)
                x_vals.append(1.0)

        # Also get non-surge cells for comparison
        all_cells_eez = eez_cells[eid]
        # Sample non-surge cell-months
        eez_df = df[df["eez_id"] == eid]
        non_surge = eez_df[eez_df["surge"] == 0].sample(n=min(5000, len(eez_df[eez_df["surge"] == 0])),
                                                          random_state=42)
        for _, row in non_surge.iterrows():
            ty, tm = forward_month(int(row["year"]), int(row["month"]), 2)
            val = ais_lookup.get((eid, int(row["i_lat"]), int(row["i_lon"]), ty, tm))
            if val is not None:
                y_vals.append(val)
                x_vals.append(0.0)

        if len(y_vals) < 30 or sum(x_vals) < 5:
            continue

        y = np.array(y_vals)
        x = np.array(x_vals)
        xTx = np.sum((x - x.mean())**2)
        if xTx < 1e-10:
            continue
        beta = np.sum((x - x.mean()) * (y - y.mean())) / xTx
        resid = y - y.mean() - beta * (x - x.mean())
        se = np.sqrt(np.sum(resid**2) / (len(y) - 2) / xTx)
        t = beta / se if se > 0 else 0

        eez_betas.append({
            "eez_id": eid, "beta": beta, "se": se, "t": t,
            "n": len(y), "n_active_cells": n_cells_per_eez[eid]
        })

    beta_df = pd.DataFrame(eez_betas)
    pr(f"  EEZs with displacement estimates: {len(beta_df)}")

    if len(beta_df) < 5:
        pr("  Insufficient EEZs")
        return beta_df

    # Correlation
    r = beta_df["n_active_cells"].corr(beta_df["beta"])
    pr(f"  Correlation(n_cells, displacement β): r = {r:+.4f}")

    # Quartile split
    beta_df["q"] = pd.qcut(beta_df["n_active_cells"], 4,
                            labels=["Q1(small)", "Q2", "Q3", "Q4(large)"])
    pr(f"\n  {'Quartile':>10} {'Mean β':>10} {'Median β':>10} {'N':>4}")
    pr("  " + "-" * 40)
    for q in ["Q1(small)", "Q2", "Q3", "Q4(large)"]:
        sub = beta_df[beta_df["q"] == q]
        pr(f"  {q:>10} {sub['beta'].mean():>+10.4f} {sub['beta'].median():>+10.4f} {len(sub):>4}")

    # Regression: beta ~ log(n_cells)
    valid = beta_df.dropna(subset=["n_active_cells", "beta"])
    y = valid["beta"].values
    X = np.column_stack([np.log(valid["n_active_cells"].values), np.ones(len(valid))])
    beta_reg = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta_reg
    se_reg = np.sqrt(np.sum(resid**2) / (len(y) - 2) / np.sum((X[:, 0] - X[:, 0].mean())**2))
    t_reg = beta_reg[0] / se_reg
    pr(f"\n  Regression: displacement_β ~ log(n_cells)")
    pr(f"    β = {beta_reg[0]:+.6f}, t = {t_reg:+.3f}{sig(t_reg)}")

    # Save
    out_path = os.path.join(OUT_DIR, "gravity_eez_betas.parquet")
    beta_df.to_parquet(out_path, index=False)
    pr(f"  Saved: {out_path}")
    return beta_df


# ============================================================================
# FIGURES
# ============================================================================
def make_figures(ring_lag_df, dist_df, beta_df):
    pr(f"\n{'=' * 70}")
    pr("GENERATING FIGURES")
    pr("=" * 70)

    # --- Fig A: Corrected Ring × Lag Heatmap ---
    if ring_lag_df is not None and len(ring_lag_df) > 0:
        pivot = ring_lag_df.pivot(index="ring", columns="lag", values="mean_d_ais_z")
        pivot_t = ring_lag_df.pivot(index="ring", columns="lag", values="t")

        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        vmax = max(abs(pivot.values.min()), abs(pivot.values.max()))
        im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto", origin="lower")
        # Annotate with coefficients and significance
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                t_val = pivot_t.values[i, j]
                if np.isfinite(val):
                    stars = sig(t_val)
                    color = "white" if abs(val) > vmax * 0.5 else "black"
                    ax.text(j, i, f"{val:+.4f}{stars}", ha="center", va="center",
                            fontsize=10, color=color, fontweight="bold")

        ax.set_xticks(range(pivot.shape[1]))
        ax.set_xticklabels([f"Lag {c}" for c in pivot.columns])
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels([f"Ring {r}" for r in pivot.index])
        ax.set_xlabel("Forward Calendar Lag (months)")
        ax.set_ylabel("Chebyshev Ring from Surge")
        ax.set_title("Corrected Ring × Lag: Mean ΔAIS z-score\n(Forward calendar lags, clustered SEs)")
        plt.colorbar(im, ax=ax, label="Mean ΔAIS z-score")
        plt.tight_layout()
        path = os.path.join(FIG_DIR, "lag_ring_heatmap.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        pr(f"  Saved: {path}")

    # --- Fig B: Cluster Distance Bar Chart (headline figure) ---
    # 4 bins: 0-5 (cluster/fishing ground), 6-10, 11-20, 21-50
    # Conley 50km SEs as primary error bars.
    if dist_df is not None and len(dist_df) > 0:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

        bins = dist_df["bin"].values
        means = dist_df["mean"].values

        has_conley = "se_conley50" in dist_df.columns
        if has_conley:
            ses_primary = dist_df["se_conley50"].values
            t_primary = dist_df["t_conley50"].values
            se_label = "Conley 50km"
        else:
            ses_primary = dist_df["se_cl"].values
            t_primary = dist_df["t_cl"].values if "t_cl" in dist_df.columns else dist_df["t"].values
            se_label = "EEZ-clustered"

        # Color: cluster = red, relocation = blue, far = gray
        colors = ["#E53935", "#1E88E5", "#1E88E5", "#9E9E9E"]
        if len(bins) < 4:
            colors = colors[:len(bins)]

        x_pos = np.arange(len(bins))
        bars = ax.bar(x_pos, means, yerr=1.96 * ses_primary, capsize=5,
                      color=colors, alpha=0.85, edgecolor="white", linewidth=1.5)

        # Annotate t-stats (Conley 50km)
        for i, (m, t) in enumerate(zip(means, t_primary)):
            offset = max(0.003, abs(m) * 0.3)
            y_pos = m - offset if m < 0 else m + offset
            ax.text(i, y_pos, f"t={t:+.1f}{sig(t)}",
                    ha="center", va="top" if m < 0 else "bottom",
                    fontsize=10, fontweight="bold")

        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xticks(x_pos)
        km_labels = dist_df["bin_km"].values if "bin_km" in dist_df.columns else bins
        ax.set_xticklabels([f"{b}\n({km})" for b, km in zip(bins, km_labels)],
                           fontsize=10)
        ax.set_xlabel("Distance from Nearest Surge (cells / ~km)", fontsize=11)
        ax.set_ylabel("Mean ΔAIS z-score", fontsize=11)
        ax.set_title(f"Within-EEZ Displacement: Cluster Intrusion Zone & Relocation\n"
                      f"(Conley 50km SEs, lag {dist_df['lag'].iloc[0]})",
                      fontsize=12)

        plt.tight_layout()
        path = os.path.join(FIG_DIR, "within_eez_distance_decay.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        pr(f"  Saved: {path}")

    # --- Fig C: EEZ Size Moderator (keep existing style) ---
    if beta_df is not None and len(beta_df) > 5:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        valid = beta_df.dropna(subset=["n_active_cells", "beta"])
        ax.scatter(valid["n_active_cells"], valid["beta"],
                   alpha=0.6, s=30, c="#2196F3", edgecolors="white", linewidths=0.5)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("N Active Cells in EEZ")
        ax.set_ylabel("Displacement β (surge → ΔAIS_z at lag 2)")
        ax.set_title("EEZ Size vs Displacement Intensity")
        x = np.log(valid["n_active_cells"].values)
        y = valid["beta"].values
        if len(x) > 2:
            m, b = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(np.exp(x_line), m * x_line + b, "r-", linewidth=2, alpha=0.7,
                    label=f"log fit: {m:+.4f}·log(N)")
            ax.legend(frameon=False)
        ax.set_xscale("log")
        plt.tight_layout()
        path = os.path.join(FIG_DIR, "within_eez_size_moderator.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        pr(f"  Saved: {path}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    t0 = time()
    pr("=" * 70)
    pr("WITHIN-EEZ SPATIAL DISPLACEMENT — CORRECTED METHODOLOGY")
    pr("=" * 70)
    pr("BUG FIX: Replaced .shift(k) lags with forward-calendar-month arithmetic")
    pr("         to handle panel gaps correctly (~50% of cells have <50/96 months)")
    pr()

    df = load_data()
    ais_lookup, hrs_lookup, surge_events, eez_cells = build_lookups(df)

    # Analysis 1: Corrected Ring × Lag
    ring_lag_df = analysis_1_ring_lag(surge_events, ais_lookup, eez_cells)

    # Analysis 2: Cluster distance bins — 4 variants
    # Lag 1, raw
    dist_lag1 = analysis_2_extended_distance(surge_events, ais_lookup, hrs_lookup,
                                             eez_cells, lag=1)
    # Lag 1, EEZ-month FE
    dist_lag1_fe = analysis_2_extended_distance(surge_events, ais_lookup, hrs_lookup,
                                                eez_cells, lag=1,
                                                demean_eez_month=True)
    # Lag 2, raw
    dist_lag2 = analysis_2_extended_distance(surge_events, ais_lookup, hrs_lookup,
                                             eez_cells, lag=2)
    # Lag 2, EEZ-month FE
    dist_lag2_fe = analysis_2_extended_distance(surge_events, ais_lookup, hrs_lookup,
                                                eez_cells, lag=2,
                                                demean_eez_month=True)

    # Analysis 3: EEZ-level accounting
    eez_acct = analysis_3_eez_accounting(df, surge_events)

    # Analysis 4: EEZ size moderator
    beta_df = analysis_4_eez_size_moderator(df, surge_events, ais_lookup, eez_cells)

    # Figures (use lag 1 raw as headline)
    make_figures(ring_lag_df, dist_lag1, beta_df)

    # --- ROBUSTNESS CHECKS ---
    pr(f"\n{'=' * 70}")
    pr("ROBUSTNESS CHECKS")
    pr("=" * 70)

    # R2: Alternative bin boundaries
    alt_bins = robustness_r2_alt_bins(surge_events, ais_lookup, eez_cells, lag=1)

    # R3: Large vs small EEZ split
    robustness_r3_eez_size_split(surge_events, ais_lookup, eez_cells, lag=1)

    # R5: Absolute hours (not z-scored)
    dist_hrs = analysis_2_extended_distance(surge_events, ais_lookup, hrs_lookup,
                                            eez_cells, lag=1, use_hours=True,
                                            label="R5")

    pr(f"\n{'=' * 70}")
    pr(f"TOTAL TIME: {time()-t0:.0f}s")
    pr("=" * 70)


if __name__ == "__main__":
    main()
