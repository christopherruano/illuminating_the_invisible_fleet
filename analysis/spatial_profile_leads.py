#!/usr/bin/env python3
"""Compute spatial displacement profile at leads (lag -2, -1) to extend Table 3.

Uses the same methodology as extensions/within_eez_gravity.py:analysis_2_extended_distance
but for backward lags (looking at ΔAIS before the surge).
"""
import os, sys, warnings
from time import time
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def pr(*a, **kw):
    print(*a, **kw, flush=True)

def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def conley_se_mean(vals, lats_deg, lons_deg, bandwidths=[50]):
    """Conley spatial HAC SE for testing H0: mean(vals) = 0."""
    vals = np.asarray(vals, dtype=float)
    lats_deg = np.asarray(lats_deg, dtype=float)
    lons_deg = np.asarray(lons_deg, dtype=float)
    N = len(vals)
    mean_val = np.mean(vals)
    resids = vals - mean_val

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

    cell_lats /= cell_counts
    cell_lons /= cell_counts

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
        variance = meat / (N * N)
        results[bw] = np.sqrt(max(0.0, variance))
    return results


def backward_month(year, month, k):
    """Go back k months from (year, month)."""
    target_month = month - k
    target_year = year
    while target_month <= 0:
        target_month += 12
        target_year -= 1
    return target_year, target_month


def main():
    t0 = time()
    pr("Loading cell_ais_dfi_merged.parquet...")
    cols = ["eez_id", "i_lat", "i_lon", "year", "month",
            "surge", "d_ais_z"]
    df = pd.read_parquet(os.path.join(ROOT, "cell_ais_dfi_merged.parquet"),
                         columns=cols)
    pr(f"  {len(df):,} rows, {df['eez_id'].nunique()} EEZs")

    # Build lookups
    pr("Building lookups...")
    eez = df["eez_id"].values
    lat = df["i_lat"].values
    lon = df["i_lon"].values
    yr = df["year"].values
    mo = df["month"].values
    dz = df["d_ais_z"].values
    surge = df["surge"].values

    ais_lookup = {}
    surge_events = []
    eez_cells = {}

    for i in range(len(df)):
        key = (int(eez[i]), int(lat[i]), int(lon[i]), int(yr[i]), int(mo[i]))
        dz_val = dz[i]
        if np.isfinite(dz_val):
            ais_lookup[key] = dz_val
        if surge[i] == 1:
            surge_events.append(key)
        eid = int(eez[i])
        if eid not in eez_cells:
            eez_cells[eid] = set()
        eez_cells[eid].add((int(lat[i]), int(lon[i])))

    pr(f"  ais_lookup: {len(ais_lookup):,}, surge_events: {len(surge_events):,}")
    pr(f"  Built in {time()-t0:.0f}s")
    del df, eez, lat, lon, yr, mo, dz, surge

    # Group surge events by EEZ-month
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = []
        surge_by_eez_ym[key].append((slat, slon))

    bin_edges = [(0, 5), (6, 10), (11, 20), (21, 50)]
    bin_labels = ["0-5", "6-10", "11-20", "21-50"]
    bin_km = ["~0-50", "~60-100", "~110-200", "~210-500"]

    all_results = []

    for lead_k in [2, 1]:  # lead 2 = lag -2, lead 1 = lag -1
        pr(f"\n{'='*60}")
        pr(f"LEAD {lead_k} (lag -{lead_k}): ΔAIS at t_s - {lead_k}")
        pr(f"{'='*60}")

        bin_vals = {b: [] for b in range(len(bin_edges))}
        bin_eez = {b: [] for b in range(len(bin_edges))}
        bin_lat = {b: [] for b in range(len(bin_edges))}
        bin_lon = {b: [] for b in range(len(bin_edges))}

        t1 = time()
        n_eez_yms = len(surge_by_eez_ym)
        for idx, ((eid, syear, smonth), surge_locs) in enumerate(surge_by_eez_ym.items()):
            if idx % 500 == 0 and idx > 0:
                pr(f"  EEZ-month {idx:,}/{n_eez_yms:,} ({time()-t1:.0f}s)")

            ty, tm = backward_month(syear, smonth, lead_k)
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
                            bin_lat[b_idx].append(clat / 10.0)
                            bin_lon[b_idx].append(clon / 10.0)
                        break

        pr(f"  Distance bins done in {time()-t1:.0f}s")

        pr(f"\n  {'Bin':>6} {'~km':>8} {'Mean':>10} {'Con50(t)':>12} {'N':>10}")
        pr("  " + "-" * 55)

        for b_idx in range(len(bin_edges)):
            vals = np.array(bin_vals[b_idx])
            lats = np.array(bin_lat[b_idx])
            lons = np.array(bin_lon[b_idx])
            n = len(vals)
            if n < 10:
                continue
            mean_val = np.nanmean(vals)

            conley_ses = conley_se_mean(vals, lats, lons, bandwidths=[50])
            se_c50 = conley_ses[50]
            t_c50 = mean_val / se_c50 if se_c50 > 0 else 0.0

            all_results.append({
                "lag": -lead_k, "bin": bin_labels[b_idx],
                "bin_km": bin_km[b_idx], "mean": mean_val,
                "se_conley50": se_c50, "t_conley50": t_c50, "n": n
            })
            pr(f"  {bin_labels[b_idx]:>6} {bin_km[b_idx]:>8} {mean_val:>+10.6f} "
               f"{t_c50:>+5.1f}{sig(t_c50):3s}  {n:>10,}")

    out_df = pd.DataFrame(all_results)
    out_path = os.path.join(ROOT, "extensions", "gravity_cluster_lag_leads.parquet")
    out_df.to_parquet(out_path, index=False)
    pr(f"\nSaved: {out_path}")
    pr(f"Total time: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
