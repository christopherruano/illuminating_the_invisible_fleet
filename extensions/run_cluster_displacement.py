#!/usr/bin/env python3
"""
Cluster-level displacement analysis.

Instead of treating each 0.1-degree cell surge as independent, group nearby
surges into spatial clusters (~50km = 5 Chebyshev cells). One cluster = one
fishing-ground-level event.

This resolves the ring x lag vs distance bin discrepancy: at the cluster level,
multi-counting is eliminated (each cell belongs to at most one cluster per
EEZ-month), so surge-centered and cell-centered analyses converge.

Distance is measured from the cluster BOUNDARY (nearest surge cell in the
cluster), not from the centroid, to avoid penalizing large clusters.

Also includes EEZ-month fixed effects to address the temporal confound:
each outcome is demeaned by the EEZ-month average, isolating the spatial
gradient within each time period.
"""
import os, sys, warnings
from time import time
from collections import deque
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from within_eez_gravity import (
    load_data, build_lookups, forward_month, conley_se_mean, sig, pr
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def find_clusters(surge_set, max_gap=5):
    """Connected-component clustering of surge cells.

    Two surge cells are in the same cluster if they're within max_gap
    Chebyshev distance of each other (transitive closure).

    Args:
        surge_set: set of (i_lat, i_lon) tuples
        max_gap: max Chebyshev distance to link two surges (5 = ~50km)
    Returns:
        list of sets, each set = {(i_lat, i_lon), ...}
    """
    if not surge_set:
        return []

    # Build adjacency via spatial index
    surge_list = list(surge_set)
    visited = set()
    clusters = []

    # Hash grid for fast neighbor lookup
    grid = {}
    for s in surge_list:
        grid[s] = True

    for seed in surge_list:
        if seed in visited:
            continue
        # BFS from seed
        cluster = set()
        queue = deque([seed])
        while queue:
            cell = queue.popleft()
            if cell in visited:
                continue
            visited.add(cell)
            cluster.add(cell)
            # Check all surge cells within max_gap Chebyshev distance
            clat, clon = cell
            for olat, olon in surge_list:
                if (olat, olon) in visited:
                    continue
                if max(abs(olat - clat), abs(olon - clon)) <= max_gap:
                    queue.append((olat, olon))
        clusters.append(cluster)

    return clusters


def analysis_cluster_displacement(surge_events, ais_lookup, eez_cells,
                                  max_gap=5, max_lag=3):
    """Cluster-level ring x lag and distance bins with Conley SEs.

    Also computes with EEZ-month FE demeaning to control for temporal shocks.
    """
    pr(f"\n{'=' * 90}")
    pr(f"CLUSTER-LEVEL DISPLACEMENT (max_gap={max_gap} cells = ~{max_gap*10}km)")
    pr("=" * 90)

    # Group surge events by EEZ-month
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = set()
        surge_by_eez_ym[key].add((slat, slon))

    # For each EEZ-month, cluster the surges
    pr("  Clustering surge events...")
    t0 = time()
    cluster_events = {}  # (eid, yr, mo) → list of clusters (each a set of cells)
    total_clusters = 0
    total_surges = 0
    for (eid, yr, mo), surge_set in surge_by_eez_ym.items():
        clusters = find_clusters(surge_set, max_gap=max_gap)
        cluster_events[(eid, yr, mo)] = clusters
        total_clusters += len(clusters)
        total_surges += len(surge_set)

    pr(f"  {total_surges:,} surge cells → {total_clusters:,} clusters "
       f"(mean {total_surges/total_clusters:.1f} cells/cluster) in {time()-t0:.1f}s")

    # Cluster size distribution
    sizes = []
    for clusters in cluster_events.values():
        for c in clusters:
            sizes.append(len(c))
    sizes = np.array(sizes)
    pr(f"  Cluster sizes: median={np.median(sizes):.0f}, "
       f"mean={np.mean(sizes):.1f}, max={np.max(sizes)}, "
       f"p25={np.percentile(sizes, 25):.0f}, p75={np.percentile(sizes, 75):.0f}")

    # --- Distance bins from cluster boundary ---
    # Distance = min Chebyshev distance to nearest surge cell in nearest cluster
    # (i.e., distance from cluster edge, not centroid)
    bin_edges = [(0, 0), (1, 5), (6, 10), (11, 20), (21, 50)]
    bin_labels = ["In cluster", "1-5 (~10-50km)", "6-10 (~60-100km)",
                  "11-20 (~110-200km)", "21-50 (~210-500km)"]
    bin_km = ["0", "~10-50", "~60-100", "~110-200", "~210-500"]

    for lag in [1, 2]:
        pr(f"\n  {'=' * 80}")
        pr(f"  DISTANCE FROM CLUSTER BOUNDARY — Lag {lag}")
        pr(f"  {'=' * 80}")

        # --- Raw (no time FE) ---
        pr(f"\n  --- Without time FE ---")
        bv = {b: [] for b in range(len(bin_edges))}
        be = {b: [] for b in range(len(bin_edges))}
        bl = {b: [] for b in range(len(bin_edges))}
        bn = {b: [] for b in range(len(bin_edges))}

        t0 = time()
        for idx, ((eid, yr, mo), clusters) in enumerate(cluster_events.items()):
            if idx % 500 == 0 and idx > 0:
                pr(f"    EEZ-month {idx:,}/{len(cluster_events):,} ({time()-t0:.0f}s)")

            ty, tm = forward_month(yr, mo, lag)

            # Collect all surge cells across all clusters in this EEZ-month
            all_surge_cells = set()
            for c in clusters:
                all_surge_cells.update(c)
            surge_arr = np.array(list(all_surge_cells), dtype=float)

            cells = eez_cells.get(eid, set())
            for clat, clon in cells:
                # Min Chebyshev distance to nearest surge cell (= cluster edge)
                dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
                min_dist = int(np.min(dists))

                for b_idx, (lo, hi) in enumerate(bin_edges):
                    if lo <= min_dist <= hi:
                        val = ais_lookup.get((eid, clat, clon, ty, tm))
                        if val is not None:
                            bv[b_idx].append(val)
                            be[b_idx].append(eid)
                            bl[b_idx].append(clat / 10.0)
                            bn[b_idx].append(clon / 10.0)
                        break

        pr(f"    Done in {time()-t0:.0f}s")
        _report(bv, be, bl, bn, bin_labels, bin_km)

        # --- With EEZ-month FE ---
        pr(f"\n  --- With EEZ-month FE (demeaned) ---")
        bv_fe = {b: [] for b in range(len(bin_edges))}
        be_fe = {b: [] for b in range(len(bin_edges))}
        bl_fe = {b: [] for b in range(len(bin_edges))}
        bn_fe = {b: [] for b in range(len(bin_edges))}

        t0 = time()
        for idx, ((eid, yr, mo), clusters) in enumerate(cluster_events.items()):
            if idx % 500 == 0 and idx > 0:
                pr(f"    EEZ-month {idx:,}/{len(cluster_events):,} ({time()-t0:.0f}s)")

            ty, tm = forward_month(yr, mo, lag)

            all_surge_cells = set()
            for c in clusters:
                all_surge_cells.update(c)
            surge_arr = np.array(list(all_surge_cells), dtype=float)

            # First pass: compute EEZ-month mean of ΔAIS_z
            cells = eez_cells.get(eid, set())
            eez_vals = []
            for clat, clon in cells:
                val = ais_lookup.get((eid, clat, clon, ty, tm))
                if val is not None:
                    eez_vals.append(val)

            if not eez_vals:
                continue
            eez_mean = np.mean(eez_vals)

            # Second pass: demean and bin
            for clat, clon in cells:
                dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
                min_dist = int(np.min(dists))

                for b_idx, (lo, hi) in enumerate(bin_edges):
                    if lo <= min_dist <= hi:
                        val = ais_lookup.get((eid, clat, clon, ty, tm))
                        if val is not None:
                            bv_fe[b_idx].append(val - eez_mean)
                            be_fe[b_idx].append(eid)
                            bl_fe[b_idx].append(clat / 10.0)
                            bn_fe[b_idx].append(clon / 10.0)
                        break

        pr(f"    Done in {time()-t0:.0f}s")
        _report(bv_fe, be_fe, bl_fe, bn_fe, bin_labels, bin_km)

    # --- Cluster-level ring x lag (ring = distance from cluster boundary) ---
    pr(f"\n  {'=' * 80}")
    pr(f"  CLUSTER RING x LAG TABLE")
    pr(f"  {'=' * 80}")
    pr(f"  Ring = Chebyshev distance from nearest cluster boundary cell")
    pr(f"  Each cell counts ONCE per EEZ-month (no multi-counting)")

    max_ring_cl = 20
    max_lag_cl = 3
    obs = {}
    for r in range(max_ring_cl + 1):
        for l in range(max_lag_cl + 1):
            obs[(r, l)] = {"vals": [], "eezs": [], "lats": [], "lons": []}

    t0 = time()
    for idx, ((eid, yr, mo), clusters) in enumerate(cluster_events.items()):
        if idx % 500 == 0 and idx > 0:
            pr(f"    EEZ-month {idx:,}/{len(cluster_events):,} ({time()-t0:.0f}s)")

        all_surge_cells = set()
        for c in clusters:
            all_surge_cells.update(c)
        surge_arr = np.array(list(all_surge_cells), dtype=float)

        cells = eez_cells.get(eid, set())
        for clat, clon in cells:
            dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
            min_dist = int(np.min(dists))
            if min_dist > max_ring_cl:
                continue

            for lag in range(max_lag_cl + 1):
                ty, tm = forward_month(yr, mo, lag)
                val = ais_lookup.get((eid, clat, clon, ty, tm))
                if val is not None:
                    d = obs[(min_dist, lag)]
                    d["vals"].append(val)
                    d["eezs"].append(eid)
                    d["lats"].append(clat / 10.0)
                    d["lons"].append(clon / 10.0)

    pr(f"    Done in {time()-t0:.0f}s")

    # Report: group into rings 0, 1-2, 3-5, 6-10, 11-20
    ring_groups = [(0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"),
                   (6, 10, "6-10"), (11, 20, "11-20")]

    pr(f"\n  Cluster ring x lag (Conley 50km t-stats):")
    pr(f"  {'Ring':>8}" + "".join(f"{'Lag '+str(l):>14}" for l in range(max_lag_cl+1)))
    pr("  " + "-" * (8 + 14 * (max_lag_cl + 1)))

    for rlo, rhi, rlabel in ring_groups:
        row = f"  {rlabel:>8}"
        for lag in range(max_lag_cl + 1):
            # Pool observations across rings in this group
            vals, eezs, lats, lons = [], [], [], []
            for r in range(rlo, rhi + 1):
                d = obs[(r, lag)]
                vals.extend(d["vals"])
                eezs.extend(d["eezs"])
                lats.extend(d["lats"])
                lons.extend(d["lons"])

            vals = np.array(vals)
            n = len(vals)
            if n < 100:
                row += f"  {'(n<100)':>12}"
                continue
            mean_val = np.mean(vals)
            conley = conley_se_mean(vals, np.array(lats), np.array(lons),
                                   bandwidths=[50])
            se = conley[50]
            t = mean_val / se if se > 0 else 0.0
            row += f"  {mean_val:>+.4f} {t:>+5.1f}{sig(t):3s}"
        pr(row)

    # Also print observation counts for comparison with cell-level analysis
    pr(f"\n  Observation counts per ring group (lag 1):")
    for rlo, rhi, rlabel in ring_groups:
        n = sum(len(obs[(r, 1)]["vals"]) for r in range(rlo, rhi + 1))
        pr(f"    Ring {rlabel}: {n:,}")


def _report(bv, be, bl, bn, bin_labels, bin_km):
    """Print multi-SE table."""
    pr(f"    {'Bin':>20} {'~km':>8} {'Mean':>10} {'N':>10} "
       f"{'Simple(t)':>11} {'CM-EEZ(t)':>11} {'Con50(t)':>11} {'Con100(t)':>11}")
    pr("    " + "-" * 105)

    for b_idx in range(len(bin_labels)):
        vals = np.array(bv[b_idx])
        eezs = np.array(be[b_idx])
        lats = np.array(bl[b_idx])
        lons = np.array(bn[b_idx])
        n = len(vals)
        if n < 10:
            continue
        mean_val = np.nanmean(vals)

        se_simple = np.nanstd(vals, ddof=1) / np.sqrt(n)
        t_simple = mean_val / se_simple if se_simple > 0 else 0.0

        cluster_means = []
        for eid in np.unique(eezs):
            m = eezs == eid
            if m.sum() > 0:
                cluster_means.append(np.nanmean(vals[m]))
        cluster_means = np.array(cluster_means)
        G = len(cluster_means)
        se_cl = np.std(cluster_means, ddof=1) / np.sqrt(G) if G > 1 else np.nan
        t_cl = mean_val / se_cl if (se_cl and se_cl > 0) else 0.0

        conley = conley_se_mean(vals, lats, lons, bandwidths=[50, 100])
        se_c50, se_c100 = conley[50], conley[100]
        t_c50 = mean_val / se_c50 if se_c50 > 0 else 0.0
        t_c100 = mean_val / se_c100 if se_c100 > 0 else 0.0

        pr(f"    {bin_labels[b_idx]:>20} {bin_km[b_idx]:>8} {mean_val:>+10.5f} "
           f"{n:>10,} "
           f"{t_simple:>+6.2f}{sig(t_simple):3s}  "
           f"{t_cl:>+6.2f}{sig(t_cl):3s}  "
           f"{t_c50:>+6.2f}{sig(t_c50):3s}  "
           f"{t_c100:>+6.2f}{sig(t_c100):3s}")


if __name__ == "__main__":
    t_start = time()
    df = load_data()
    ais_lookup, hrs_lookup, surge_events, eez_cells = build_lookups(df)
    del df
    analysis_cluster_displacement(surge_events, ais_lookup, eez_cells,
                                  max_gap=5, max_lag=3)
    pr(f"\nTotal wall time: {time()-t_start:.0f}s")
