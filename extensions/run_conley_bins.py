#!/usr/bin/env python3
"""
Comprehensive distance-bin analysis with Conley SEs.

Three analyses:
  A. Fine-grained bins (rings 0-5 individually) at lag 1 AND lag 2
  B. Pooled bins (0, 1-5, 6-20, 21-50) at lag 1, lag 2, and cumulative (lag1+lag2)
  C. CHL productivity profile by distance bin
"""
import os, sys, glob, warnings
from time import time
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from within_eez_gravity import (
    load_data, build_lookups, forward_month, conley_se_mean, sig, pr
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def compute_bins(surge_events, ais_lookup, eez_cells, bin_edges, bin_labels,
                 bin_km, lag=1):
    """Core loop: assign cells to distance bins, collect vals + coords."""
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = []
        surge_by_eez_ym[key].append((slat, slon))

    n_bins = len(bin_edges)
    bin_vals = {b: [] for b in range(n_bins)}
    bin_eez = {b: [] for b in range(n_bins)}
    bin_lat = {b: [] for b in range(n_bins)}
    bin_lon = {b: [] for b in range(n_bins)}
    # For cumulative: also collect the cell key so we can match lag 1 + lag 2
    bin_cell_keys = {b: [] for b in range(n_bins)}

    t0 = time()
    for idx, ((eid, syear, smonth), surge_locs) in enumerate(surge_by_eez_ym.items()):
        if idx % 500 == 0 and idx > 0:
            pr(f"  EEZ-month {idx:,}/{len(surge_by_eez_ym):,} ({time()-t0:.0f}s)")

        ty, tm = forward_month(syear, smonth, lag)
        surge_arr = np.array(surge_locs, dtype=float)

        for clat, clon in eez_cells.get(eid, set()):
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
                        bin_cell_keys[b_idx].append(
                            (eid, clat, clon, syear, smonth))
                    break

    pr(f"  Done in {time()-t0:.0f}s")
    return bin_vals, bin_eez, bin_lat, bin_lon, bin_cell_keys


def report_multi_se(bin_vals, bin_eez, bin_lat, bin_lon, bin_labels, bin_km,
                    header=""):
    """Compute and print all 4 SE specifications per bin."""
    pr(f"\n  {header}")
    pr(f"  {'Bin':>6} {'~km':>8} {'Mean':>10} {'N':>10} "
       f"{'Simple(t)':>11} {'CM-EEZ(t)':>11} {'Con50(t)':>11} {'Con100(t)':>11}")
    pr("  " + "-" * 95)

    rows = []
    for b_idx in range(len(bin_labels)):
        vals = np.array(bin_vals[b_idx])
        eezs = np.array(bin_eez[b_idx])
        lats = np.array(bin_lat[b_idx])
        lons = np.array(bin_lon[b_idx])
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

        rows.append({
            "bin": bin_labels[b_idx], "bin_km": bin_km[b_idx],
            "mean": mean_val, "n": n, "G": G,
            "t_simple": t_simple, "t_cl": t_cl,
            "t_c50": t_c50, "t_c100": t_c100,
            "se_simple": se_simple, "se_cl": se_cl,
            "se_c50": se_c50, "se_c100": se_c100,
        })
        pr(f"  {bin_labels[b_idx]:>6} {bin_km[b_idx]:>8} {mean_val:>+10.5f} {n:>10,} "
           f"{t_simple:>+6.2f}{sig(t_simple):3s}  "
           f"{t_cl:>+6.2f}{sig(t_cl):3s}  "
           f"{t_c50:>+6.2f}{sig(t_c50):3s}  "
           f"{t_c100:>+6.2f}{sig(t_c100):3s}")
    return rows


def analysis_a_fine_grained(surge_events, ais_lookup, eez_cells):
    """Fine-grained bins (rings 0-5 individually + 6-10, 11-20, 21-50)
    at lag 1 and lag 2."""
    bin_edges = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
                 (6, 10), (11, 20), (21, 50)]
    bin_labels = ["0", "1", "2", "3", "4", "5", "6-10", "11-20", "21-50"]
    bin_km = ["0", "~10", "~20", "~30", "~40", "~50",
              "~60-100", "~110-200", "~210-500"]

    pr(f"\n{'=' * 90}")
    pr("ANALYSIS A: FINE-GRAINED DISTANCE BINS")
    pr("=" * 90)

    for lag in [1, 2]:
        pr(f"\n  --- Lag {lag} ---")
        bv, be, bl, bn, _ = compute_bins(
            surge_events, ais_lookup, eez_cells, bin_edges, bin_labels, bin_km,
            lag=lag)
        report_multi_se(bv, be, bl, bn, bin_labels, bin_km,
                        header=f"Lag {lag} — Fine-grained bins")


def analysis_b_pooled_and_cumulative(surge_events, ais_lookup, eez_cells):
    """Pooled bins (0, 1-5, 6-20, 21-50) at lag 1, lag 2, and cumulative."""
    bin_edges = [(0, 0), (1, 5), (6, 20), (21, 50)]
    bin_labels = ["0", "1-5", "6-20", "21-50"]
    bin_km = ["0", "~10-50", "~60-200", "~210-500"]

    pr(f"\n{'=' * 90}")
    pr("ANALYSIS B: POOLED BINS + CUMULATIVE IMPULSE")
    pr("=" * 90)

    # Lag 1
    pr(f"\n  --- Lag 1 (pooled) ---")
    bv1, be1, bl1, bn1, bk1 = compute_bins(
        surge_events, ais_lookup, eez_cells, bin_edges, bin_labels, bin_km,
        lag=1)
    report_multi_se(bv1, be1, bl1, bn1, bin_labels, bin_km,
                    header="Lag 1 — Pooled bins")

    # Lag 2
    pr(f"\n  --- Lag 2 (pooled) ---")
    bv2, be2, bl2, bn2, bk2 = compute_bins(
        surge_events, ais_lookup, eez_cells, bin_edges, bin_labels, bin_km,
        lag=2)
    report_multi_se(bv2, be2, bl2, bn2, bin_labels, bin_km,
                    header="Lag 2 — Pooled bins")

    # Cumulative: for each (cell, surge-month) pair that appears in BOTH
    # lag 1 and lag 2, sum the ΔAIS values
    pr(f"\n  --- Cumulative (lag 1 + lag 2) ---")
    cum_vals = {b: [] for b in range(len(bin_edges))}
    cum_eez = {b: [] for b in range(len(bin_edges))}
    cum_lat = {b: [] for b in range(len(bin_edges))}
    cum_lon = {b: [] for b in range(len(bin_edges))}

    for b_idx in range(len(bin_edges)):
        # Build lookup for lag 2 by cell key
        lag2_map = {}
        for i, key in enumerate(bk2[b_idx]):
            lag2_map[key] = bv2[b_idx][i]

        # Match lag 1 observations to lag 2
        for i, key in enumerate(bk1[b_idx]):
            if key in lag2_map:
                cum_val = bv1[b_idx][i] + lag2_map[key]
                cum_vals[b_idx].append(cum_val)
                cum_eez[b_idx].append(be1[b_idx][i])
                cum_lat[b_idx].append(bl1[b_idx][i])
                cum_lon[b_idx].append(bn1[b_idx][i])

    report_multi_se(cum_vals, cum_eez, cum_lat, cum_lon, bin_labels, bin_km,
                    header="Cumulative (lag1 + lag2) — Pooled bins")


def analysis_c_chl_profile(surge_events, eez_cells):
    """Mean CHL by distance bin — are relocation destinations less productive?"""
    pr(f"\n{'=' * 90}")
    pr("ANALYSIS C: CHL PRODUCTIVITY PROFILE BY DISTANCE BIN")
    pr("=" * 90)

    # Build long-run cell-average CHL from 12 months spanning a full year
    # (use 2020 for a representative year, avoids edge effects)
    pr("  Loading CHL data (2020 annual average)...")
    t0 = time()
    chl_files = sorted(glob.glob(
        os.path.join(ROOT, "chl_monthly_grid", "chl_cell_month_2020*.parquet")))

    chl_sum = {}
    chl_count = {}
    for f in chl_files:
        df = pd.read_parquet(f, columns=["i_lat", "i_lon", "chl_mean"])
        df = df.dropna(subset=["chl_mean"])
        for ilat, ilon, chl in zip(df["i_lat"].values, df["i_lon"].values,
                                    df["chl_mean"].values):
            key = (int(ilat), int(ilon))
            chl_sum[key] = chl_sum.get(key, 0.0) + chl
            chl_count[key] = chl_count.get(key, 0) + 1
    del df

    chl_avg = {k: chl_sum[k] / chl_count[k] for k in chl_sum}
    pr(f"  CHL cell averages: {len(chl_avg):,} cells ({time()-t0:.1f}s)")

    # Assign cells to distance bins (same logic as main analysis,
    # but no lag needed — just cell positions relative to surges)
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = set()
        surge_by_eez_ym[key].add((slat, slon))

    # Use pooled bins
    bin_edges = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
                 (6, 10), (11, 20), (21, 50)]
    bin_labels = ["0", "1", "2", "3", "4", "5", "6-10", "11-20", "21-50"]
    bin_km = ["0", "~10", "~20", "~30", "~40", "~50",
              "~60-100", "~110-200", "~210-500"]

    # Collect CHL per bin (deduplicate: each cell appears once per EEZ-month
    # but we only care about its CHL, so use unique cells)
    cell_bin_assignment = {}  # (i_lat, i_lon) → min distance across all surges

    pr("  Assigning cells to distance bins...")
    t0 = time()
    for (eid, syear, smonth), surge_set in surge_by_eez_ym.items():
        surge_arr = np.array(list(surge_set), dtype=float)
        for clat, clon in eez_cells.get(eid, set()):
            dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
            min_dist = int(np.min(dists))
            key = (int(clat), int(clon))
            # Keep minimum distance across all EEZ-months
            if key not in cell_bin_assignment or min_dist < cell_bin_assignment[key]:
                cell_bin_assignment[key] = min_dist
    pr(f"  {len(cell_bin_assignment):,} unique cells assigned ({time()-t0:.0f}s)")

    # Compute CHL statistics per bin
    pr(f"\n  {'Bin':>6} {'~km':>8} {'Mean CHL':>10} {'Med CHL':>10} "
       f"{'N cells':>10} {'CHL avail':>10}")
    pr("  " + "-" * 65)

    for b_idx, (lo, hi) in enumerate(bin_edges):
        cells_in_bin = [(k, v) for k, v in cell_bin_assignment.items()
                        if lo <= v <= hi]
        if not cells_in_bin:
            continue
        chl_values = []
        for (ilat, ilon), _ in cells_in_bin:
            c = chl_avg.get((ilat, ilon))
            if c is not None and c > 0:
                chl_values.append(c)

        n_cells = len(cells_in_bin)
        n_chl = len(chl_values)
        if n_chl > 0:
            chl_arr = np.array(chl_values)
            mean_chl = np.mean(chl_arr)
            med_chl = np.median(chl_arr)
            pr(f"  {bin_labels[b_idx]:>6} {bin_km[b_idx]:>8} {mean_chl:>10.4f} "
               f"{med_chl:>10.4f} {n_cells:>10,} {n_chl:>10,}")
        else:
            pr(f"  {bin_labels[b_idx]:>6} {bin_km[b_idx]:>8} {'—':>10} "
               f"{'—':>10} {n_cells:>10,} {0:>10,}")

    # Also report pooled bins
    pooled_edges = [(0, 0), (1, 5), (6, 20), (21, 50)]
    pooled_labels = ["0", "1-5", "6-20", "21-50"]
    pooled_km = ["0", "~10-50", "~60-200", "~210-500"]

    pr(f"\n  Pooled CHL profile:")
    pr(f"  {'Bin':>6} {'~km':>8} {'Mean CHL':>10} {'Med CHL':>10} "
       f"{'N cells':>10}")
    pr("  " + "-" * 50)

    for b_idx, (lo, hi) in enumerate(pooled_edges):
        cells_in_bin = [(k, v) for k, v in cell_bin_assignment.items()
                        if lo <= v <= hi]
        chl_values = [chl_avg.get(k, np.nan) for k, _ in cells_in_bin
                      if chl_avg.get(k) is not None and chl_avg.get(k) > 0]
        if chl_values:
            chl_arr = np.array(chl_values)
            pr(f"  {pooled_labels[b_idx]:>6} {pooled_km[b_idx]:>8} "
               f"{np.mean(chl_arr):>10.4f} {np.median(chl_arr):>10.4f} "
               f"{len(cells_in_bin):>10,}")

    # t-test: relocation zone CHL vs intrusion zone CHL
    dead_chl = [chl_avg.get(k) for k, v in cell_bin_assignment.items()
                if 0 <= v <= 5 and chl_avg.get(k) is not None and chl_avg.get(k) > 0]
    reloc_chl = [chl_avg.get(k) for k, v in cell_bin_assignment.items()
                 if 6 <= v <= 20 and chl_avg.get(k) is not None and chl_avg.get(k) > 0]

    if dead_chl and reloc_chl:
        dead_arr = np.array(dead_chl)
        reloc_arr = np.array(reloc_chl)
        diff = np.mean(reloc_arr) - np.mean(dead_arr)
        se_diff = np.sqrt(np.var(dead_arr) / len(dead_arr) +
                          np.var(reloc_arr) / len(reloc_arr))
        t_diff = diff / se_diff if se_diff > 0 else 0
        pr(f"\n  CHL difference (relocation - intrusion zone):")
        pr(f"    Intrusion zone (0-5):    mean = {np.mean(dead_arr):.4f} mg/m³ "
           f"(n={len(dead_arr):,})")
        pr(f"    Relocation (6-20):  mean = {np.mean(reloc_arr):.4f} mg/m³ "
           f"(n={len(reloc_arr):,})")
        pr(f"    Difference: {diff:+.4f}, t = {t_diff:+.2f}{sig(t_diff)}")


if __name__ == "__main__":
    t_start = time()
    df = load_data()
    ais_lookup, hrs_lookup, surge_events, eez_cells = build_lookups(df)
    del df

    analysis_a_fine_grained(surge_events, ais_lookup, eez_cells)
    analysis_b_pooled_and_cumulative(surge_events, ais_lookup, eez_cells)
    analysis_c_chl_profile(surge_events, eez_cells)

    pr(f"\nTotal wall time: {time()-t_start:.0f}s")
