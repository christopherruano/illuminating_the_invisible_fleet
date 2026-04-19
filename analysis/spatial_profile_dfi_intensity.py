#!/usr/bin/env python3
"""
Spatial displacement profile using DFI V2 treatment intensity for EEZ selection.

Instead of outcome-based screening (AIS displacement candidates), this selects
EEZs by their DFI V2 level — a treatment-side measure computed entirely from
satellite data (SAR + VIIRS + Sentinel-2), independent of AIS.

Treatment intensity metrics:
  - Mean DFI V2 across all EEZ-months (persistent dark fishing)
  - Variance of DFI V2 (episodic, volatile dark fishing)
  - Max DFI V2 (peak intensity)

Splits:
  1. Top 30 EEZs by mean DFI V2
  2. Top 40 EEZs by mean DFI V2
  3. Top 50 EEZs by mean DFI V2
  4. Top 30 EEZs by DFI V2 variance
  5. Top 30 EEZs by max DFI V2

Bins (Chebyshev distance in grid cells, ~10km each):
  0-5   (~0-50km)    = intrusion zone
  6-10  (~60-100km)  = near relocation
  11-20 (~110-200km) = far relocation
  21-50 (~210-500km) = distant

Horizons: Lead 2, Lead 1, Surge (k=0), Lag 1, Lag 2, Lag 3

Usage:
    python3 analysis/spatial_profile_dfi_intensity.py
"""
import os
import sys
import gc
import warnings
from time import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")
DFI_PARQUET = os.path.join(ROOT, "dfi_v2_offshore_eez_month.parquet")

# ── Constants ─────────────────────────────────────────────────────────

ORIG_33 = {
    5678, 5684, 8315, 8316, 8325, 8328, 8332, 8333, 8351, 8353, 8360,
    8372, 8373, 8386, 8400, 8404, 8418, 8426, 8440, 8448, 8449, 8461,
    8476, 8477, 8480, 8488, 21796, 48950, 48955, 48961, 48966, 48973, 50167,
}

BIN_EDGES = [(0, 5), (6, 10), (11, 20), (21, 50)]
BIN_LABELS = ["0-50 km", "60-100 km", "110-200 km", "210-500 km"]
HORIZONS = [-2, -1, 0, 1, 2, 3]
HORIZON_NAMES = ["Lead 2", "Lead 1", "Surge", "Lag 1", "Lag 2", "Lag 3"]

# 33-EEZ benchmarks at Lag 1
BENCH_LAG1 = [(-0.011, -4.2), (+0.012, +2.7), (+0.009, +2.3), (+0.002, +1.1)]
BENCH_SURGE = [(+0.013, +7.8), (-0.006, -1.2), (-0.006, -1.6), (-0.003, -1.4)]


def pr(*a, **kw):
    print(*a, **kw, flush=True)


def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""


def ym_add(ym, k):
    """Add k months to a YYYYMM integer."""
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12:
        yr += 1
        mo -= 12
    while mo <= 0:
        yr -= 1
        mo += 12
    return yr * 100 + mo


# ── Data loading ──────────────────────────────────────────────────────

def load_dfi_panel():
    """Load DFI V2 offshore EEZ-month panel and compute per-EEZ intensity metrics."""
    pr("Loading DFI V2 offshore EEZ-month panel...")
    df = pd.read_parquet(DFI_PARQUET)
    pr(f"  {len(df):,} rows, {df['eez_id'].nunique()} EEZs, "
       f"yyyymm {df['yyyymm'].min()}-{df['yyyymm'].max()}")

    # Drop NaN eez_id
    df = df.dropna(subset=["eez_id", "dfi_v2_mean"])
    df["eez_id"] = df["eez_id"].astype(int)

    # Per-EEZ summary statistics
    eez_stats = df.groupby("eez_id")["dfi_v2_mean"].agg(
        dfi_mean="mean",
        dfi_var="var",
        dfi_max="max",
        dfi_std="std",
        n_months="count",
    ).reset_index()

    pr(f"  {len(eez_stats)} EEZs with DFI stats")
    pr(f"  DFI mean range: [{eez_stats['dfi_mean'].min():.3f}, {eez_stats['dfi_mean'].max():.3f}]")
    pr(f"  DFI var  range: [{eez_stats['dfi_var'].min():.4f}, {eez_stats['dfi_var'].max():.4f}]")
    pr(f"  DFI max  range: [{eez_stats['dfi_max'].min():.3f}, {eez_stats['dfi_max'].max():.3f}]")

    return eez_stats


def load_cache():
    """Load the V2 cell panel cache and build indexing structures."""
    pr("Loading cache...")
    t0 = time()
    d = np.load(CACHE, allow_pickle=False)

    cell_id = d["cell_id"]
    eez_id = d["eez_id"]
    yyyymm = d["yyyymm"]
    y = d["y"]
    v2_50 = d["v2_50"]
    dist_shore = d["dist_shore"]

    N = len(y)
    pr(f"  {N:,} obs loaded ({time()-t0:.0f}s)")

    # Unique cells
    unique_cells, cell_inverse = np.unique(cell_id, return_inverse=True)
    n_uc = len(unique_cells)

    # Recover i_lat, i_lon from cell_key encoding
    cell_ilat_arr = (unique_cells // 10000).astype(np.int32)
    cell_ilon_arr = (unique_cells % 10000).astype(np.int32)

    # Cell -> EEZ (take first observed)
    cell_eez_arr = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez_arr[ci] == -1:
            cell_eez_arr[ci] = int(eez_id[i])

    # Dense y matrix: (n_cells, n_months)
    all_yms = np.unique(yyyymm)
    ym_to_idx = {}
    for i, ym in enumerate(all_yms):
        ym_to_idx[int(ym)] = i
    n_yms = len(all_yms)

    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_inverse[i]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None:
            y_matrix[ci, yi] = y[i]

    pr(f"  y_matrix: ({n_uc:,}, {n_yms}) ({time()-t0:.0f}s)")

    # Surge events: (eez, ym) -> set of cell indices
    surge_by_eez_ym = {}
    for i in range(N):
        if v2_50[i, 2] > 0:  # contemporaneous surge
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym:
                surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)

    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))

    # EEZ -> cell indices
    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez_arr[ci])
        if eid < 0:
            continue
        if eid not in eez_cell_indices:
            eez_cell_indices[eid] = []
        eez_cell_indices[eid].append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    eez_cell_counts = {eid: len(arr) for eid, arr in eez_cell_indices.items()}

    del d, cell_id, eez_id, yyyymm, y, v2_50, dist_shore, cell_inverse
    gc.collect()

    pr(f"  {len(surge_by_eez_ym):,} EEZ-months with surges, "
       f"{len(eez_cell_indices)} EEZs ({time()-t0:.0f}s)")

    return {
        "y_matrix": y_matrix,
        "cell_eez_arr": cell_eez_arr,
        "cell_ilat_arr": cell_ilat_arr,
        "cell_ilon_arr": cell_ilon_arr,
        "surge_by_eez_ym": surge_by_eez_ym,
        "eez_cell_indices": eez_cell_indices,
        "eez_cell_counts": eez_cell_counts,
        "ym_to_idx": ym_to_idx,
        "all_yms": all_yms,
        "n_cells": n_uc,
        "n_months": n_yms,
    }


# ── Spatial profile computation ──────────────────────────────────────

def compute_spatial_profile(data, eez_subset=None, label=""):
    """Compute 4-bin x 6-horizon spatial displacement profile.

    Args:
        data: dict from load_cache()
        eez_subset: set of EEZ IDs to include (None = all)
        label: string label for progress messages

    Returns:
        bin_sum, bin_sumsq, bin_count: (4, 6) arrays
        bin_eez_sums: dict (bin_idx, horizon_idx) -> dict(eez_id -> [sum, sumsq, count])
    """
    y_matrix = data["y_matrix"]
    cell_ilat = data["cell_ilat_arr"]
    cell_ilon = data["cell_ilon_arr"]
    surge_by_eez_ym = data["surge_by_eez_ym"]
    eez_cell_indices = data["eez_cell_indices"]
    ym_to_idx = data["ym_to_idx"]

    bin_sum = np.zeros((4, 6), dtype=np.float64)
    bin_sumsq = np.zeros((4, 6), dtype=np.float64)
    bin_count = np.zeros((4, 6), dtype=np.int64)

    # For EEZ-clustered SEs
    bin_eez_sums = {}
    for bi in range(4):
        for hi in range(6):
            bin_eez_sums[(bi, hi)] = {}

    # Filter surge events to EEZ subset
    if eez_subset is not None:
        filtered_surges = {k: v for k, v in surge_by_eez_ym.items()
                           if k[0] in eez_subset}
    else:
        filtered_surges = surge_by_eez_ym

    n_eez_yms = len(filtered_surges)
    if n_eez_yms == 0:
        pr(f"  [{label}] No surge events in this subset")
        return bin_sum, bin_sumsq, bin_count, bin_eez_sums

    t_start = time()
    processed = 0

    for (eid, ym_surge), surge_cidx in filtered_surges.items():
        processed += 1
        if processed % 3000 == 0:
            pr(f"  [{label}] {processed:,}/{n_eez_yms:,} ({time()-t_start:.0f}s)")

        eid = int(eid)
        ym_surge = int(ym_surge)

        # Get all cells in this EEZ
        eez_ci = eez_cell_indices.get(eid)
        if eez_ci is None:
            continue

        # Surge cell coordinates
        s_lats = cell_ilat[surge_cidx].astype(np.float64)
        s_lons = cell_ilon[surge_cidx].astype(np.float64)
        surge_coords = np.column_stack([s_lats, s_lons])

        # EEZ cell coordinates
        e_lats = cell_ilat[eez_ci].astype(np.float64)
        e_lons = cell_ilon[eez_ci].astype(np.float64)
        eez_coords = np.column_stack([e_lats, e_lons])

        # KDTree for surge cells, Chebyshev (p=inf)
        surge_tree = cKDTree(surge_coords)
        dists, _ = surge_tree.query(eez_coords, p=np.inf)
        min_dist_int = dists.astype(np.int32)

        # Assign bins
        bin_assign = np.full(len(min_dist_int), -1, dtype=np.int8)
        bin_assign[(min_dist_int >= 0) & (min_dist_int <= 5)] = 0
        bin_assign[(min_dist_int >= 6) & (min_dist_int <= 10)] = 1
        bin_assign[(min_dist_int >= 11) & (min_dist_int <= 20)] = 2
        bin_assign[(min_dist_int >= 21) & (min_dist_int <= 50)] = 3

        # Collect ΔAIS at each horizon
        for hi, k in enumerate(HORIZONS):
            ym_target = ym_add(ym_surge, k)
            ym_idx = ym_to_idx.get(ym_target)
            if ym_idx is None:
                continue

            y_vals = y_matrix[eez_ci, ym_idx]
            has_y = np.isfinite(y_vals)

            for bi in range(4):
                mask = (bin_assign == bi) & has_y
                if mask.any():
                    vals = y_vals[mask]
                    s = vals.sum()
                    sq = (vals * vals).sum()
                    cnt = len(vals)

                    bin_sum[bi, hi] += s
                    bin_sumsq[bi, hi] += sq
                    bin_count[bi, hi] += cnt

                    eez_d = bin_eez_sums[(bi, hi)]
                    if eid not in eez_d:
                        eez_d[eid] = [0.0, 0.0, 0]
                    eez_d[eid][0] += s
                    eez_d[eid][1] += sq
                    eez_d[eid][2] += cnt

    elapsed = time() - t_start
    pr(f"  [{label}] Done: {processed:,} EEZ-months in {elapsed:.0f}s")

    return bin_sum, bin_sumsq, bin_count, bin_eez_sums


def compute_stats(bin_sum, bin_sumsq, bin_count, bin_eez_sums):
    """Compute mean, simple t-stat, and EEZ-clustered t-stat."""
    results = []
    for bi in range(4):
        for hi in range(6):
            n = int(bin_count[bi, hi])
            if n == 0:
                results.append({
                    "bin_idx": bi, "horizon_idx": hi,
                    "bin": BIN_LABELS[bi], "horizon": HORIZON_NAMES[hi],
                    "mean": np.nan, "se": np.nan, "t": np.nan,
                    "t_cl": np.nan, "n": 0, "n_eez": 0,
                })
                continue

            mean_val = bin_sum[bi, hi] / n
            var_val = bin_sumsq[bi, hi] / n - mean_val ** 2
            se = np.sqrt(max(var_val, 0) / n) if n > 1 else np.inf
            t_stat = mean_val / se if se > 1e-15 else 0.0

            # EEZ-clustered SE
            eez_d = bin_eez_sums[(bi, hi)]
            eez_means = []
            for eid, (s, sq, c) in eez_d.items():
                if c > 0:
                    eez_means.append(s / c)
            eez_means = np.array(eez_means)
            G = len(eez_means)
            if G > 1:
                se_cl = np.std(eez_means, ddof=1) / np.sqrt(G)
                t_cl = mean_val / se_cl if se_cl > 1e-15 else 0.0
            else:
                se_cl = np.inf
                t_cl = 0.0

            results.append({
                "bin_idx": bi, "horizon_idx": hi,
                "bin": BIN_LABELS[bi], "horizon": HORIZON_NAMES[hi],
                "mean": mean_val, "se": se, "t": t_stat,
                "se_cl": se_cl, "t_cl": t_cl,
                "n": n, "n_eez": G,
            })

    return results


def extract_sign_pattern(results, horizon="Lag 1"):
    """Extract sign pattern at a given horizon across 4 bins."""
    signs = []
    for bi in range(4):
        for r in results:
            if r["bin_idx"] == bi and r["horizon"] == horizon:
                if np.isnan(r["mean"]):
                    signs.append("?")
                elif r["mean"] < 0:
                    signs.append("-")
                elif r["mean"] > 0:
                    signs.append("+")
                else:
                    signs.append("0")
    return signs


# ── Reporting ────────────────────────────────────────────────────────

def print_profile_table(results, label, n_eez_total=0, n_cells_total=0,
                        n_surge_eez_months=0):
    """Print the 4-bin x 6-horizon table for a split."""
    pr(f"\n{'='*90}")
    pr(f"  {label}")
    if n_eez_total > 0 or n_cells_total > 0:
        pr(f"  EEZs: {n_eez_total}, Cells: {n_cells_total:,}")
    if n_surge_eez_months > 0:
        pr(f"  Surge EEZ-months in subset: {n_surge_eez_months:,}")
    pr(f"{'='*90}")

    # Coefficients
    hdr = f"  {'':>12}"
    for hn in HORIZON_NAMES:
        hdr += f"  {hn:>10}"
    pr(hdr)
    pr("  " + "-" * 78)

    for bi in range(4):
        row = f"  {BIN_LABELS[bi]:>12}"
        for hi in range(6):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon_idx"] == hi][0]
            if r["n"] == 0:
                row += f"  {'---':>10}"
            else:
                s = sig(r["t"])
                row += f"  {r['mean']:+.4f}{s:>3}"
        pr(row)

    # Simple t-stats
    pr(f"\n  Simple t-statistics:")
    hdr = f"  {'':>12}"
    for hn in HORIZON_NAMES:
        hdr += f"  {hn:>10}"
    pr(hdr)
    pr("  " + "-" * 78)
    for bi in range(4):
        row = f"  {BIN_LABELS[bi]:>12}"
        for hi in range(6):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon_idx"] == hi][0]
            if r["n"] == 0:
                row += f"  {'---':>10}"
            else:
                row += f"  {r['t']:+7.1f}{sig(r['t']):>3}"
        pr(row)

    # EEZ-clustered t-stats
    pr(f"\n  EEZ-clustered t-statistics:")
    hdr = f"  {'':>12}"
    for hn in HORIZON_NAMES:
        hdr += f"  {hn:>10}"
    pr(hdr)
    pr("  " + "-" * 78)
    for bi in range(4):
        row = f"  {BIN_LABELS[bi]:>12}"
        for hi in range(6):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon_idx"] == hi][0]
            if r["n_eez"] < 2:
                row += f"  {'---':>10}"
            else:
                row += f"  {r['t_cl']:+7.1f}{sig(r['t_cl']):>3}"
        pr(row)

    # Obs counts (lag 1)
    pr(f"\n  Obs counts (Lag 1):", end="")
    for bi in range(4):
        r = [x for x in results if x["bin_idx"] == bi and x["horizon"] == "Lag 1"][0]
        pr(f"  {BIN_LABELS[bi]}: {r['n']:,}", end="")
    pr()

    # Lag 1 sign pattern
    signs = extract_sign_pattern(results, "Lag 1")
    expected = ["-", "+", "+", "+"]
    match = signs == expected
    pr(f"  Lag 1 sign pattern: {signs}  (expected {expected})  {'MATCH' if match else 'MISMATCH'}")

    # Conservation
    lag1_sum = sum(r["mean"] * r["n"] for r in results
                   if r["horizon"] == "Lag 1" and r["n"] > 0)
    lag1_n = sum(r["n"] for r in results if r["horizon"] == "Lag 1")
    if lag1_n > 0:
        cons_mean = lag1_sum / lag1_n
        pr(f"  Conservation (Lag 1): weighted mean = {cons_mean:+.5f}, N = {lag1_n:,}")


def print_comparison_table(all_splits):
    """Print side-by-side comparison of Lag 1 across splits."""
    pr("\n\n" + "=" * 120)
    pr("  COMPARISON TABLE: Lag 1 displacement across splits")
    pr("=" * 120)

    # Header
    hdr = f"  {'Split':>40}"
    for bl in BIN_LABELS:
        hdr += f"  {bl:>14}"
    hdr += f"  {'Conserv':>10}  {'Sign?':>6}"
    pr(hdr)
    pr("  " + "-" * 120)

    # 33-EEZ benchmark
    row = f"  {'33-EEZ benchmark':>40}"
    for bm, bt in BENCH_LAG1:
        row += f"  {bm:+.4f}({bt:+.1f})"
    row += f"  {'---':>10}  {'(-+++)':>6}"
    pr(row)

    for label, results, meta in all_splits:
        signs = extract_sign_pattern(results, "Lag 1")
        sign_str = "".join({"+": "+", "-": "-", "?": "?", "0": "0"}[s] for s in signs)
        expected_match = signs == ["-", "+", "+", "+"]

        lag1_sum = sum(r["mean"] * r["n"] for r in results
                       if r["horizon"] == "Lag 1" and r["n"] > 0)
        lag1_n = sum(r["n"] for r in results if r["horizon"] == "Lag 1")
        cons = lag1_sum / lag1_n if lag1_n > 0 else np.nan

        row = f"  {label:>40}"
        for bi in range(4):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon"] == "Lag 1"][0]
            if r["n"] == 0:
                row += f"  {'---':>14}"
            else:
                row += f"  {r['mean']:+.4f}({r['t']:+.1f})"
        row += f"  {cons:+.5f}" if np.isfinite(cons) else f"  {'---':>10}"
        row += f"  {'(' + sign_str + ')':>6}"
        if expected_match:
            row += "  OK"
        else:
            row += "  XX"
        pr(row)

    # EEZ-clustered t-stats
    pr(f"\n  {'':>40}", end="")
    for bl in BIN_LABELS:
        pr(f"  {'(EEZ-cl t)':>14}", end="")
    pr()
    pr("  " + "-" * 120)

    for label, results, _ in all_splits:
        row = f"  {label:>40}"
        for bi in range(4):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon"] == "Lag 1"][0]
            if r["n_eez"] < 2:
                row += f"  {'---':>14}"
            else:
                row += f"  {r['mean']:+.4f}({r['t_cl']:+.1f})"
        pr(row)

    # Surge comparison
    pr(f"\n\n{'='*120}")
    pr("  COMPARISON TABLE: Surge (k=0) across splits")
    pr("=" * 120)

    hdr = f"  {'Split':>40}"
    for bl in BIN_LABELS:
        hdr += f"  {bl:>14}"
    pr(hdr)
    pr("  " + "-" * 105)

    row = f"  {'33-EEZ benchmark':>40}"
    for bm, bt in BENCH_SURGE:
        row += f"  {bm:+.4f}({bt:+.1f})"
    pr(row)

    for label, results, _ in all_splits:
        row = f"  {label:>40}"
        for bi in range(4):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon"] == "Surge"][0]
            if r["n"] == 0:
                row += f"  {'---':>14}"
            else:
                row += f"  {r['mean']:+.4f}({r['t']:+.1f})"
        pr(row)


def print_overlap_analysis(eez_sets, all_eezs_in_cache):
    """Print overlap of each DFI-based EEZ set with the original 33."""
    pr(f"\n\n{'='*90}")
    pr("  EEZ SET OVERLAP ANALYSIS")
    pr(f"{'='*90}")

    orig_in_cache = ORIG_33 & all_eezs_in_cache
    pr(f"  Original 33 EEZs in cache: {len(orig_in_cache)}/{len(ORIG_33)}")

    for label, eez_set in eez_sets:
        overlap = eez_set & ORIG_33
        only_new = eez_set - ORIG_33
        only_old = ORIG_33 - eez_set
        jaccard = len(overlap) / len(eez_set | ORIG_33) if len(eez_set | ORIG_33) > 0 else 0
        pr(f"\n  {label}:")
        pr(f"    Size: {len(eez_set)}")
        pr(f"    Overlap with ORIG_33: {len(overlap)} ({100*len(overlap)/len(ORIG_33):.0f}%)")
        pr(f"    New EEZs (not in ORIG_33): {len(only_new)}")
        pr(f"    ORIG_33 missed: {len(only_old)}")
        pr(f"    Jaccard similarity: {jaccard:.3f}")
        if len(only_new) <= 20:
            pr(f"    New EEZ IDs: {sorted(only_new)}")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    t_total = time()

    # ── Step 1: Load DFI panel and compute treatment intensity ────────
    eez_stats = load_dfi_panel()

    # ── Step 2: Load cache ────────────────────────────────────────────
    data = load_cache()
    all_eezs_cache = set(int(e) for e in np.unique(data["cell_eez_arr"]) if e >= 0)

    pr(f"\nTotal EEZs in cache: {len(all_eezs_cache)}")
    pr(f"Total EEZs in DFI panel: {len(eez_stats)}")

    # Restrict to EEZs present in both cache and DFI panel
    cache_eez_set = all_eezs_cache
    eez_stats = eez_stats[eez_stats["eez_id"].isin(cache_eez_set)].copy()
    pr(f"EEZs in both: {len(eez_stats)}")

    # ── Step 3: Build EEZ selection sets ──────────────────────────────

    # Sort by different metrics
    by_mean = eez_stats.sort_values("dfi_mean", ascending=False)
    by_var = eez_stats.sort_values("dfi_var", ascending=False)
    by_max = eez_stats.sort_values("dfi_max", ascending=False)

    # Print top EEZs for each metric
    pr(f"\n{'='*90}")
    pr("  TOP EEZs BY DFI TREATMENT INTENSITY")
    pr(f"{'='*90}")

    pr(f"\n  Top 30 by mean DFI V2 (persistent dark fishing):")
    pr(f"  {'EEZ':>8}  {'Mean DFI':>10}  {'Var DFI':>10}  {'Max DFI':>10}  {'Months':>8}  {'In ORIG_33?':>12}")
    for _, row in by_mean.head(30).iterrows():
        in_orig = "YES" if int(row["eez_id"]) in ORIG_33 else ""
        pr(f"  {int(row['eez_id']):>8}  {row['dfi_mean']:>10.4f}  {row['dfi_var']:>10.4f}  "
           f"{row['dfi_max']:>10.4f}  {int(row['n_months']):>8}  {in_orig:>12}")

    pr(f"\n  Top 30 by DFI V2 variance (episodic dark fishing):")
    pr(f"  {'EEZ':>8}  {'Mean DFI':>10}  {'Var DFI':>10}  {'Max DFI':>10}  {'Months':>8}  {'In ORIG_33?':>12}")
    for _, row in by_var.head(30).iterrows():
        in_orig = "YES" if int(row["eez_id"]) in ORIG_33 else ""
        pr(f"  {int(row['eez_id']):>8}  {row['dfi_mean']:>10.4f}  {row['dfi_var']:>10.4f}  "
           f"{row['dfi_max']:>10.4f}  {int(row['n_months']):>8}  {in_orig:>12}")

    pr(f"\n  Top 30 by max DFI V2 (peak intensity):")
    pr(f"  {'EEZ':>8}  {'Mean DFI':>10}  {'Var DFI':>10}  {'Max DFI':>10}  {'Months':>8}  {'In ORIG_33?':>12}")
    for _, row in by_max.head(30).iterrows():
        in_orig = "YES" if int(row["eez_id"]) in ORIG_33 else ""
        pr(f"  {int(row['eez_id']):>8}  {row['dfi_mean']:>10.4f}  {row['dfi_var']:>10.4f}  "
           f"{row['dfi_max']:>10.4f}  {int(row['n_months']):>8}  {in_orig:>12}")

    # Build selection sets
    top30_mean_set = set(by_mean.head(30)["eez_id"].astype(int))
    top40_mean_set = set(by_mean.head(40)["eez_id"].astype(int))
    top50_mean_set = set(by_mean.head(50)["eez_id"].astype(int))
    top30_var_set = set(by_var.head(30)["eez_id"].astype(int))
    top30_max_set = set(by_max.head(30)["eez_id"].astype(int))

    # ── Step 4: Overlap analysis ──────────────────────────────────────
    eez_sets_for_overlap = [
        ("Top 30 by mean DFI", top30_mean_set),
        ("Top 40 by mean DFI", top40_mean_set),
        ("Top 50 by mean DFI", top50_mean_set),
        ("Top 30 by DFI variance", top30_var_set),
        ("Top 30 by max DFI", top30_max_set),
    ]
    print_overlap_analysis(eez_sets_for_overlap, all_eezs_cache)

    # ── Step 5: Compute spatial profiles ──────────────────────────────

    eez_counts = data["eez_cell_counts"]
    all_splits = []
    splits_to_run = [
        ("Top 30 by mean DFI", top30_mean_set),
        ("Top 40 by mean DFI", top40_mean_set),
        ("Top 50 by mean DFI", top50_mean_set),
        ("Top 30 by DFI variance", top30_var_set),
        ("Top 30 by max DFI", top30_max_set),
    ]

    for label, eez_set in splits_to_run:
        pr(f"\n\n>>> SPLIT: {label}")
        n_cells_in_set = sum(eez_counts.get(e, 0) for e in eez_set & cache_eez_set)

        # Count surge EEZ-months in this subset
        n_surge_ym = sum(1 for (eid, ym) in data["surge_by_eez_ym"]
                         if eid in eez_set)

        bs, bsq, bc, bes = compute_spatial_profile(
            data, eez_subset=eez_set, label=label
        )
        results = compute_stats(bs, bsq, bc, bes)
        print_profile_table(results, label,
                            n_eez_total=len(eez_set & cache_eez_set),
                            n_cells_total=n_cells_in_set,
                            n_surge_eez_months=n_surge_ym)
        all_splits.append((label, results, None))

    # ── Step 6: Comparison tables ─────────────────────────────────────
    print_comparison_table(all_splits)

    # ── Step 7: Summary diagnostics ───────────────────────────────────
    pr(f"\n\n{'='*90}")
    pr("  ROBUSTNESS SUMMARY")
    pr(f"{'='*90}")

    n_match = 0
    for label, results, _ in all_splits:
        signs = extract_sign_pattern(results, "Lag 1")
        match = signs == ["-", "+", "+", "+"]
        lag1_bin0 = [r for r in results
                     if r["bin_idx"] == 0 and r["horizon"] == "Lag 1"][0]
        if match:
            n_match += 1
        status = "OK" if match else "XX"
        t_str = f"t={lag1_bin0['t']:+.1f}" if lag1_bin0["n"] > 0 else "---"
        tcl_str = (f"t_cl={lag1_bin0['t_cl']:+.1f}"
                   if lag1_bin0["n_eez"] > 1 else "---")
        pr(f"  {label:>40}  Lag1 sign={signs}  "
           f"bin0: {lag1_bin0['mean']:+.4f} {t_str} {tcl_str}  [{status}]")

    pr(f"\n  Sign pattern matches: {n_match}/{len(all_splits)} splits")

    # ── Step 8: Detailed EEZ-clustered analysis for best split ────────
    pr(f"\n\n{'='*90}")
    pr("  DETAILED EEZ-CLUSTERED ANALYSIS")
    pr(f"{'='*90}")

    for label, results, _ in all_splits:
        pr(f"\n  {label}:")
        for bi in range(4):
            for hi_name in ["Lag 1", "Lag 2"]:
                r = [x for x in results
                     if x["bin_idx"] == bi and x["horizon"] == hi_name][0]
                if r["n_eez"] >= 2:
                    pr(f"    {BIN_LABELS[bi]:>12} {hi_name}: "
                       f"mean={r['mean']:+.5f}, "
                       f"t_simple={r['t']:+.1f}{sig(r['t'])}, "
                       f"t_cluster={r['t_cl']:+.1f}{sig(r['t_cl'])}, "
                       f"N={r['n']:,}, G={r['n_eez']}")

    # ── Step 9: Lag 2 comparison (strongest result in IRF) ────────────
    pr(f"\n\n{'='*90}")
    pr("  LAG 2 COMPARISON (strongest in IRF)")
    pr(f"{'='*90}")

    hdr = f"  {'Split':>40}"
    for bl in BIN_LABELS:
        hdr += f"  {bl:>14}"
    pr(hdr)
    pr("  " + "-" * 105)

    for label, results, _ in all_splits:
        row = f"  {label:>40}"
        for bi in range(4):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon"] == "Lag 2"][0]
            if r["n"] == 0:
                row += f"  {'---':>14}"
            else:
                row += f"  {r['mean']:+.4f}({r['t']:+.1f})"
        pr(row)

    pr(f"\n  (EEZ-clustered t-stats for Lag 2):")
    for label, results, _ in all_splits:
        row = f"  {label:>40}"
        for bi in range(4):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon"] == "Lag 2"][0]
            if r["n_eez"] < 2:
                row += f"  {'---':>14}"
            else:
                row += f"  {r['mean']:+.4f}({r['t_cl']:+.1f})"
        pr(row)

    pr(f"\n  Total time: {time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
