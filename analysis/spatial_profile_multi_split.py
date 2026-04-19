#!/usr/bin/env python3
"""
Spatial displacement profile across multiple EEZ sample splits.

Tests robustness of the 4-bin x 6-horizon spatial profile by computing it
on different EEZ subsets. Uses the V2 cell panel cache (cell_panel_v2_cache.npz).

Bins (Chebyshev distance in grid cells, ~10km each):
  0-5   (~0-50km)    = intrusion zone
  6-10  (~60-100km)  = near relocation
  11-20 (~110-200km) = far relocation
  21-50 (~210-500km) = distant

Horizons: Lead 2, Lead 1, Surge (k=0), Lag 1, Lag 2, Lag 3

Splits:
  1. Full sample (all 217 EEZs)
  2. Offshore only (dist_shore >= 100 km)
  3. Top 100 EEZs by cell count
  4. Top 50 EEZs by cell count
  5. Random 50% of EEZs (3 draws, seeds 1-3)
  6. Excluding the original 33
  7. Non-"both methods" EEZs only (complement of displacement candidates)

Usage:
    python3 analysis/spatial_profile_multi_split.py
"""
import os
import sys
import gc
import warnings
from time import time

import numpy as np
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")

# ── Constants ─────────────────────────────────────────────────────────

ORIG_33 = {
    5678, 5684, 8315, 8316, 8325, 8328, 8332, 8333, 8351, 8353, 8360,
    8372, 8373, 8386, 8400, 8404, 8418, 8426, 8440, 8448, 8449, 8461,
    8476, 8477, 8480, 8488, 21796, 48950, 48955, 48961, 48966, 48973, 50167,
}

# "Both methods" displacement candidate set (36 EEZs from ais_displacement_candidates)
BOTH_METHODS = {
    5678, 5684, 8315, 8316, 8325, 8328, 8332, 8333, 8339, 8351, 8353,
    8355, 8360, 8372, 8373, 8386, 8400, 8404, 8418, 8426, 8440, 8448,
    8449, 8461, 8476, 8477, 8480, 8488, 21787, 21796, 48950, 48955,
    48961, 48966, 48973, 50167,
}

BIN_EDGES = [(0, 5), (6, 10), (11, 20), (21, 50)]
BIN_LABELS = ["0-50 km", "60-100 km", "110-200 km", "210-500 km"]
HORIZONS = [-2, -1, 0, 1, 2, 3]
HORIZON_NAMES = ["Lead 2", "Lead 1", "Surge", "Lag 1", "Lag 2", "Lag 3"]

# 33-EEZ benchmarks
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


# ── Data loading and indexing ─────────────────────────────────────────

def load_cache():
    """Load the V2 cell panel cache and build indexing structures.

    Returns dict with:
        y_matrix: (n_cells, n_months) float32, NaN where unobserved
        cell_eez_arr: (n_cells,) int64, EEZ id per unique cell
        cell_ilat_arr, cell_ilon_arr: (n_cells,) int32, grid coords
        cell_dist_shore: (n_cells,) float64, min dist to shore across obs
        surge_by_eez_ym: dict (eez_id, yyyymm) -> array of cell indices that surged
        eez_cell_indices: dict eez_id -> array of cell indices
        ym_to_idx: dict yyyymm -> column index in y_matrix
        all_yms: sorted array of unique yyyymm values
        n_cells, n_months: dimensions
    """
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

    # Cell -> index mapping
    cell_to_idx = np.empty(unique_cells.max() + 1, dtype=np.int32)
    cell_to_idx[:] = -1
    for i, c in enumerate(unique_cells):
        cell_to_idx[c] = i

    # Cell -> EEZ (take first observed)
    cell_eez_arr = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez_arr[ci] == -1:
            cell_eez_arr[ci] = int(eez_id[i])

    # Cell -> min dist to shore (take minimum across observations to handle NaN)
    cell_dist_shore = np.full(n_uc, np.nan, dtype=np.float64)
    for i in range(N):
        ci = cell_inverse[i]
        d_val = dist_shore[i]
        if np.isfinite(d_val):
            if np.isnan(cell_dist_shore[ci]) or d_val < cell_dist_shore[ci]:
                cell_dist_shore[ci] = d_val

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

    # Compute cell counts per EEZ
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
        "cell_dist_shore": cell_dist_shore,
        "surge_by_eez_ym": surge_by_eez_ym,
        "eez_cell_indices": eez_cell_indices,
        "eez_cell_counts": eez_cell_counts,
        "ym_to_idx": ym_to_idx,
        "all_yms": all_yms,
        "n_cells": n_uc,
        "n_months": n_yms,
    }


# ── Spatial profile computation ──────────────────────────────────────

def compute_spatial_profile(data, eez_subset=None, cell_mask=None, label=""):
    """Compute 4-bin x 6-horizon spatial displacement profile.

    Args:
        data: dict from load_cache()
        eez_subset: set of EEZ IDs to include (None = all)
        cell_mask: boolean array (n_cells,) of cells to include (None = all)
        label: string label for progress messages

    Returns:
        bin_sum: (4, 6) float64
        bin_sumsq: (4, 6) float64
        bin_count: (4, 6) int64
        bin_eez_sums: dict (bin_idx, horizon_idx) -> dict(eez_id -> (sum, sumsq, count))
    """
    y_matrix = data["y_matrix"]
    cell_ilat = data["cell_ilat_arr"]
    cell_ilon = data["cell_ilon_arr"]
    cell_eez = data["cell_eez_arr"]
    surge_by_eez_ym = data["surge_by_eez_ym"]
    eez_cell_indices = data["eez_cell_indices"]
    ym_to_idx = data["ym_to_idx"]

    bin_sum = np.zeros((4, 6), dtype=np.float64)
    bin_sumsq = np.zeros((4, 6), dtype=np.float64)
    bin_count = np.zeros((4, 6), dtype=np.int64)

    # For EEZ-clustered SEs: accumulate per-EEZ running sums
    # (bin, horizon) -> {eez_id: [sum, sumsq, count]}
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

        # Apply cell mask if provided
        if cell_mask is not None:
            eez_ci_masked = eez_ci[cell_mask[eez_ci]]
            surge_cidx_masked = surge_cidx[cell_mask[surge_cidx]]
        else:
            eez_ci_masked = eez_ci
            surge_cidx_masked = surge_cidx

        if len(surge_cidx_masked) == 0 or len(eez_ci_masked) == 0:
            continue

        # Surge cell coordinates (i_lat, i_lon)
        s_lats = cell_ilat[surge_cidx_masked].astype(np.float64)
        s_lons = cell_ilon[surge_cidx_masked].astype(np.float64)
        surge_coords = np.column_stack([s_lats, s_lons])

        # EEZ cell coordinates
        e_lats = cell_ilat[eez_ci_masked].astype(np.float64)
        e_lons = cell_ilon[eez_ci_masked].astype(np.float64)
        eez_coords = np.column_stack([e_lats, e_lons])

        # Build KDTree for surge cells, Chebyshev (p=inf)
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

            y_vals = y_matrix[eez_ci_masked, ym_idx]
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

                    # Accumulate per-EEZ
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
    """Compute mean, simple t-stat, and EEZ-clustered t-stat for each bin x horizon.

    Returns:
        results: list of dicts with keys: bin, horizon, mean, se, t, t_cl, n, n_eez,
                                           conservation_mean
    """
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

            # EEZ-clustered SE: compute per-EEZ means, then SE = std/sqrt(G)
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


def conservation_test(bin_sum, bin_count, horizon_idx):
    """Weighted mean across all bins at a given horizon."""
    total_sum = sum(bin_sum[bi, horizon_idx] for bi in range(4))
    total_n = sum(int(bin_count[bi, horizon_idx]) for bi in range(4))
    if total_n > 0:
        return total_sum / total_n, total_n
    return np.nan, 0


# ── Reporting ────────────────────────────────────────────────────────

def print_profile_table(results, label, n_eez_total=0, n_cells_total=0):
    """Print the 4-bin x 6-horizon table for a split."""
    pr(f"\n{'='*90}")
    pr(f"  {label}")
    if n_eez_total > 0 or n_cells_total > 0:
        pr(f"  EEZs: {n_eez_total}, Cells: {n_cells_total:,}")
    pr(f"{'='*90}")

    # Header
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

    # t-stats (simple)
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

    # Conservation test at lag 1
    # Recompute from results
    lag1_sum = sum(r["mean"] * r["n"] for r in results
                   if r["horizon"] == "Lag 1" and r["n"] > 0)
    lag1_n = sum(r["n"] for r in results if r["horizon"] == "Lag 1")
    if lag1_n > 0:
        cons_mean = lag1_sum / lag1_n
        pr(f"  Conservation (Lag 1): weighted mean = {cons_mean:+.5f}, N = {lag1_n:,}")


def print_comparison_table(all_splits):
    """Print side-by-side comparison of key metrics across splits."""
    pr("\n\n" + "=" * 120)
    pr("  COMPARISON TABLE: Lag 1 displacement across splits")
    pr("=" * 120)

    # Header
    hdr = f"  {'Split':>35}"
    for bl in BIN_LABELS:
        hdr += f"  {bl:>14}"
    hdr += f"  {'Conserv':>10}  {'Sign?':>6}"
    pr(hdr)
    pr("  " + "-" * 115)

    # 33-EEZ benchmark
    row = f"  {'33-EEZ benchmark':>35}"
    for bm, bt in BENCH_LAG1:
        row += f"  {bm:+.4f}({bt:+.1f})"
    row += f"  {'---':>10}  {'(-+++)':>6}"
    pr(row)

    for label, results, _ in all_splits:
        signs = extract_sign_pattern(results, "Lag 1")
        sign_str = "".join({"+" : "+", "-": "-", "?": "?", "0": "0"}[s] for s in signs)
        expected_match = signs == ["-", "+", "+", "+"]

        # Conservation
        lag1_sum = sum(r["mean"] * r["n"] for r in results
                       if r["horizon"] == "Lag 1" and r["n"] > 0)
        lag1_n = sum(r["n"] for r in results if r["horizon"] == "Lag 1")
        cons = lag1_sum / lag1_n if lag1_n > 0 else np.nan

        row = f"  {label:>35}"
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

    # Same for EEZ-clustered t-stats
    pr(f"\n  {'':>35}", end="")
    for bl in BIN_LABELS:
        pr(f"  {'(EEZ-cl t)':>14}", end="")
    pr()
    pr("  " + "-" * 115)

    for label, results, _ in all_splits:
        row = f"  {label:>35}"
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

    hdr = f"  {'Split':>35}"
    for bl in BIN_LABELS:
        hdr += f"  {bl:>14}"
    pr(hdr)
    pr("  " + "-" * 100)

    row = f"  {'33-EEZ benchmark':>35}"
    for bm, bt in BENCH_SURGE:
        row += f"  {bm:+.4f}({bt:+.1f})"
    pr(row)

    for label, results, _ in all_splits:
        row = f"  {label:>35}"
        for bi in range(4):
            r = [x for x in results if x["bin_idx"] == bi and x["horizon"] == "Surge"][0]
            if r["n"] == 0:
                row += f"  {'---':>14}"
            else:
                row += f"  {r['mean']:+.4f}({r['t']:+.1f})"
        pr(row)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    t_total = time()

    data = load_cache()
    n_cells = data["n_cells"]
    cell_eez = data["cell_eez_arr"]
    cell_dist = data["cell_dist_shore"]
    eez_counts = data["eez_cell_counts"]
    all_eezs = set(int(e) for e in np.unique(cell_eez) if e >= 0)

    pr(f"\nTotal EEZs: {len(all_eezs)}, Total cells: {n_cells:,}")
    pr(f"ORIG_33 EEZs present: {len(ORIG_33 & all_eezs)} of {len(ORIG_33)}")
    pr(f"BOTH_METHODS EEZs present: {len(BOTH_METHODS & all_eezs)} of {len(BOTH_METHODS)}")

    all_splits = []

    # ── Split 1: Full sample ─────────────────────────────────────────
    pr("\n\n>>> SPLIT 1: Full sample (all EEZs)")
    bs, bsq, bc, bes = compute_spatial_profile(data, eez_subset=None, label="Full")
    results_full = compute_stats(bs, bsq, bc, bes)
    print_profile_table(results_full, "FULL SAMPLE (all 217 EEZs)",
                        n_eez_total=len(all_eezs), n_cells_total=n_cells)
    all_splits.append(("Full (217 EEZs)", results_full, None))

    # ── Split 2: Offshore only (dist_shore >= 100 km) ────────────────
    pr("\n\n>>> SPLIT 2: Offshore only (>= 100 km from shore)")
    offshore_mask = cell_dist >= 100  # NaN -> False, which is correct
    n_offshore_cells = offshore_mask.sum()
    # Determine which EEZs have offshore cells
    offshore_eezs = set()
    for ci in range(n_cells):
        if offshore_mask[ci] and cell_eez[ci] >= 0:
            offshore_eezs.add(int(cell_eez[ci]))

    bs2, bsq2, bc2, bes2 = compute_spatial_profile(
        data, eez_subset=offshore_eezs, cell_mask=offshore_mask, label="Offshore"
    )
    results_offshore = compute_stats(bs2, bsq2, bc2, bes2)
    print_profile_table(results_offshore, "OFFSHORE ONLY (dist_shore >= 100 km)",
                        n_eez_total=len(offshore_eezs),
                        n_cells_total=int(n_offshore_cells))
    all_splits.append(("Offshore (>=100km)", results_offshore, None))

    # ── Split 3: Top 100 EEZs by cell count ──────────────────────────
    pr("\n\n>>> SPLIT 3: Top 100 EEZs by cell count")
    sorted_eezs = sorted(eez_counts.items(), key=lambda x: x[1], reverse=True)
    top100 = set(eid for eid, _ in sorted_eezs[:100])
    top100_cells = sum(cnt for eid, cnt in sorted_eezs[:100])

    bs3, bsq3, bc3, bes3 = compute_spatial_profile(data, eez_subset=top100, label="Top100")
    results_top100 = compute_stats(bs3, bsq3, bc3, bes3)
    print_profile_table(results_top100, "TOP 100 EEZs BY CELL COUNT",
                        n_eez_total=100, n_cells_total=top100_cells)
    all_splits.append(("Top 100 EEZs", results_top100, None))

    # ── Split 4: Top 50 EEZs by cell count ───────────────────────────
    pr("\n\n>>> SPLIT 4: Top 50 EEZs by cell count")
    top50 = set(eid for eid, _ in sorted_eezs[:50])
    top50_cells = sum(cnt for eid, cnt in sorted_eezs[:50])

    bs4, bsq4, bc4, bes4 = compute_spatial_profile(data, eez_subset=top50, label="Top50")
    results_top50 = compute_stats(bs4, bsq4, bc4, bes4)
    print_profile_table(results_top50, "TOP 50 EEZs BY CELL COUNT",
                        n_eez_total=50, n_cells_total=top50_cells)
    all_splits.append(("Top 50 EEZs", results_top50, None))

    # ── Split 5: Random 50% of EEZs (3 draws) ───────────────────────
    eez_list = sorted(all_eezs)
    for seed in [1, 2, 3]:
        pr(f"\n\n>>> SPLIT 5.{seed}: Random 50% of EEZs (seed={seed})")
        rng = np.random.RandomState(seed)
        perm = rng.permutation(eez_list)
        half = set(int(e) for e in perm[:len(perm) // 2])
        half_cells = sum(eez_counts.get(e, 0) for e in half)

        bs5, bsq5, bc5, bes5 = compute_spatial_profile(
            data, eez_subset=half, label=f"Rand50%_s{seed}"
        )
        results_rand = compute_stats(bs5, bsq5, bc5, bes5)
        print_profile_table(results_rand, f"RANDOM 50% OF EEZs (seed={seed})",
                            n_eez_total=len(half), n_cells_total=half_cells)
        all_splits.append((f"Random 50% (s={seed})", results_rand, None))

    # ── Split 6: Excluding the original 33 ───────────────────────────
    pr("\n\n>>> SPLIT 6: Excluding the original 33 EEZs")
    excl_33 = all_eezs - ORIG_33
    excl_cells = sum(eez_counts.get(e, 0) for e in excl_33)

    bs6, bsq6, bc6, bes6 = compute_spatial_profile(
        data, eez_subset=excl_33, label="Excl33"
    )
    results_excl33 = compute_stats(bs6, bsq6, bc6, bes6)
    print_profile_table(results_excl33, "EXCLUDING ORIGINAL 33 EEZs",
                        n_eez_total=len(excl_33), n_cells_total=excl_cells)
    all_splits.append(("Excl. original 33", results_excl33, None))

    # ── Split 7: Non-"both methods" EEZs only ────────────────────────
    pr("\n\n>>> SPLIT 7: Non-'both methods' EEZs only")
    non_both = all_eezs - BOTH_METHODS
    non_both_cells = sum(eez_counts.get(e, 0) for e in non_both)

    bs7, bsq7, bc7, bes7 = compute_spatial_profile(
        data, eez_subset=non_both, label="NonBoth"
    )
    results_nonboth = compute_stats(bs7, bsq7, bc7, bes7)
    print_profile_table(results_nonboth,
                        "NON-'BOTH METHODS' EEZs (complement of displacement candidates)",
                        n_eez_total=len(non_both), n_cells_total=non_both_cells)
    all_splits.append(("Non-both-methods", results_nonboth, None))

    # ── Comparison tables ─────────────────────────────────────────────
    print_comparison_table(all_splits)

    # ── Summary diagnostics ──────────────────────────────────────────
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
        pr(f"  {label:>35}  Lag1 sign={signs}  "
           f"bin0: {lag1_bin0['mean']:+.4f} {t_str} {tcl_str}  [{status}]")

    pr(f"\n  Sign pattern matches: {n_match}/{len(all_splits)} splits")
    pr(f"  Total time: {time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
