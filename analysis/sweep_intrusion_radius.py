#!/usr/bin/env python3
"""
Sweep intrusion-zone upper boundary (0-X km) to find the radius
that maximizes the negative Lag 1 ΔAIS magnitude.

Uses the V2 cell panel cache. Reports mean ΔAIS at Lag 1 for cells
within Chebyshev distance 0 to X grid cells (~0 to X*10 km) from
the nearest surge cell.

Usage:
    python3 analysis/sweep_intrusion_radius.py
"""
import os
import sys
import warnings
from time import time

import numpy as np
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")


def pr(*a, **kw):
    print(*a, **kw, flush=True)


def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12:
        yr += 1
        mo -= 12
    while mo <= 0:
        yr -= 1
        mo += 12
    return yr * 100 + mo


def main():
    t0 = time()
    pr("Loading cache...")
    d = np.load(CACHE, allow_pickle=False)

    cell_id = d["cell_id"]
    eez_id = d["eez_id"]
    yyyymm = d["yyyymm"]
    y = d["y"]
    v2_50 = d["v2_50"]

    N = len(y)
    pr(f"  {N:,} obs loaded ({time()-t0:.0f}s)")

    # Unique cells
    unique_cells, cell_inverse = np.unique(cell_id, return_inverse=True)
    n_uc = len(unique_cells)

    cell_ilat = (unique_cells // 10000).astype(np.int32)
    cell_ilon = (unique_cells % 10000).astype(np.int32)

    # Cell -> EEZ
    cell_eez = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez[ci] == -1:
            cell_eez[ci] = int(eez_id[i])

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

    pr(f"  y_matrix: ({n_uc:,}, {n_yms}) ({time()-t0:.0f}s)")

    # Surge events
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

    # EEZ -> cell indices
    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez[ci])
        if eid < 0:
            continue
        if eid not in eez_cell_indices:
            eez_cell_indices[eid] = []
        eez_cell_indices[eid].append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    del d, cell_id, eez_id, yyyymm, y, v2_50

    pr(f"  {len(surge_by_eez_ym):,} EEZ-months with surges ({time()-t0:.0f}s)")

    # ── Sweep: for each upper bound (1..25 grid cells), compute mean ΔAIS at Lag 1
    MAX_RADIUS = 25  # 250 km
    # We'll also compute Lag 2 and Surge for context

    # Pre-compute: for each EEZ-month surge, get Chebyshev distances for all cells
    # Then for each radius threshold, accumulate stats

    # To avoid recomputing distances for every radius, compute once and store
    # min distances per cell per surge event

    pr("\nComputing distances and accumulating stats...")

    # Accumulators: radius -> {horizon: (sum, sumsq, count)}
    HORIZONS = {"Surge": 0, "Lag 1": 1, "Lag 2": 2, "Lag 3": 3}
    accum = {}
    for r in range(1, MAX_RADIUS + 1):
        accum[r] = {h: [0.0, 0.0, 0] for h in HORIZONS}

    n_events = len(surge_by_eez_ym)
    processed = 0
    t_start = time()

    for (eid, ym_surge), surge_cidx in surge_by_eez_ym.items():
        processed += 1
        if processed % 5000 == 0:
            pr(f"  {processed:,}/{n_events:,} ({time()-t_start:.0f}s)")

        eid = int(eid)
        ym_surge = int(ym_surge)

        eez_ci = eez_cell_indices.get(eid)
        if eez_ci is None or len(surge_cidx) == 0:
            continue

        # Surge cell coords
        s_lats = cell_ilat[surge_cidx].astype(np.float64)
        s_lons = cell_ilon[surge_cidx].astype(np.float64)
        surge_coords = np.column_stack([s_lats, s_lons])

        # EEZ cell coords
        e_lats = cell_ilat[eez_ci].astype(np.float64)
        e_lons = cell_ilon[eez_ci].astype(np.float64)
        eez_coords = np.column_stack([e_lats, e_lons])

        # Chebyshev distance from each EEZ cell to nearest surge cell
        tree = cKDTree(surge_coords)
        dists, _ = tree.query(eez_coords, p=np.inf)
        min_dist = dists.astype(np.int32)

        # For each horizon, get ΔAIS values
        for h_name, h_offset in HORIZONS.items():
            ym_target = ym_add(ym_surge, h_offset)
            ym_idx = ym_to_idx.get(ym_target)
            if ym_idx is None:
                continue

            y_vals = y_matrix[eez_ci, ym_idx]
            has_y = np.isfinite(y_vals)

            # For each radius, accumulate cells within 0..r
            for r in range(1, MAX_RADIUS + 1):
                mask = (min_dist <= r) & has_y
                if mask.any():
                    vals = y_vals[mask]
                    accum[r][h_name][0] += vals.sum()
                    accum[r][h_name][1] += (vals * vals).sum()
                    accum[r][h_name][2] += len(vals)

    pr(f"\n  Done in {time()-t_start:.0f}s\n")

    # ── Report results
    pr(f"{'Radius':>8}  {'~km':>6}  ", end="")
    for h in HORIZONS:
        pr(f"  {'mean':>8} {'t':>7} {'N':>10}", end="")
        pr(f"  |", end="")
    pr()
    pr("-" * 120)

    best_lag1_r = 1
    best_lag1_mean = 0.0

    for r in range(1, MAX_RADIUS + 1):
        pr(f"{r:>8}  {r*10:>5}km", end="")
        for h_name in HORIZONS:
            s, sq, n = accum[r][h_name]
            if n > 0:
                mean_val = s / n
                var_val = sq / n - mean_val ** 2
                se = np.sqrt(max(var_val, 0) / n) if n > 1 else np.inf
                t_stat = mean_val / se if se > 1e-15 else 0.0
                pr(f"  {mean_val:+.5f} {t_stat:+7.1f} {n:>10,}", end="")

                if h_name == "Lag 1" and mean_val < best_lag1_mean:
                    best_lag1_mean = mean_val
                    best_lag1_r = r
            else:
                pr(f"  {'---':>8} {'---':>7} {'---':>10}", end="")
            pr(f"  |", end="")
        pr()

    pr(f"\n  Maximum negative Lag 1 magnitude at radius = {best_lag1_r} "
       f"grid cells (~{best_lag1_r * 10} km): mean = {best_lag1_mean:+.5f}")

    pr(f"\n  Total time: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
