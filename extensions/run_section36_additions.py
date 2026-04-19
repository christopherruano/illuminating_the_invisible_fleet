#!/usr/bin/env python3
"""
Three additions to Section 3.6:
  1. Effort conservation accounting (area-weighted net flow across bins)
  2. Conley bandwidth sensitivity table (25, 50, 100, 150 km)
  3. Ring x lag heatmap figure (Conley 50km t-statistics)
"""
import os, sys, warnings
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
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ============================================================================
# 1. EFFORT CONSERVATION ACCOUNTING
# ============================================================================
def effort_conservation(surge_events, ais_lookup, eez_cells):
    """Compute area-weighted net ΔAIS_z across all distance bins at lag 1.

    If displacement is spatial reallocation (not effort destruction),
    the N-weighted sum across bins should be approximately zero.
    """
    pr("\n" + "=" * 80)
    pr("EFFORT CONSERVATION ACCOUNTING (lag 1)")
    pr("=" * 80)

    # Group surges by EEZ-month
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = []
        surge_by_eez_ym[key].append((slat, slon))

    # Use the same bins as Table 2
    bin_edges = [(0, 5), (6, 10), (11, 20), (21, 50)]
    bin_labels = ["0-5", "6-10", "11-20", "21-50"]
    bin_km = ["~0-50km", "~60-100km", "~110-200km", "~210-500km"]

    bin_vals = {b: [] for b in range(len(bin_edges))}

    t0 = time()
    for idx, ((eid, syear, smonth), surge_locs) in enumerate(surge_by_eez_ym.items()):
        if idx % 500 == 0 and idx > 0:
            pr(f"  EEZ-month {idx:,}/{len(surge_by_eez_ym):,} ({time()-t0:.0f}s)")

        ty, tm = forward_month(syear, smonth, 1)  # lag = 1
        surge_arr = np.array(surge_locs, dtype=float)

        for clat, clon in eez_cells.get(eid, set()):
            dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
            min_dist = int(np.min(dists))

            for b_idx, (lo, hi) in enumerate(bin_edges):
                if lo <= min_dist <= hi:
                    val = ais_lookup.get((eid, clat, clon, ty, tm))
                    if val is not None:
                        bin_vals[b_idx].append(val)
                    break

    pr(f"  Computation done in {time()-t0:.0f}s")

    # Compute accounting
    pr(f"\n  {'Bin':>8} {'~km':>12} {'Mean ΔAIS_z':>13} {'N':>10} {'N×Mean':>12}")
    pr("  " + "-" * 60)

    total_n = 0
    total_weighted = 0.0
    bin_rows = []
    for b_idx in range(len(bin_edges)):
        vals = np.array(bin_vals[b_idx])
        n = len(vals)
        if n < 10:
            continue
        mean_val = np.mean(vals)
        n_times_mean = mean_val * n
        total_n += n
        total_weighted += n_times_mean
        pr(f"  {bin_labels[b_idx]:>8} {bin_km[b_idx]:>12} {mean_val:>+13.6f} {n:>10,} {n_times_mean:>+12.1f}")
        bin_rows.append({"bin": bin_labels[b_idx], "km": bin_km[b_idx],
                         "mean": mean_val, "n": n, "n_times_mean": n_times_mean})

    weighted_mean = total_weighted / total_n if total_n > 0 else 0
    pr(f"\n  Total observations: {total_n:,}")
    pr(f"  N-weighted mean across all bins: {weighted_mean:+.6f}")
    pr(f"  (Intrusion zone total: {bin_rows[0]['n_times_mean']:+.1f}, "
       f"Relocation zones: {sum(r['n_times_mean'] for r in bin_rows[1:]):+.1f})")
    pr(f"  Ratio (relocation/dead): "
       f"{abs(sum(r['n_times_mean'] for r in bin_rows[1:])) / abs(bin_rows[0]['n_times_mean']):.1%}")

    return bin_rows, weighted_mean


# ============================================================================
# 2. CONLEY BANDWIDTH SENSITIVITY TABLE
# ============================================================================
def bandwidth_sensitivity(surge_events, ais_lookup, eez_cells):
    """Re-run distance bins at lag 1 with bandwidths [25, 50, 100, 150] km."""
    pr("\n" + "=" * 80)
    pr("CONLEY BANDWIDTH SENSITIVITY (lag 1, intrusion zone + relocation zone)")
    pr("=" * 80)

    # Group surges by EEZ-month
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = []
        surge_by_eez_ym[key].append((slat, slon))

    bin_edges = [(0, 5), (6, 10), (11, 20), (21, 50)]
    bin_labels = ["0-5", "6-10", "11-20", "21-50"]
    bin_km = ["~0-50km", "~60-100km", "~110-200km", "~210-500km"]
    bandwidths = [25, 50, 100, 150]

    bin_vals = {b: [] for b in range(len(bin_edges))}
    bin_lats = {b: [] for b in range(len(bin_edges))}
    bin_lons = {b: [] for b in range(len(bin_edges))}
    bin_eezs = {b: [] for b in range(len(bin_edges))}

    t0 = time()
    for idx, ((eid, syear, smonth), surge_locs) in enumerate(surge_by_eez_ym.items()):
        if idx % 500 == 0 and idx > 0:
            pr(f"  EEZ-month {idx:,}/{len(surge_by_eez_ym):,} ({time()-t0:.0f}s)")

        ty, tm = forward_month(syear, smonth, 1)
        surge_arr = np.array(surge_locs, dtype=float)

        for clat, clon in eez_cells.get(eid, set()):
            dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
            min_dist = int(np.min(dists))

            for b_idx, (lo, hi) in enumerate(bin_edges):
                if lo <= min_dist <= hi:
                    val = ais_lookup.get((eid, clat, clon, ty, tm))
                    if val is not None:
                        bin_vals[b_idx].append(val)
                        bin_lats[b_idx].append(clat / 10.0)
                        bin_lons[b_idx].append(clon / 10.0)
                        bin_eezs[b_idx].append(eid)
                    break

    pr(f"  Bin collection done in {time()-t0:.0f}s")

    pr(f"\n  Computing Conley SEs at bandwidths: {bandwidths} km")
    pr(f"  {'Bin':>8} {'~km':>12} {'Mean':>10} {'N':>10} " +
       "".join(f"{'t('+str(bw)+'km)':>12}" for bw in bandwidths) +
       f"  {'t(EEZ-cl)':>12}")
    pr("  " + "-" * (45 + 12 * len(bandwidths) + 14))

    results = []
    for b_idx in range(len(bin_edges)):
        vals = np.array(bin_vals[b_idx])
        lats = np.array(bin_lats[b_idx])
        lons = np.array(bin_lons[b_idx])
        eezs = np.array(bin_eezs[b_idx])
        n = len(vals)
        if n < 10:
            continue
        mean_val = np.mean(vals)

        # Conley SEs at all bandwidths
        t0_c = time()
        conley = conley_se_mean(vals, lats, lons, bandwidths=bandwidths)
        pr(f"    {bin_labels[b_idx]}: Conley computed in {time()-t0_c:.0f}s")

        # EEZ-clustered
        cluster_means = []
        for eid in np.unique(eezs):
            m = eezs == eid
            if m.sum() > 0:
                cluster_means.append(np.mean(vals[m]))
        G = len(cluster_means)
        se_cl = np.std(cluster_means, ddof=1) / np.sqrt(G) if G > 1 else np.nan
        t_cl = mean_val / se_cl if (se_cl and se_cl > 0) else 0.0

        row = {"bin": bin_labels[b_idx], "km": bin_km[b_idx],
               "mean": mean_val, "n": n, "G": G, "t_eez_cl": t_cl}
        t_strs = []
        for bw in bandwidths:
            se_bw = conley[bw]
            t_bw = mean_val / se_bw if se_bw > 0 else 0.0
            row[f"t_conley{bw}"] = t_bw
            row[f"se_conley{bw}"] = se_bw
            t_strs.append(f"{t_bw:>+6.2f}{sig(t_bw):3s}")

        results.append(row)
        pr(f"  {bin_labels[b_idx]:>8} {bin_km[b_idx]:>12} {mean_val:>+10.5f} {n:>10,} " +
           "  ".join(t_strs) + f"  {t_cl:>+6.2f}{sig(t_cl):3s}")

    res_df = pd.DataFrame(results)
    out_path = os.path.join(OUT_DIR, "gravity_bandwidth_sensitivity.parquet")
    res_df.to_parquet(out_path, index=False)
    pr(f"\n  Saved: {out_path}")
    return res_df


# ============================================================================
# 3. RING × LAG HEATMAP FIGURE (Conley 50km t-statistics)
# ============================================================================
def ring_lag_heatmap(surge_events, ais_lookup, eez_cells,
                     max_ring=5, max_lag=3):
    """Run ring x lag and produce heatmap of Conley 50km t-stats."""
    pr("\n" + "=" * 80)
    pr(f"RING × LAG HEATMAP (rings 0-{max_ring}, lags 0-{max_lag})")
    pr("=" * 80)

    t0 = time()
    n_surges = len(surge_events)

    # Collect per-observation data for each (ring, lag)
    obs = {(r, l): {"vals": [], "lats": [], "lons": []}
           for r in range(max_ring + 1) for l in range(max_lag + 1)}

    for idx, (eid, slat, slon, syear, smonth) in enumerate(surge_events):
        if idx % 10000 == 0 and idx > 0:
            pr(f"  Processing surge {idx:,}/{n_surges:,} ({time()-t0:.0f}s)")

        cells_in_eez = eez_cells.get(eid, set())

        for lag in range(max_lag + 1):
            ty, tm = forward_month(syear, smonth, lag)
            for ring in range(max_ring + 1):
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
                        d = obs[(ring, lag)]
                        d["vals"].append(val)
                        d["lats"].append(nlat / 10.0)
                        d["lons"].append(nlon / 10.0)

    pr(f"  Ring-lag collection done in {time()-t0:.0f}s")

    # Compute Conley 50km SEs for each (ring, lag)
    pr("\n  Computing Conley 50km SEs...")
    results = []
    beta_grid = np.full((max_ring + 1, max_lag + 1), np.nan)
    t_grid = np.full((max_ring + 1, max_lag + 1), np.nan)

    for ring in range(max_ring + 1):
        for lag in range(max_lag + 1):
            d = obs[(ring, lag)]
            vals = np.array(d["vals"])
            lats = np.array(d["lats"])
            lons = np.array(d["lons"])
            n = len(vals)
            if n < 10:
                continue
            mean_val = np.mean(vals)

            conley = conley_se_mean(vals, lats, lons, bandwidths=[50])
            se_c50 = conley[50]
            t_c50 = mean_val / se_c50 if se_c50 > 0 else 0.0

            beta_grid[ring, lag] = mean_val
            t_grid[ring, lag] = t_c50

            results.append({
                "ring": ring, "lag": lag, "mean": mean_val, "n": n,
                "se_conley50": se_c50, "t_conley50": t_c50
            })
            pr(f"    Ring {ring}, Lag {lag}: β={mean_val:+.5f}, "
               f"t(Con50)={t_c50:+.2f}{sig(t_c50)}, N={n:,}")

    # Save results
    res_df = pd.DataFrame(results)
    out_path = os.path.join(OUT_DIR, "gravity_ring_lag_conley50.parquet")
    res_df.to_parquet(out_path, index=False)
    pr(f"\n  Saved: {out_path}")

    # --- Generate heatmap figure ---
    pr("\n  Generating heatmap figure...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"wspace": 0.35})

    # Panel A: Coefficient (beta) heatmap
    ax = axes[0]
    vmax_beta = max(abs(np.nanmin(beta_grid)), abs(np.nanmax(beta_grid)))
    im_beta = ax.imshow(beta_grid, cmap="RdBu_r", aspect="auto",
                        vmin=-vmax_beta, vmax=vmax_beta,
                        origin="upper")
    ax.set_xticks(range(max_lag + 1))
    ax.set_xticklabels([f"Lag {l}" for l in range(max_lag + 1)])
    ax.set_yticks(range(max_ring + 1))
    ax.set_yticklabels([f"Ring {r}\n(~{r*10}km)" for r in range(max_ring + 1)])
    ax.set_title("(a) Coefficient ($\\beta$)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Forward lag (months)")
    ax.set_ylabel("Chebyshev distance from surge")

    # Annotate cells with beta values and significance stars
    for ring in range(max_ring + 1):
        for lag in range(max_lag + 1):
            b = beta_grid[ring, lag]
            t = t_grid[ring, lag]
            if np.isnan(b):
                continue
            stars = sig(t)
            color = "white" if abs(b) > vmax_beta * 0.55 else "black"
            ax.text(lag, ring, f"{b:+.004f}\n{stars}", ha="center", va="center",
                    fontsize=14, color=color, fontweight="bold" if stars else "normal")

    cb_beta = fig.colorbar(im_beta, ax=ax, shrink=0.8, pad=0.02)
    cb_beta.set_label("$\\Delta$AIS$_z$", fontsize=14)

    # Panel B: t-statistic heatmap
    ax = axes[1]
    # Custom diverging colormap: blue (negative) -> white (zero) -> red (positive)
    # with significance thresholds marked
    vmax_t = max(abs(np.nanmin(t_grid)), abs(np.nanmax(t_grid)))
    vmax_t = max(vmax_t, 3.5)  # ensure scale captures significance thresholds
    im_t = ax.imshow(t_grid, cmap="RdBu_r", aspect="auto",
                     vmin=-vmax_t, vmax=vmax_t,
                     origin="upper")
    ax.set_xticks(range(max_lag + 1))
    ax.set_xticklabels([f"Lag {l}" for l in range(max_lag + 1)])
    ax.set_yticks(range(max_ring + 1))
    ax.set_yticklabels([f"Ring {r}\n(~{r*10}km)" for r in range(max_ring + 1)])
    ax.set_title("(b) $t$-statistic (Conley 50km)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Forward lag (months)")

    # Annotate cells with t-values and significance
    for ring in range(max_ring + 1):
        for lag in range(max_lag + 1):
            t = t_grid[ring, lag]
            if np.isnan(t):
                continue
            stars = sig(t)
            color = "white" if abs(t) > vmax_t * 0.55 else "black"
            ax.text(lag, ring, f"{t:+.1f}\n{stars}", ha="center", va="center",
                    fontsize=14, color=color, fontweight="bold" if stars else "normal")

    cb_t = fig.colorbar(im_t, ax=ax, shrink=0.8, pad=0.02)
    cb_t.set_label("$t$-statistic", fontsize=14)

    fig.suptitle("Ring × Lag: Fishing Ground Degradation from Dark Fishing Surges",
                 fontsize=15, fontweight="bold", y=0.98)

    fig_path = os.path.join(FIG_DIR, "ring_lag_heatmap.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    pr(f"  Saved: {fig_path}")

    return res_df, beta_grid, t_grid


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    t_start = time()
    df = load_data()
    ais_lookup, hrs_lookup, surge_events, eez_cells = build_lookups(df)
    del df

    # 1. Effort conservation accounting
    conservation_rows, weighted_mean = effort_conservation(
        surge_events, ais_lookup, eez_cells)

    # 2. Conley bandwidth sensitivity
    bw_df = bandwidth_sensitivity(surge_events, ais_lookup, eez_cells)

    # 3. Ring x lag heatmap
    rl_df, beta_grid, t_grid = ring_lag_heatmap(
        surge_events, ais_lookup, eez_cells, max_ring=5, max_lag=3)

    pr(f"\nAll done. Total wall time: {time()-t_start:.0f}s")
