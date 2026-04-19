#!/usr/bin/env python3
"""Regenerate within_eez_distance_decay.png with CHL overlay on right axis.

Left axis: ΔAIS z-score at lag 1 by distance bin (existing result)
Right axis: Mean chlorophyll-a (mg/m³) by distance bin (new overlay)

The two series show opposite trends — ΔAIS negative in intrusion zone / positive
in relocation zone, while CHL is highest in intrusion zone and declines with distance.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent.parent

def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""

def compute_chl_by_bin():
    """Compute mean CHL for each distance bin (0-50km, 60-100km, etc.)."""
    t0 = time.time()

    # Load panel for EEZ/cell/surge structure
    df = pd.read_parquet(ROOT / "cell_ais_dfi_merged.parquet",
                         columns=["eez_id", "i_lat", "i_lon", "surge"])

    # Build cell-average CHL
    N_LAT, N_LON = 1800, 3600
    N_CELLS = N_LAT * N_LON
    chl_sum = np.zeros(N_CELLS, dtype=np.float64)
    chl_cnt = np.zeros(N_CELLS, dtype=np.int32)
    for f in sorted((ROOT / "chl_monthly_grid").glob("chl_cell_month_*.parquet")):
        y = int(f.stem.split("_")[-1][:4])
        if y < 2017 or y > 2025:
            continue
        c = pd.read_parquet(f, columns=["i_lat", "i_lon", "chl_mean"])
        lats = c["i_lat"].values.astype(np.int32)
        lons = c["i_lon"].values.astype(np.int32)
        vals = c["chl_mean"].values.astype(np.float64)
        valid = np.isfinite(vals) & (lats >= 0) & (lats < N_LAT) & (lons >= 0) & (lons < N_LON)
        idx = lats[valid] * N_LON + lons[valid]
        chl_sum += np.bincount(idx, weights=vals[valid], minlength=N_CELLS)
        chl_cnt += np.bincount(idx, minlength=N_CELLS).astype(np.int32)

    cell_chl = {}
    for ci in np.where(chl_cnt > 0)[0]:
        cell_chl[(ci // N_LON, ci % N_LON)] = chl_sum[ci] / chl_cnt[ci]

    # Group cells by EEZ, identify surge cells
    eez_cells = {}
    surge_by_eez = {}
    grouped = df.groupby(["eez_id", "i_lat", "i_lon"]).agg(
        ever_surge=("surge", "max")).reset_index()
    for _, row in grouped.iterrows():
        eid = int(row["eez_id"])
        cell = (int(row["i_lat"]), int(row["i_lon"]))
        eez_cells.setdefault(eid, []).append(cell)
        if row["ever_surge"] == 1.0:
            surge_by_eez.setdefault(eid, []).append(cell)

    # Assign cells to distance bins, collect CHL
    bin_edges = [(0, 5), (6, 10), (11, 20), (21, 50)]
    bin_chl = {b: [] for b in range(4)}

    for eid, sc in surge_by_eez.items():
        surge_arr = np.array(sc, dtype=np.int32)
        for clat, clon in eez_cells.get(eid, []):
            dists = np.maximum(np.abs(surge_arr[:, 0] - clat),
                               np.abs(surge_arr[:, 1] - clon))
            min_d = int(np.min(dists))
            for bi, (lo, hi) in enumerate(bin_edges):
                if lo <= min_d <= hi:
                    chl_val = cell_chl.get((clat, clon))
                    if chl_val is not None and np.isfinite(chl_val):
                        bin_chl[bi].append(chl_val)
                    break

    result_means = []
    result_ns = []
    for bi in range(4):
        arr = np.array(bin_chl[bi])
        result_means.append(np.mean(arr) if len(arr) > 0 else np.nan)
        result_ns.append(len(arr))

    print(f"CHL by bin computed in {time.time() - t0:.0f}s", flush=True)
    print(f"  Area mean: {np.average(result_means, weights=result_ns):.3f} mg/m³")
    for bi, (m, n) in enumerate(zip(result_means, result_ns)):
        print(f"  Bin {bi}: CHL={m:.3f}, n={n:,}")
    return result_means, result_ns


def main():
    # Load lag-1 spatial profile data
    profile = pd.read_parquet(ROOT / "extensions" / "gravity_spatial_profile_full.parquet")
    lag1 = profile[profile["lag"] == 1].copy()
    lag1 = lag1.sort_values("bin", key=lambda s: s.map({"0-5": 0, "6-10": 1, "11-20": 2, "21-50": 3}))

    bins = lag1["bin"].values
    means = lag1["mean"].values
    ses = lag1["se_conley50"].values
    ts = lag1["t_conley50"].values
    km_labels = lag1["bin_km"].values

    # Compute CHL by distance bin and cell counts for weighting
    chl_means, chl_ns = compute_chl_by_bin()

    # CHL as deviation from cell-weighted area mean
    chl_arr = np.array(chl_means)
    ns_arr = np.array(chl_ns)
    chl_area_mean = np.average(chl_arr, weights=ns_arr)
    chl_dev = chl_arr - chl_area_mean

    # --- Plot ---
    fig, ax1 = plt.subplots(1, 1, figsize=(13, 8))

    x_pos = np.arange(len(bins))
    bar_width = 0.38

    # Left axis: ΔAIS bars
    colors_ais = ["#E53935", "#1E88E5", "#1E88E5", "#9E9E9E"]
    bars1 = ax1.bar(x_pos - bar_width / 2, means, width=bar_width,
                    yerr=1.96 * ses, capsize=4,
                    color=colors_ais, alpha=0.85, edgecolor="white", linewidth=1.2,
                    label="$\\Delta$AIS z-score (left)", zorder=3)

    # Annotate t-stats on ΔAIS bars
    for i, (m, t) in enumerate(zip(means, ts)):
        if m < 0:
            y_pos = m - 1.96 * ses[i] - 0.001
            va = "top"
        else:
            y_pos = m + 1.96 * ses[i] + 0.001
            va = "bottom"
        ax1.text(x_pos[i] - bar_width / 2, y_pos,
                 f"t={t:+.1f}{sig(t)}",
                 ha="center", va=va,
                 fontsize=15, fontweight="bold", color="#333333")

    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax1.set_ylabel("Mean $\\Delta$AIS z-score (lag 1)", fontsize=19, color="#333333")
    ax1.tick_params(axis="y", labelcolor="#333333")

    # Right axis: CHL deviation from area mean
    ax2 = ax1.twinx()
    chl_colors = ["#2E7D32" if d >= 0 else "#81C784" for d in chl_dev]
    bars2 = ax2.bar(x_pos + bar_width / 2, chl_dev, width=bar_width,
                    color=chl_colors, alpha=0.75, edgecolor="white", linewidth=1.2,
                    label="CHL vs. area mean (right)", zorder=2)

    # Annotate with actual CHL values
    for i, (d, c) in enumerate(zip(chl_dev, chl_means)):
        offset = 0.01 if d >= 0 else -0.01
        va = "bottom" if d >= 0 else "top"
        ax2.text(x_pos[i] + bar_width / 2, d + offset,
                 f"{c:.2f}",
                 ha="center", va=va, fontsize=15, fontweight="bold",
                 color="#2E7D32")

    ax2.set_ylabel("CHL deviation from area mean (mg/m$^3$)", fontsize=19, color="#2E7D32")
    ax2.tick_params(axis="y", labelcolor="#2E7D32")

    # Align zeros: set both axes so 0 is at the same vertical fraction
    ais_lo = min(means.min() - 1.96 * ses.max(), 0) * 1.4
    ais_hi = max(means.max() + 1.96 * ses.max(), 0) * 1.4
    chl_lo = min(chl_dev.min(), 0) * 1.4
    chl_hi = max(chl_dev.max(), 0) * 1.4
    # Fraction of plot below zero should match for both axes
    ais_frac = abs(ais_lo) / (abs(ais_lo) + abs(ais_hi))
    chl_frac = abs(chl_lo) / (abs(chl_lo) + abs(chl_hi))
    # Use the larger fraction for both, so zero aligns
    frac = max(ais_frac, chl_frac)
    # Adjust whichever axis has a smaller below-zero fraction
    if ais_frac < frac:
        ais_lo = -frac * abs(ais_hi) / (1 - frac)
    else:
        ais_hi = (1 - frac) * abs(ais_lo) / frac
    if chl_frac < frac:
        chl_lo = -frac * abs(chl_hi) / (1 - frac)
    else:
        chl_hi = (1 - frac) * abs(chl_lo) / frac
    ax1.set_ylim(ais_lo, ais_hi)
    ax2.set_ylim(chl_lo, chl_hi)

    # Shared x-axis
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{b}\n({km})" for b, km in zip(bins, km_labels)],
                        fontsize=19)
    ax1.set_xlabel("Distance from Nearest Surge Cell", fontsize=19)

    # Combined legend
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2,
               loc="upper right", fontsize=15, frameon=True, framealpha=0.9)

    ax1.set_title("Intrusion Zone and Relocation: Effort Declines Where Productivity Is Highest",
                  fontsize=21, fontweight="bold", pad=10)

    plt.tight_layout()
    path = ROOT / "extensions" / "figures" / "within_eez_distance_decay.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
