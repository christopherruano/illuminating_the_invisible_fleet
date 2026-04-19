#!/usr/bin/env python3
"""
Compute full-period mean DFI v2 across all 108 months and render a global map
in the presentation style (light background, YlOrRd colormap, Robinson projection).

Processes months incrementally to stay within memory (~130MB per month).

Output: index_redux/figures/s2r_fig7_global_dfi_v2_full_period.png
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from time import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "cell_indices_month"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
EEZ_GPKG_PATH = ROOT / "eezs" / "eez_v12.gpkg"

GRID_SHAPE = (1800, 3600)  # 0.1 degree: lat [-90,90), lon [-180,180)
LAT_MIN, LAT_MAX = -60, 75

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def accumulate_dfi():
    """Process all months, accumulate mean DFI per cell using grid arrays."""
    dfi_sum = np.zeros(GRID_SHAPE, dtype=np.float64)
    dfi_count = np.zeros(GRID_SHAPE, dtype=np.int32)

    files = sorted(INDEX_DIR.glob("cell_indices_*.parquet"))
    log.info("Found %d monthly files", len(files))

    for i, fpath in enumerate(files):
        t0 = time()
        yyyymm = fpath.stem.split("_")[-1]

        df = pd.read_parquet(fpath, columns=NEEDED_COLS)
        df = df[df["eez_id"].notna()].copy()

        if len(df) == 0:
            log.warning("  %s: empty after EEZ filter", yyyymm)
            continue

        v2 = compute_v2_for_month(df)
        dfi = v2["dfi_v2"]

        # Map to grid indices
        row = ((df["i_lat"].values * 0.1 - 90.0 + 90.0) * 10).round(0).astype(int)
        col = ((df["i_lon"].values * 0.1 - 180.0 + 180.0) * 10).round(0).astype(int)

        # Wait -- i_lat and i_lon are already integer indices.
        # i_lat=70 means cell_ll_lat = 70*0.1 - 90 = -83.0
        # grid row = i_lat, grid col = i_lon
        row = df["i_lat"].values
        col = df["i_lon"].values

        valid = np.isfinite(dfi) & (row >= 0) & (row < GRID_SHAPE[0]) & \
                (col >= 0) & (col < GRID_SHAPE[1])

        r, c, d = row[valid], col[valid], dfi[valid]
        # Use np.add.at for safe accumulation (handles duplicate indices)
        np.add.at(dfi_sum, (r, c), d)
        np.add.at(dfi_count, (r, c), np.ones(len(d), dtype=np.int32))

        elapsed = time() - t0
        if (i + 1) % 12 == 0 or (i + 1) == len(files):
            log.info("  [%d/%d] %s: %s cells, %.1fs",
                     i + 1, len(files), yyyymm, f"{valid.sum():,}", elapsed)

    # Compute mean
    mean_dfi = np.where(dfi_count > 0, dfi_sum / dfi_count, np.nan)
    log.info("Mean DFI computed: %s cells with data",
             f"{(dfi_count > 0).sum():,}")

    return mean_dfi, dfi_count


def render_map(mean_dfi, dfi_count):
    """Render full-period mean DFI in presentation style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    # Mask cells with no data or negative mean DFI (below-average cells)
    # Show all cells with positive mean DFI (persistent hotspots)
    masked = np.ma.masked_where(np.isnan(mean_dfi) | (mean_dfi <= 0), mean_dfi)
    if masked.count() == 0:
        log.error("No positive mean DFI cells — aborting")
        return

    # Clip latitude range
    lat_row_min = int((LAT_MIN + 90) * 10)
    lat_row_max = int((LAT_MAX + 90) * 10)
    masked[:lat_row_min, :] = np.ma.masked
    masked[lat_row_max:, :] = np.ma.masked

    vmax = float(np.percentile(mean_dfi[mean_dfi > 0], 99.5))

    fig, ax = plt.subplots(1, 1, figsize=(22, 12),
                           subplot_kw={"projection": ccrs.Robinson()})
    ax.set_global()

    lon_edges = np.arange(-180.0, 180.1, 0.1)
    lat_edges = np.arange(-90.0, 90.1, 0.1)

    norm = mcolors.Normalize(vmin=0, vmax=vmax)
    mesh = ax.pcolormesh(lon_edges, lat_edges, masked,
                         transform=ccrs.PlateCarree(),
                         cmap="YlOrRd", norm=norm, rasterized=True)

    ax.add_feature(cfeature.LAND, facecolor="#e0e0e0", edgecolor="none", zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#999999", zorder=3)

    # EEZ boundaries
    if EEZ_GPKG_PATH.exists():
        import geopandas as gpd
        log.info("Loading EEZ boundaries...")
        eez_gdf = gpd.read_file(EEZ_GPKG_PATH)
        eez_gdf = eez_gdf.to_crs(ccrs.Robinson())
        eez_gdf.boundary.plot(ax=ax, color="#aaaaaa", linewidth=0.15, zorder=4)

    cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal",
                        fraction=0.04, pad=0.02, aspect=40)
    cbar.set_label("Mean Dark Fishing Index (z-score)", fontsize=31)

    ax.set_title("Dark Fishing Index — Full Survey Period (2017–2025)",
                 fontsize=38, fontweight="bold")

    n_cells = (dfi_count > 0).sum()
    fig.text(0.5, 0.01,
             f"{n_cells:,} ocean cells  |  275 EEZs  |  108 months  |  "
             f"SAR (0.5) + VIIRS (0.3) + S2 (0.2), residualized z-score",
             ha="center", fontsize=28, color="#666666")

    out = FIG_DIR / "s2r_fig7_global_dfi_v2_full_period.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved %s", out)
    return out


def main():
    t0 = time()
    mean_dfi, dfi_count = accumulate_dfi()
    log.info("Accumulation done in %.1f min", (time() - t0) / 60)
    render_map(mean_dfi, dfi_count)
    log.info("Total time: %.1f min", (time() - t0) / 60)


if __name__ == "__main__":
    main()
