#!/usr/bin/env python3
"""
Annotated global DFI map with 3 regional inset panels for thesis introduction.

Layout: global Robinson map (top) + 3 zoomed PlateCarree panels (bottom)
highlighting South China Sea, Gulf of Guinea, and Argentine shelf break.

Caches the accumulated grid to .npz on first run for fast re-rendering.

Output: index_redux/figures/fig1_global_dfi_annotated.png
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
CACHE_PATH = FIG_DIR / "_dfi_grid_cache.npz"

GRID_SHAPE = (1800, 3600)  # 0.1 degree: lat [-90,90), lon [-180,180)
LAT_MIN, LAT_MAX = -60, 75

# Inset regions: (lat_min, lat_max, lon_min, lon_max)
INSETS = [
    {"name": "South China Sea",  "lat": (0, 28),   "lon": (100, 130), "label": "(a)"},
    {"name": "Gulf of Guinea",   "lat": (-10, 15),  "lon": (-25, 15),  "label": "(b)"},
    {"name": "Argentine Shelf",  "lat": (-55, -30), "lon": (-75, -45), "label": "(c)"},
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ── Data accumulation ───────────────────────────────────────────────────

def accumulate_dfi():
    """Process all months into mean DFI grid. Uses .npz cache if available."""
    if CACHE_PATH.exists():
        log.info("Loading cached grid from %s", CACHE_PATH)
        data = np.load(CACHE_PATH)
        return data["mean_dfi"], data["dfi_count"]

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
            continue

        v2 = compute_v2_for_month(df)
        dfi = v2["dfi_v2"]

        row = df["i_lat"].values
        col = df["i_lon"].values

        valid = (np.isfinite(dfi) & (row >= 0) & (row < GRID_SHAPE[0]) &
                 (col >= 0) & (col < GRID_SHAPE[1]))

        r, c, d = row[valid], col[valid], dfi[valid]
        np.add.at(dfi_sum, (r, c), d)
        np.add.at(dfi_count, (r, c), np.ones(len(d), dtype=np.int32))

        elapsed = time() - t0
        if (i + 1) % 12 == 0 or (i + 1) == len(files):
            log.info("  [%d/%d] %s: %s cells, %.1fs",
                     i + 1, len(files), yyyymm, f"{valid.sum():,}", elapsed)

    mean_dfi = np.where(dfi_count > 0, dfi_sum / dfi_count, np.nan)

    np.savez_compressed(CACHE_PATH, mean_dfi=mean_dfi, dfi_count=dfi_count)
    log.info("Cached grid to %s (%s cells with data)",
             CACHE_PATH, f"{(dfi_count > 0).sum():,}")

    return mean_dfi, dfi_count


# ── Rendering ───────────────────────────────────────────────────────────

def render_annotated_map(mean_dfi, dfi_count):
    """Render global DFI map with 3 regional inset panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import matplotlib.gridspec as gridspec
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    # ── Prepare grid data ──
    masked_full = np.ma.masked_where(np.isnan(mean_dfi) | (mean_dfi <= 0), mean_dfi)
    lat_row_min = int((LAT_MIN + 90) * 10)
    lat_row_max = int((LAT_MAX + 90) * 10)
    masked_full[:lat_row_min, :] = np.ma.masked
    masked_full[lat_row_max:, :] = np.ma.masked

    if masked_full.count() == 0:
        log.error("No positive mean DFI cells — aborting")
        return

    vmax = float(np.percentile(mean_dfi[mean_dfi > 0], 99.5))
    norm = mcolors.Normalize(vmin=0, vmax=vmax)

    lon_edges = np.arange(-180.0, 180.1, 0.1)
    lat_edges = np.arange(-90.0, 90.1, 0.1)

    rect_color = "#333333"

    # ── Figure layout ──
    fig = plt.figure(figsize=(22, 15))
    gs = gridspec.GridSpec(
        2, 3, height_ratios=[3, 1.3],
        hspace=0.08, wspace=0.06,
        left=0.02, right=0.98, top=0.95, bottom=0.07,
    )

    # ── Main global map ──
    ax_main = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
    ax_main.set_global()

    mesh = ax_main.pcolormesh(
        lon_edges, lat_edges, masked_full,
        transform=ccrs.PlateCarree(),
        cmap="YlOrRd", norm=norm, rasterized=True,
    )

    ax_main.add_feature(cfeature.LAND, facecolor="#e0e0e0", edgecolor="none", zorder=2)
    ax_main.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#999999", zorder=3)

    # EEZ boundaries on main map
    eez_gdf = None
    if EEZ_GPKG_PATH.exists():
        import geopandas as gpd
        log.info("Loading EEZ boundaries...")
        eez_gdf = gpd.read_file(EEZ_GPKG_PATH)
        eez_rob = eez_gdf.to_crs(ccrs.Robinson())
        eez_rob.boundary.plot(ax=ax_main, color="#bbbbbb", linewidth=0.15, zorder=4)

    # Draw rectangles for each inset region on the main map
    for inset in INSETS:
        lat0, lat1 = inset["lat"]
        lon0, lon1 = inset["lon"]
        lons = [lon0, lon1, lon1, lon0, lon0]
        lats = [lat0, lat0, lat1, lat1, lat0]
        ax_main.plot(lons, lats, transform=ccrs.PlateCarree(),
                     color=rect_color, linewidth=1.8, zorder=10, solid_capstyle="round")
        # Label above the rectangle
        ax_main.text(
            (lon0 + lon1) / 2, lat1 + 2, inset["label"],
            transform=ccrs.PlateCarree(),
            fontsize=31, fontweight="bold", color=rect_color,
            ha="center", va="bottom", zorder=11,
        )

    ax_main.set_title("Dark Fishing Index — Full Survey Period (2017–2025)",
                       fontsize=38, fontweight="bold", pad=10)

    # ── Inset panels ──
    for idx, inset in enumerate(INSETS):
        ax_ins = fig.add_subplot(gs[1, idx], projection=ccrs.PlateCarree())

        lat0, lat1 = inset["lat"]
        lon0, lon1 = inset["lon"]
        ax_ins.set_extent([lon0, lon1, lat0, lat1], crs=ccrs.PlateCarree())

        ax_ins.pcolormesh(
            lon_edges, lat_edges, masked_full,
            transform=ccrs.PlateCarree(),
            cmap="YlOrRd", norm=norm, rasterized=True,
        )

        ax_ins.add_feature(cfeature.LAND, facecolor="#e0e0e0", edgecolor="none", zorder=2)
        ax_ins.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#666666", zorder=3)

        # EEZ boundaries — clip to inset extent for performance
        if eez_gdf is not None:
            from shapely.geometry import box as shapely_box
            clip_geom = shapely_box(lon0, lat0, lon1, lat1)
            eez_clipped = eez_gdf.clip(clip_geom)
            if len(eez_clipped) > 0:
                eez_clipped.boundary.plot(
                    ax=ax_ins, color="#777777", linewidth=0.5, zorder=4,
                )

        # Colored border matching the rectangle on the main map
        for spine in ax_ins.spines.values():
            spine.set_edgecolor(rect_color)
            spine.set_linewidth(2.0)

        # Gridlines
        gl = ax_ins.gridlines(
            draw_labels=True, linewidth=0.25, color="#cccccc",
            linestyle="--", alpha=0.6,
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 11, "color": "#666666"}
        gl.ylabel_style = {"size": 11, "color": "#666666"}

        ax_ins.set_title(
            f"{inset['label']}  {inset['name']}",
            fontsize=31, fontweight="bold", color="#333333", pad=5,
        )

    # ── Colorbar ──
    cbar_ax = fig.add_axes([0.25, 0.045, 0.5, 0.012])
    cbar = fig.colorbar(mesh, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Mean Dark Fishing Index (z-score)", fontsize=31)
    cbar.ax.tick_params(labelsize=28)

    # ── Footer ──
    n_cells = (dfi_count > 0).sum()
    fig.text(
        0.5, 0.008,
        f"{n_cells:,} ocean cells  |  275 EEZs  |  108 months  |  "
        f"SAR (0.5) + VIIRS (0.3) + S2 (0.2), residualized z-score",
        ha="center", fontsize=28, color="#888888",
    )

    out = FIG_DIR / "fig1_global_dfi_annotated.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved %s", out)
    return out


# ── Main ────────────────────────────────────────────────────────────────

def main():
    t0 = time()
    mean_dfi, dfi_count = accumulate_dfi()
    log.info("Grid ready in %.1f min", (time() - t0) / 60)
    render_annotated_map(mean_dfi, dfi_count)
    log.info("Total time: %.1f min", (time() - t0) / 60)


if __name__ == "__main__":
    main()
