#!/usr/bin/env python3
"""
Create seasonal strip maps for Guinea (EEZ ID 8472) showing
uncontested dark fishing cells by month.

Output: intro/map_guinea_seasonal_dominant.png

Seasonality narrative (from data):
  - CNY trough: Jan (~33 dark cells)
  - Spring arrival: Mar-Apr (~72 cells)
  - Peak season 1: May-Jun (~75-81 cells)
  - Monsoon trough: Jul-Aug (~29-35 cells)
  - Rebound / Peak season 2: Oct-Nov (~80 cells)
  - Late-season persistence: Dec (~77 cells)

Selected 6 panels: Jan (CNY trough), Apr (spring peak), Jun (pre-monsoon peak),
                    Aug (monsoon trough), Oct (fall rebound), Nov (annual peak)
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── Configuration ───────────────────────────────────────────────────────
EEZ_ID = 8472
GUINEA_NAME = "Guinea"

# Map extent: Guinea EEZ roughly lat 7-11, lon -18.5 to -13
LON_MIN, LON_MAX = -18.5, -12.5
LAT_MIN, LAT_MAX = 6.5, 11.5
RES = 0.1

# Six representative months showing the full seasonal cycle
PANEL_MONTHS = [1, 4, 6, 8, 10, 11]
MONTH_NAMES = {
    1: "January\nCNY trough",
    4: "April\nSpring peak",
    6: "June\nPre-monsoon peak",
    8: "August\nMonsoon trough",
    10: "October\nFall rebound",
    11: "November\nAnnual peak",
}

# Style (matching Chile strip)
BG_COLOR = "#0a1128"
AIS_COLOR = "#3a6ea5"        # faded blue for legal fleet
AIS_ALPHA = 0.35
DARK_CMAP_BASE = "#ff8c00"   # bright orange for dark fleet

OUT_PATH = "intro/map_guinea_seasonal_dominant.png"

# ── Helper: grid cells ─────────────────────────────────────────────────
def cells_to_grid(df, val_col, lon_min, lon_max, lat_min, lat_max, res=0.1):
    nlat = int(round((lat_max - lat_min) / res))
    nlon = int(round((lon_max - lon_min) / res))
    grid = np.zeros((nlat, nlon))
    lat_idx = np.round((df["cell_ll_lat"].values - lat_min) / res).astype(int)
    lon_idx = np.round((df["cell_ll_lon"].values - lon_min) / res).astype(int)
    vals = df[val_col].values
    valid = (
        (lat_idx >= 0) & (lat_idx < nlat)
        & (lon_idx >= 0) & (lon_idx < nlon)
        & np.isfinite(vals) & (vals > 0)
    )
    np.add.at(grid, (lat_idx[valid], lon_idx[valid]), vals[valid])
    grid[grid == 0] = np.nan
    return grid


# ── Load and aggregate data ────────────────────────────────────────────
print("Loading cell indices for Guinea (all months)...")
all_dark = []
ci_files = sorted(glob.glob("cell_indices_month/cell_indices_*.parquet"))
for f in ci_files:
    df = pd.read_parquet(
        f,
        columns=["eez_id", "i_lat", "i_lon", "cell_ll_lat", "cell_ll_lon",
                  "year", "month", "n_detect_dark_fishing", "n_scenes"],
    )
    g = df[df["eez_id"] == EEZ_ID].copy()
    if len(g) > 0:
        all_dark.append(g)

dark_df = pd.concat(all_dark, ignore_index=True)
print(f"  Dark data: {len(dark_df)} rows, months {sorted(dark_df.month.unique())}")

print("Loading AIS data for Guinea...")
ais_df = pd.read_parquet(
    "ais_cell_month_displacement.parquet",
    filters=[("eez_id", "==", EEZ_ID)],
)
print(f"  AIS data: {len(ais_df)} rows")

# ── Aggregate by calendar month across all years ───────────────────────
# Dark fishing: sum detections per cell across all years for each month
dark_monthly = (
    dark_df.groupby(["month", "i_lat", "i_lon", "cell_ll_lat", "cell_ll_lon"])
    .agg(dark_total=("n_detect_dark_fishing", "sum"))
    .reset_index()
)

# AIS: sum fishing hours per cell across all years for each month
ais_monthly = (
    ais_df.groupby(["month", "i_lat", "i_lon", "cell_ll_lat", "cell_ll_lon"])
    .agg(ais_hours=("ais_fishing_hours", "sum"))
    .reset_index()
)

# ── Determine "meaningful AIS" threshold (10th percentile) ─────────────
ais_positive = ais_monthly.loc[ais_monthly["ais_hours"] > 0, "ais_hours"]
ais_p10 = ais_positive.quantile(0.10)
print(f"  AIS 10th percentile (positive cells, monthly agg): {ais_p10:.1f} hours")

# ── Classify cells per month ───────────────────────────────────────────
panels_data = {}
for mo in PANEL_MONTHS:
    dark_mo = dark_monthly[dark_monthly["month"] == mo].copy()
    ais_mo = ais_monthly[ais_monthly["month"] == mo].copy()

    # Cells with dark fishing detections
    dark_cells = dark_mo[dark_mo["dark_total"] > 0].copy()

    # Merge AIS onto dark cells
    merged = dark_cells.merge(
        ais_mo[["i_lat", "i_lon", "ais_hours"]],
        on=["i_lat", "i_lon"],
        how="left",
    )
    merged["ais_hours"] = merged["ais_hours"].fillna(0)

    # "Uncontested dark" = dark cells with no meaningful AIS
    uncontested = merged[merged["ais_hours"] <= ais_p10].copy()

    # AIS cells for context (all cells with any AIS fishing)
    ais_context = ais_mo[ais_mo["ais_hours"] > 0].copy()

    panels_data[mo] = {
        "uncontested": uncontested,
        "ais_context": ais_context,
        "n_uncontested": len(uncontested),
        "n_dark_total": len(dark_cells),
    }
    print(f"  Month {mo:2d}: {len(dark_cells)} dark cells, "
          f"{len(uncontested)} uncontested, {len(ais_context)} AIS cells")

# ── Build figure ───────────────────────────────────────────────────────
print("Creating figure...")

fig, axes = plt.subplots(
    2, 3,
    figsize=(25, 15),
    subplot_kw={"projection": ccrs.PlateCarree()},
    facecolor=BG_COLOR,
)
fig.subplots_adjust(wspace=0.04, hspace=0.22, left=0.03, right=0.97,
                    top=0.87, bottom=0.02)

# Suptitle
fig.suptitle(
    f"{GUINEA_NAME} Through the Seasons: Unchallenged Dark Fishing",
    fontsize=43, fontweight="bold", color="white", y=0.96,
)
fig.text(
    0.5, 0.925,
    "Orange = dark cells with no meaningful AIS presence  |  "
    "Faded blue = legal fleet (context)",
    ha="center", fontsize=35, color="#aabbcc",
)

# Orange colormap for dark intensity
orange_cmap = mcolors.LinearSegmentedColormap.from_list(
    "dark_orange", ["#994400", "#ff8c00", "#ffcc00"], N=256
)

for idx, mo in enumerate(PANEL_MONTHS):
    row, col = divmod(idx, 3)
    ax = axes[row, col]
    ax.set_facecolor(BG_COLOR)
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())

    # Coastlines and land
    ax.add_feature(cfeature.LAND, facecolor="#111a2e", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, edgecolor="#334466", linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, edgecolor="#334466", linewidth=0.3, linestyle="--")

    # Gridlines
    gl = ax.gridlines(
        draw_labels=True, linewidth=0.2, color="#223344", alpha=0.5,
        x_inline=False, y_inline=False,
    )
    gl.top_labels = False
    gl.right_labels = False
    # Only show y-labels on leftmost column, x-labels on bottom row
    if col > 0:
        gl.left_labels = False
    if row == 0:
        gl.bottom_labels = False
    gl.xlabel_style = {"size": 11, "color": "#667788"}
    gl.ylabel_style = {"size": 11, "color": "#667788"}

    pdata = panels_data[mo]

    # Plot AIS context as faded blue scatter
    ais_ctx = pdata["ais_context"]
    if len(ais_ctx) > 0:
        ax.scatter(
            ais_ctx["cell_ll_lon"] + RES / 2,
            ais_ctx["cell_ll_lat"] + RES / 2,
            s=4,
            c=AIS_COLOR,
            alpha=AIS_ALPHA,
            marker="s",
            transform=ccrs.PlateCarree(),
            zorder=2,
            rasterized=True,
        )

    # Plot uncontested dark cells as bright orange scatter
    unc = pdata["uncontested"]
    if len(unc) > 0:
        # Size/color by detection intensity (log scale)
        intensities = unc["dark_total"].values
        log_int = np.log1p(intensities)
        # Normalize to [0.3, 1.0] for color
        vmin, vmax = log_int.min(), log_int.max()
        if vmax > vmin:
            norm_int = 0.3 + 0.7 * (log_int - vmin) / (vmax - vmin)
        else:
            norm_int = np.ones_like(log_int) * 0.7

        # Scatter size proportional to detections
        sizes = 6 + 20 * norm_int

        ax.scatter(
            unc["cell_ll_lon"].values + RES / 2,
            unc["cell_ll_lat"].values + RES / 2,
            s=sizes,
            c=orange_cmap(norm_int),
            alpha=0.9,
            marker="s",
            transform=ccrs.PlateCarree(),
            zorder=3,
            rasterized=True,
        )

    # Panel title: month name + subtitle on line 1, count on line 2
    label = MONTH_NAMES[mo]  # e.g. "January\nCNY trough"
    parts = label.split("\n")
    month_name = parts[0]
    subtitle = parts[1] if len(parts) > 1 else ""
    n_unc = pdata["n_uncontested"]
    ax.set_title(
        f"{month_name} — {subtitle}\n{n_unc} unchallenged dark cells",
        fontsize=31,
        color="white",
        fontweight="bold",
        pad=6,
    )

# Save
os.makedirs("intro", exist_ok=True)
fig.savefig(OUT_PATH, dpi=300, facecolor=BG_COLOR, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {OUT_PATH}")
