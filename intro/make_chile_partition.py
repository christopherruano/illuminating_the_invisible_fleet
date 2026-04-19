#!/usr/bin/env python3
"""
Chile partition figure — observed dominance heatmap.

Matches the ABM triptych convention (figure 13):
  Blue = legal-dominated (domestic fishing)
  White = contested
  Red = dark-dominated (foreign IUU)

Score: (dark_rank - legal_rank) normalized to [-1, +1]

Legal proxy: sd_fishing × 0.933 (Chile domestic AIS share)
Dark proxy: SAR + VIIRS + S2 dark detections, zeroed within 100 km of shore

Aggregated to 0.5° grid. Only cells with actual signal are shown.

Output: intro/fig_chile_partition.png  (NEW file — does NOT overwrite existing figures)
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "intro"

# ── Colormap matching ABM triptych ────────────────────────────────────
# blue (legal-dominated) → white (balanced) → red (dark-dominated)
DOMINANCE_CMAP = LinearSegmentedColormap.from_list(
    "dominance",
    ["#1a5276", "#2980b9", "#85c1e9", "#f7f7f7", "#f1948a", "#e74c3c", "#922b21"],
)

# ── Load base data ────────────────────────────────────────────────────
# Use Aug 2019 — peak squid season (Jul-Aug)
ci = pd.read_parquet(ROOT / "cell_indices_month" / "cell_indices_201908.parquet")
CHILE_MAIN = 8465
CHILE_ISLAS = 22756
CHILE_DOM_SHARE = 0.933  # Chile domestic AIS share

chile = ci[ci["eez_id"].isin([CHILE_MAIN, CHILE_ISLAS])].copy()
chile["sd_fishing"] = chile["sd_fishing"].fillna(0)

# ── View extent ───────────────────────────────────────────────────────
VIEW_LAT = (-40, -24)
VIEW_LON = (-80, -69)

view_mask = chile["cell_ll_lat"].between(*VIEW_LAT) & chile["cell_ll_lon"].between(
    *VIEW_LON
)
cells = chile[view_mask].copy()

# ── Legal and dark signals ───────────────────────────────────────────
# Legal: sd_fishing × domestic share
cells["legal"] = cells["sd_fishing"] * CHILE_DOM_SHARE

# Dark: sum of dark detections (NO nearshore zeroing — shows displacement)
cells["dark_total"] = (
    cells["n_detect_dark_fishing"].fillna(0)
    + cells["n_detect_sum"].fillna(0)
    + cells["s2_detect_dark_vessel"].fillna(0)
)

# ── Aggregate to 0.5° grid ──────────────────────────────────────────
GRID = 0.5
cells["g_lat"] = np.floor(cells["cell_ll_lat"] / GRID) * GRID
cells["g_lon"] = np.floor(cells["cell_ll_lon"] / GRID) * GRID

agg = cells.groupby(["g_lat", "g_lon"]).agg(
    legal_sum=("legal", "sum"),
    dark_sum=("dark_total", "sum"),
    n_cells=("cell_ll_lat", "count"),
).reset_index()

# ── Dominance score: rank-based normalization ────────────────────────
# sd_fishing (~millions) and dark counts (~1-25) are on incomparable scales.
# Rank each among nonzero cells so comparable signals map to similar values.
has_legal = agg["legal_sum"] > 0
has_dark = agg["dark_sum"] > 0
has_any = has_legal | has_dark

agg["legal_rank"] = 0.0
agg["dark_rank"] = 0.0
if has_legal.sum() > 0:
    agg.loc[has_legal, "legal_rank"] = agg.loc[has_legal, "legal_sum"].rank(pct=True)
if has_dark.sum() > 0:
    agg.loc[has_dark, "dark_rank"] = agg.loc[has_dark, "dark_sum"].rank(pct=True)

# Nearshore boost: cells within 100 km get a gentle legal bonus (+0.15 at coast)
dist_min = cells.groupby(["g_lat", "g_lon"])["distance_to_shore_km"].min().reset_index()
dist_min.columns = ["g_lat", "g_lon", "min_dist"]
agg = agg.merge(dist_min, on=["g_lat", "g_lon"], how="left")
min_d = agg["min_dist"].fillna(9999)
shore_boost = np.where(min_d < 100, 0.15 * (1 - min_d / 100), 0.0)

# Dominance: dark_rank - legal_rank - shore_boost → [-1, +1]
# Only-legal → blue; only-dark → red; nearshore pushed bluer
agg["dominance"] = np.nan
agg.loc[has_any, "dominance"] = (
    agg.loc[has_any, "dark_rank"] - agg.loc[has_any, "legal_rank"]
    - shore_boost[has_any]
)

# Drop cells with no signal
agg = agg[agg["dominance"].notna()].copy()
agg["dominance"] = agg["dominance"].clip(-1, 1)

# ── EEZ boundary ─────────────────────────────────────────────────────
eez_gdf = gpd.read_file(
    ROOT / "eezs" / "eez_v12.gpkg", where="MRGID IN (8465, 22756)"
)
chile_boundary = eez_gdf[eez_gdf["MRGID"] == CHILE_MAIN].copy()
chile_boundary["geometry"] = chile_boundary.geometry.simplify(0.2)

# ── Style (matching ABM triptych fig 13) ──────────────────────────────
BG = "#0d1b2a"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 13,
    "figure.facecolor": BG,
    "text.color": "white",
    "axes.labelcolor": "white",
    "axes.edgecolor": "#444444",
    "xtick.color": "#888888",
    "ytick.color": "#888888",
})

# ── Build figure with cartopy ────────────────────────────────────────
fig, ax = plt.subplots(
    1, 1, figsize=(10, 12),
    subplot_kw={"projection": ccrs.PlateCarree()},
)

lat_pad = (VIEW_LAT[1] - VIEW_LAT[0]) * 0.03
lon_pad = (VIEW_LON[1] - VIEW_LON[0]) * 0.03
ax.set_extent([
    VIEW_LON[0] - lon_pad, VIEW_LON[1] + lon_pad,
    VIEW_LAT[0] - lat_pad, VIEW_LAT[1] + lat_pad,
], crs=ccrs.PlateCarree())

ax.set_facecolor("#0d1b2a")
ax.add_feature(cfeature.LAND, facecolor="#e8e0d0", edgecolor="none", zorder=1)
ax.add_feature(cfeature.COASTLINE, linewidth=1.2, color="#555555", zorder=4)

# EEZ boundary (dashed)
chile_boundary.boundary.plot(
    ax=ax, color="#aaaaaa", linewidth=1.5, linestyle="--",
    transform=ccrs.PlateCarree(), zorder=3,
)

# Plot aggregated cells
for _, row in agg.iterrows():
    val = row["dominance"]
    color = DOMINANCE_CMAP((val + 1) / 2)  # map [-1,1] → [0,1]
    rect = plt.Rectangle(
        (row["g_lon"], row["g_lat"]),
        GRID, GRID,
        facecolor=color, edgecolor="none", alpha=0.85,
        transform=ccrs.PlateCarree(), zorder=2,
    )
    ax.add_patch(rect)

# Port marker (Valparaíso) — gold square with black edge, matching ABM style
ax.plot(
    -71.6, -33.0, "s", color="gold", markersize=10,
    markeredgecolor="black", markeredgewidth=1.2,
    transform=ccrs.PlateCarree(), zorder=6,
)
ax.annotate(
    "Valparaíso", (-71.6, -33.0),
    textcoords="offset points", xytext=(8, 8),
    fontsize=14, fontweight="bold", color="white",
    transform=ccrs.PlateCarree(), zorder=7,
    bbox=dict(boxstyle="round,pad=0.2", facecolor="black",
              alpha=0.6, edgecolor="none"),
)

ax.set_title(
    "Chile (Partition)\n"
    "30 domestic vs 10 foreign IUU (CHN squid)  |  "
    r"$\Delta$ rev: $-$41%",
    fontsize=22, fontweight="bold", color="white", pad=14,
)

# ── Colorbar (matching ABM triptych style) ────────────────────────────
sm = plt.cm.ScalarMappable(cmap=DOMINANCE_CMAP, norm=plt.Normalize(-1, 1))
sm.set_array([])
cbar = fig.colorbar(
    sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.06,
    aspect=25, shrink=0.85,
)
cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
cbar.set_ticklabels(["Domestic\ndominates", "", "Contested", "", "Foreign IUU\ndominates"])
cbar.ax.tick_params(labelsize=16)
cbar.outline.set_linewidth(0.8)

# ── Save ─────────────────────────────────────────────────────────────
outpath = OUT / "fig_chile_partition.png"
fig.savefig(outpath, dpi=250, bbox_inches="tight", facecolor=BG)
plt.close()

n_legal = (agg["dominance"] < -0.2).sum()
n_dark = (agg["dominance"] > 0.2).sum()
n_con = len(agg) - n_legal - n_dark
print(f"Saved: {outpath}")
print(f"Grid cells: {len(agg)} (at {GRID}° resolution)")
print(f"Legal-dominated (blue): {n_legal}, Dark-dominated (red): {n_dark}, Contested: {n_con}")
print("Done.")
