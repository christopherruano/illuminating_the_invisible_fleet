"""
Philippines identification problem figure — main text.

Two panels showing the gap between what satellites see and what we can identify:
  (a) Dark fishing: everything satellites detect but cannot identify (pervasive)
  (b) AIS fishing: what cooperative tracking reveals (sparse, mostly foreign)

The gap between the two panels IS the identification problem.
100km buffer drawn for context (holiday test, next figure, uses this threshold).

Matches Argentina vessel-tracking figure styling (light academic, white BG).

Output: intro/fig_phl_identification_problem.png
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from pathlib import Path

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT = ROOT / "intro" / "fig_phl_identification_problem.png"

# ── Colors (light academic, matching Argentina figure) ───────────────
OCEAN = "#dce9f5"
LAND = "#f0ece3"
LAND_EDGE = "#b0a898"
EEZ_LINE = "#1a5276"
DARK_CORE = "#c0392b"
PHL_GREEN = "#1e8449"
FOREIGN_BLUE = "#2471a3"
TEXT_DARK = "#1a1a1a"
TEXT_MID = "#555555"
BG = "#ffffff"
BUFFER_100KM = "#E91E63"     # vivid magenta — visible on both red and blue backgrounds

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "figure.facecolor": BG,
    "text.color": TEXT_DARK,
    "axes.labelcolor": TEXT_DARK,
    "axes.edgecolor": "#999999",
    "xtick.color": TEXT_MID,
    "ytick.color": TEXT_MID,
})

MAP_EXTENT = (114, 130, 4, 22)

# Dark fishing heatmap colormap
dark_cmap = LinearSegmentedColormap.from_list("dark_fishing", [
    (0.0,  (1.0, 0.95, 0.80, 0.0)),
    (0.08, (1.0, 0.90, 0.55, 0.30)),
    (0.20, (1.0, 0.75, 0.30, 0.55)),
    (0.40, (0.95, 0.55, 0.15, 0.70)),
    (0.65, (0.85, 0.25, 0.10, 0.80)),
    (1.0,  (0.55, 0.08, 0.08, 0.90)),
])

# AIS heatmap colormap (blue channel)
ais_cmap = LinearSegmentedColormap.from_list("ais_effort", [
    (0.0,  (0.70, 0.85, 0.95, 0.0)),
    (0.10, (0.40, 0.65, 0.85, 0.35)),
    (0.30, (0.20, 0.50, 0.80, 0.55)),
    (0.55, (0.10, 0.35, 0.70, 0.70)),
    (0.80, (0.05, 0.25, 0.55, 0.80)),
    (1.0,  (0.04, 0.15, 0.40, 0.90)),
])

# ── Load data ────────────────────────────────────────────────────────
print("Loading data...")

countries = gpd.read_file(ROOT / "eezs" / "ne_50m_countries.gpkg")
sea_names = [
    "Philippines", "Vietnam", "Malaysia", "Indonesia", "Brunei",
    "Taiwan", "China", "Japan", "Palau",
]
land = countries[countries["NAME"].isin(sea_names)]

# EEZ cells
eez = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet")
phl_eez = eez[eez["eez_id"] == 8322][["cell_ll_lat", "cell_ll_lon"]].copy()
print(f"  PHL EEZ: {len(phl_eez):,} cells")

# Shore distance (for 100km buffer line)
shore = pd.read_parquet(ROOT / "eezs" / "cell_distance_to_shore.parquet")
phl = phl_eez.merge(shore, on=["cell_ll_lat", "cell_ll_lon"], how="left")
phl["distance_to_shore_km"] = phl["distance_to_shore_km"].fillna(999)
phl["is_offshore"] = phl["distance_to_shore_km"] > 100

# Integer keys
phl["i_lat"] = (phl["cell_ll_lat"] * 10).round(0).astype(int)
phl["i_lon"] = (phl["cell_ll_lon"] * 10).round(0).astype(int)

# Dark fishing (cumulative summary)
dark_summary = pd.read_parquet(ROOT / "cell_dark_summary.parquet")
dark_summary["i_lat"] = (dark_summary["cell_ll_lat"] * 10).round(0).astype(int)
dark_summary["i_lon"] = (dark_summary["cell_ll_lon"] * 10).round(0).astype(int)

phl = phl.merge(
    dark_summary[["i_lat", "i_lon", "sar_dark_fishing", "sar_scenes",
                   "total_dark_detections"]],
    on=["i_lat", "i_lon"], how="left",
)
phl["sar_dark_fishing"] = phl["sar_dark_fishing"].fillna(0)
phl["sar_scenes"] = phl["sar_scenes"].fillna(0)
phl["total_dark_detections"] = phl["total_dark_detections"].fillna(0)

# For the heatmap: use total dark detections (all sensors) / 108 months
phl["dark_intensity"] = phl["total_dark_detections"] / 108.0

# AIS fishing (cell-level, by flag group)
ais_cells = pd.read_parquet(ROOT / "ais_phl_flag_cells.parquet")
ais_cells["i_lat"] = (ais_cells["cell_ll_lat"] * 10).round(0).astype(int)
ais_cells["i_lon"] = (ais_cells["cell_ll_lon"] * 10).round(0).astype(int)

# Filter AIS to cells inside PHL EEZ only
phl_cell_set = set(zip(phl["i_lat"].values, phl["i_lon"].values))
ais_cells = ais_cells[
    ais_cells.apply(lambda r: (r["i_lat"], r["i_lon"]) in phl_cell_set, axis=1)
].copy()

ais_phl = ais_cells[ais_cells["flag_group"] == "PHL"].copy()
ais_foreign = ais_cells[ais_cells["flag_group"] == "FOREIGN"].copy()

# Aggregate AIS per cell (unique cells only, within EEZ)
ais_agg = (
    ais_cells.groupby(["i_lat", "i_lon"])
    .agg({"fishing_hours": "sum", "cell_ll_lat": "first", "cell_ll_lon": "first"})
    .reset_index()
)

n_dark_cells = (phl["total_dark_detections"] > 0).sum()
n_ais_cells = len(ais_agg)
n_ais_phl_unique = len(ais_phl.groupby(["i_lat", "i_lon"]))
n_ais_foreign_unique = len(ais_foreign.groupby(["i_lat", "i_lon"]))
print(f"  Dark cells (any sensor): {n_dark_cells:,}")
print(f"  AIS cells: {n_ais_cells:,} ({n_ais_phl_unique} PHL, {n_ais_foreign_unique} foreign)")

# ── EEZ boundary cells ──────────────────────────────────────────────
cell_set = set(zip(phl["i_lat"].values, phl["i_lon"].values))
boundary_mask = []
for ilat, ilon in zip(phl["i_lat"].values, phl["i_lon"].values):
    neighbors = [(ilat+1, ilon), (ilat-1, ilon), (ilat, ilon+1), (ilat, ilon-1)]
    boundary_mask.append(any(n not in cell_set for n in neighbors))
phl["is_boundary"] = boundary_mask
boundary = phl[phl["is_boundary"]]

# ── 100km buffer boundary cells ──────────────────────────────────────
offshore_set = set(zip(
    phl.loc[phl["is_offshore"], "i_lat"].values,
    phl.loc[phl["is_offshore"], "i_lon"].values,
))
nearshore_df = phl[~phl["is_offshore"]].copy()
buffer_mask = []
for ilat, ilon in zip(nearshore_df["i_lat"].values, nearshore_df["i_lon"].values):
    neighbors = [(ilat+1, ilon), (ilat-1, ilon), (ilat, ilon+1), (ilat, ilon-1)]
    buffer_mask.append(any(n in offshore_set for n in neighbors))
nearshore_df["is_buffer_edge"] = buffer_mask
buffer_line = nearshore_df[nearshore_df["is_buffer_edge"]]

# ── Rasterization helpers ────────────────────────────────────────────
lon_min, lon_max, lat_min, lat_max = MAP_EXTENT
n_lon = int((lon_max - lon_min) / 0.1)
n_lat = int((lat_max - lat_min) / 0.1)
lon_edges = np.linspace(lon_min, lon_max, n_lon + 1)
lat_edges = np.linspace(lat_min, lat_max, n_lat + 1)


def rasterize(df, value_col):
    """Create 2D grid from cell data."""
    grid = np.full((n_lat, n_lon), np.nan)
    for _, row in df.iterrows():
        j = int(round((row["cell_ll_lon"] - lon_min) / 0.1))
        i = int(round((row["cell_ll_lat"] - lat_min) / 0.1))
        if 0 <= i < n_lat and 0 <= j < n_lon:
            grid[i, j] = row[value_col]
    return grid


print("Rasterizing...")
grid_dark = rasterize(phl, "dark_intensity")

# AIS: merge total hours onto PHL cells for rasterization
phl_ais = phl.merge(
    ais_agg[["i_lat", "i_lon", "fishing_hours"]],
    on=["i_lat", "i_lon"], how="left",
)
phl_ais["fishing_hours"] = phl_ais["fishing_hours"].fillna(0)
grid_ais = rasterize(phl_ais, "fishing_hours")

# Normalizations
dark_p95 = phl.loc[phl["dark_intensity"] > 0, "dark_intensity"].quantile(0.95)
dark_norm = PowerNorm(gamma=0.5, vmin=0, vmax=dark_p95, clip=True)

ais_p95 = ais_agg["fishing_hours"].quantile(0.95)
ais_norm = PowerNorm(gamma=0.4, vmin=0, vmax=ais_p95, clip=True)


# ── Helper: base map ────────────────────────────────────────────────
def setup_panel(ax):
    ax.set_facecolor(OCEAN)
    land.plot(ax=ax, color=LAND, edgecolor=LAND_EDGE, linewidth=0.5, zorder=8)
    ax.set_xlim(MAP_EXTENT[0], MAP_EXTENT[1])
    ax.set_ylim(MAP_EXTENT[2], MAP_EXTENT[3])
    # EEZ boundary
    ax.scatter(
        boundary["cell_ll_lon"].values + 0.05,
        boundary["cell_ll_lat"].values + 0.05,
        s=0.5, c=EEZ_LINE, alpha=0.5, marker="s", zorder=9,
    )
    # 100km buffer line
    ax.scatter(
        buffer_line["cell_ll_lon"].values + 0.05,
        buffer_line["cell_ll_lat"].values + 0.05,
        s=0.8, c=BUFFER_100KM, alpha=0.65, marker="s", zorder=9,
    )
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.10, linewidth=0.3, color="#888888")
    ax.tick_params(labelsize=9.5)


# ══════════════════════════════════════════════════════════════════════
# Build figure
# ══════════════════════════════════════════════════════════════════════
print("Building figure...")
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16, 10))
fig.subplots_adjust(wspace=0.06)

# ══════════════════════════════════════════════════════════════════════
# Panel (a): What satellites see
# ══════════════════════════════════════════════════════════════════════
ax = ax_a
setup_panel(ax)

grid_dark_masked = np.ma.masked_where(
    np.isnan(grid_dark) | (grid_dark <= 0), grid_dark)
ax.pcolormesh(
    lon_edges, lat_edges, grid_dark_masked,
    cmap=dark_cmap, norm=dark_norm, zorder=5, rasterized=True,
)

ax.set_title(
    "(a)  What satellites detect  \u2014  dark fishing",
    fontsize=14, fontweight="bold", color=TEXT_DARK, loc="left", pad=10,
)
ax.set_xlabel("Longitude", fontsize=11)
ax.set_ylabel("Latitude", fontsize=11)

# ── Geographic labels (panel a) ──────────────────────────────────────
ax.text(114.8, 14.5, "South\nChina\nSea", fontsize=10, color="#7f8c8d",
        ha="center", va="center", style="italic", alpha=0.7)

ax.text(120.0, 7.5, "Sulu Sea", fontsize=9.5, color="#7f8c8d",
        ha="center", va="center", style="italic", alpha=0.7)

# Scarborough Shoal — triangle marker + label (no overlap with heatmap)
ax.scatter(117.76, 15.22, s=40, marker="^", c=DARK_CORE,
           edgecolors="white", linewidths=0.6, zorder=11)
ax.text(117.6, 16.2, "Scarborough\nShoal",
        fontsize=11, color=DARK_CORE, fontweight="bold",
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=DARK_CORE, alpha=0.88, linewidth=0.6),
        zorder=11)

# 100km buffer label — positioned in open ocean, lower-left
ax.annotate(
    "100 km\nfrom shore",
    xy=(117.5, 7.2), fontsize=11.5, color=BUFFER_100KM,
    ha="center", va="center", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
              edgecolor=BUFFER_100KM, alpha=0.88, linewidth=0.8),
    zorder=12,
)



# ══════════════════════════════════════════════════════════════════════
# Panel (b): What tracking systems know
# ══════════════════════════════════════════════════════════════════════
ax = ax_b
setup_panel(ax)

grid_ais_masked = np.ma.masked_where(
    np.isnan(grid_ais) | (grid_ais == 0), grid_ais)
ax.pcolormesh(
    lon_edges, lat_edges, grid_ais_masked,
    cmap=ais_cmap, norm=ais_norm, zorder=5, rasterized=True,
)

# Overlay PHL domestic fishing as distinct green markers
if len(ais_phl) > 0:
    hrs = np.clip(ais_phl["fishing_hours"].values, 1, 5000)
    sizes = 8 + 35 * np.sqrt(hrs / hrs.max())
    ax.scatter(
        ais_phl["cell_ll_lon"].values + 0.05,
        ais_phl["cell_ll_lat"].values + 0.05,
        s=sizes, c=PHL_GREEN, alpha=0.7, edgecolors="white",
        linewidths=0.3, marker="o", zorder=7,
    )

ax.set_title(
    "(b)  What tracking systems identify  \u2014  AIS fishing",
    fontsize=14, fontweight="bold", color=TEXT_DARK, loc="left", pad=10,
)
ax.set_xlabel("Longitude", fontsize=11)
ax.set_yticklabels([])

# ── Geographic labels (panel b) ──────────────────────────────────────
ax.text(114.8, 14.5, "South\nChina\nSea", fontsize=10, color="#7f8c8d",
        ha="center", va="center", style="italic", alpha=0.7)
ax.text(128.5, 17, "Philippine\nSea", fontsize=10, color="#7f8c8d",
        ha="center", va="center", style="italic", alpha=0.7)
ax.text(120.0, 7.5, "Sulu Sea", fontsize=9.5, color="#7f8c8d",
        ha="center", va="center", style="italic", alpha=0.7)

# Scarborough Shoal
ax.scatter(117.76, 15.22, s=40, marker="^", c=FOREIGN_BLUE,
           edgecolors="white", linewidths=0.6, zorder=11)
ax.text(117.6, 16.2, "Scarborough\nShoal",
        fontsize=9, color=FOREIGN_BLUE, fontweight="bold",
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=FOREIGN_BLUE, alpha=0.88, linewidth=0.6),
        zorder=11)

# 100km buffer label
ax.annotate(
    "100 km\nfrom shore",
    xy=(117.5, 7.2), fontsize=11.5, color=BUFFER_100KM,
    ha="center", va="center", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
              edgecolor=BUFFER_100KM, alpha=0.88, linewidth=0.8),
    zorder=12,
)



# PHL domestic callout — upper-left area, clear of flag composition box
if len(ais_phl) > 0:
    phl_lat = ais_phl["cell_ll_lat"].mean()
    phl_lon = ais_phl["cell_ll_lon"].mean()
    ax.annotate(
        "PHL domestic fleet\n(1.3% of AIS effort)",
        xy=(phl_lon, phl_lat),
        xytext=(126.5, 7.5),
        fontsize=11.5, fontweight="bold", color=PHL_GREEN,
        ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=PHL_GREEN,
                        lw=1.0, alpha=0.7,
                        connectionstyle="arc3,rad=0.2"),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=PHL_GREEN, alpha=0.92, linewidth=0.8),
        zorder=12,
    )


# ── Shared legend — big text, below figure ───────────────────────────
legend_elements = [
    Patch(facecolor=DARK_CORE, alpha=0.7, edgecolor="#4a1010",
          label="Dark fishing intensity"),
    Patch(facecolor=FOREIGN_BLUE, alpha=0.6, edgecolor="#0a2a4a",
          label="AIS fishing effort (foreign)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=PHL_GREEN,
           markeredgecolor="white", markersize=9,
           label="PHL domestic AIS", linestyle="None"),
    Line2D([0], [0], marker="s", color="none", markerfacecolor=BUFFER_100KM,
           markersize=7, alpha=0.6, label="100 km buffer", linestyle="None"),
    Line2D([0], [0], marker="s", color="none", markerfacecolor=EEZ_LINE,
           markersize=7, alpha=0.5, label="EEZ boundary", linestyle="None"),
]
fig.legend(
    handles=legend_elements,
    loc="lower center", ncol=5,
    fontsize=11, frameon=True,
    framealpha=0.9, facecolor="white", edgecolor="#cccccc",
    labelcolor=TEXT_DARK,
    bbox_to_anchor=(0.5, -0.015),
)

# ── Save ─────────────────────────────────────────────────────────────
fig.savefig(OUT, dpi=250, bbox_inches="tight", facecolor=BG)
print(f"\nSaved: {OUT}")
print(f"Size: {OUT.stat().st_size / 1024:.0f} KB")

print(f"\n── Summary ──")
print(f"Panel (a): {n_dark_cells:,} dark cells across PHL EEZ")
print(f"Panel (b): {n_ais_cells:,} AIS cells ({n_ais_phl_unique} PHL, {n_ais_foreign_unique} foreign)")
print(f"Gap: satellite sees ~{n_dark_cells - n_ais_cells:,} more cells than AIS explains")
