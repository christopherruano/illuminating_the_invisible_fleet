#!/usr/bin/env python3
"""
Philippine spatial inversion figure: two-panel map.

Panel A (left): Where Philippine vessels fish — bubbles at EEZ centroids,
    showing 83.7% of PHL effort goes to PNG, only 2.4% in own EEZ.
Panel B (right): Who fishes Philippine waters — cell-level map showing
    PHL domestic fleet (green, tiny, coastal) vs foreign AIS fleet
    (amber, concentrated in SCS/western EEZ).

Data:
  - ais_phl_global_effort.parquet: PHL-flagged fishing by EEZ
  - ais_phl_flag_cells.parquet: Cell-level fishing in PHL EEZ by flag group
  - eezs/cell_eez_lookup.parquet: For EEZ centroids and PHL boundary

Output: intro/fig_phl_spatial_inversion.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.lines import Line2D

# ── Style ────────────────────────────────────────────────────────────────
BG_COLOR = "#0a1128"
LAND_COLOR = "#1a1a2e"
OCEAN_COLOR = "#0a1128"
BORDER_COLOR = "#333355"
COAST_COLOR = "#444466"
TEXT_COLOR = "#e0e0e0"
PHL_GREEN = "#4CAF50"       # green for Philippine fleet
FOREIGN_AMBER = "#FF8C00"   # amber for foreign fleet
PHL_EEZ_COLOR = "#66BB6A"   # dotted EEZ outline
ANNOTATION_COLOR = "#ffffff"

# Map extents
# Panel A: western Pacific — tighter to show PHL-to-PNG corridor clearly
PANEL_A_EXTENT = [108, 180, -15, 27]
# Panel B: zoomed to Philippine EEZ region
PANEL_B_EXTENT = [113, 131, 2, 23]

# ── Load data ────────────────────────────────────────────────────────────
print("Loading data...")

# Panel A: PHL global effort
effort = pd.read_parquet("ais_phl_global_effort.parquet")
# Aggregate across all years
effort_agg = (
    effort
    .groupby(["eez_id", "eez_name", "iso_sov", "source"])
    .agg({"fishing_hours": "sum", "n_vessels": "max"})
    .reset_index()
)
total_fishing = effort_agg["fishing_hours"].sum()

# Panel B: cell-level fishing in PHL EEZ
cells = pd.read_parquet("ais_phl_flag_cells.parquet")

# EEZ lookup for PHL boundary outline and centroids
eez_lookup = pd.read_parquet("eezs/cell_eez_lookup.parquet")
phl_cells = eez_lookup[eez_lookup["eez_id"] == 8322][
    ["cell_ll_lat", "cell_ll_lon"]
].copy()

# ── Compute EEZ centroids from cell_eez_lookup ──────────────────────────
eez_ids_of_interest = effort_agg[effort_agg["source"] == "eez"]["eez_id"].unique()
centroids = (
    eez_lookup[eez_lookup["eez_id"].isin(eez_ids_of_interest)]
    .groupby("eez_id")
    .agg({"cell_ll_lat": "mean", "cell_ll_lon": "mean"})
    .rename(columns={"cell_ll_lat": "centroid_lat", "cell_ll_lon": "centroid_lon"})
)

# Manual overrides for EEZs that span large areas or look odd at their geometric centroid
CENTROID_OVERRIDES = {
    8488: (1.5, 174),       # Kiribati (Gilbert Islands) — very spread out
}
for eid, (lat, lon) in CENTROID_OVERRIDES.items():
    if eid in centroids.index:
        centroids.loc[eid, "centroid_lat"] = lat
        centroids.loc[eid, "centroid_lon"] = lon

# High seas placement
HIGH_SEAS_LOC = (4, 164)

# ── Merge centroids with effort data ────────────────────────────────────
eez_effort = effort_agg[effort_agg["source"] == "eez"].copy()
eez_effort = eez_effort.merge(centroids, left_on="eez_id", right_index=True, how="left")

# Add high seas
hs = effort_agg[effort_agg["source"] == "high_seas"].copy()
if len(hs) > 0:
    hs["centroid_lat"] = HIGH_SEAS_LOC[0]
    hs["centroid_lon"] = HIGH_SEAS_LOC[1]
    eez_effort = pd.concat([eez_effort, hs], ignore_index=True)

# Filter to entries with meaningful fishing hours and within Panel A extent
eez_effort = eez_effort[eez_effort["fishing_hours"] > 5].copy()
eez_effort["pct"] = 100 * eez_effort["fishing_hours"] / total_fishing

# ── Compute PHL EEZ boundary (edge cells) ────────────────────────────────
def get_boundary_cells(phl_df):
    """Return approximate boundary by finding edge cells."""
    cell_set = set(zip(
        (phl_df["cell_ll_lat"].values * 10).round(0).astype(int),
        (phl_df["cell_ll_lon"].values * 10).round(0).astype(int),
    ))
    boundary_lats = []
    boundary_lons = []
    for ilat, ilon in cell_set:
        neighbors = [
            (ilat + 1, ilon), (ilat - 1, ilon),
            (ilat, ilon + 1), (ilat, ilon - 1),
        ]
        if any(n not in cell_set for n in neighbors):
            boundary_lats.append(ilat / 10)
            boundary_lons.append(ilon / 10)
    return np.array(boundary_lats), np.array(boundary_lons)


boundary_lats, boundary_lons = get_boundary_cells(phl_cells)

# ── Build figure ─────────────────────────────────────────────────────────
print("Building figure...")

proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(20, 9), facecolor=BG_COLOR)

# Two panels, left slightly wider to accommodate the Pacific sweep
gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.06)
ax_a = fig.add_subplot(gs[0, 0], projection=proj)
ax_b = fig.add_subplot(gs[0, 1], projection=proj)

text_outline = [
    patheffects.Stroke(linewidth=2.5, foreground=BG_COLOR),
    patheffects.Normal(),
]
text_outline_thin = [
    patheffects.Stroke(linewidth=1.8, foreground=BG_COLOR),
    patheffects.Normal(),
]

# ── Helper: set up map axes ──────────────────────────────────────────────
def setup_map_ax(ax, extent):
    ax.set_extent(extent, crs=proj)
    ax.set_facecolor(OCEAN_COLOR)
    ax.add_feature(
        cfeature.LAND.with_scale("50m"),
        facecolor=LAND_COLOR,
        edgecolor=COAST_COLOR,
        linewidth=0.4,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("50m"),
        edgecolor=BORDER_COLOR,
        linewidth=0.3,
    )
    gl = ax.gridlines(
        draw_labels=True, linewidth=0.3, color="#333355",
        alpha=0.5, linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 11, "color": TEXT_COLOR}
    gl.ylabel_style = {"size": 11, "color": TEXT_COLOR}
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
        spine.set_linewidth(0.5)


# ══════════════════════════════════════════════════════════════════════════
# PANEL A: Where Philippine vessels fish
# ══════════════════════════════════════════════════════════════════════════
setup_map_ax(ax_a, PANEL_A_EXTENT)

# PHL EEZ boundary dots (light green outline, visible at wide zoom)
ax_a.scatter(
    boundary_lons, boundary_lats,
    s=0.15, c=PHL_EEZ_COLOR, alpha=0.35,
    transform=proj, zorder=2, marker="s",
)

# Bubble plot at EEZ centroids
max_hrs = eez_effort["fishing_hours"].max()
# Bubble size: sqrt scaling, range 20 to 800
eez_effort["bubble_size"] = 20 + 780 * np.sqrt(
    eez_effort["fishing_hours"] / max_hrs
)

# Sort so largest drawn first
eez_effort_sorted = eez_effort.sort_values("fishing_hours", ascending=False)

# Draw bubbles
for _, row in eez_effort_sorted.iterrows():
    # Skip if outside Panel A extent
    lon, lat = row["centroid_lon"], row["centroid_lat"]
    if not (PANEL_A_EXTENT[0] <= lon <= PANEL_A_EXTENT[1]
            and PANEL_A_EXTENT[2] <= lat <= PANEL_A_EXTENT[3]):
        continue
    ax_a.scatter(
        lon, lat,
        s=row["bubble_size"],
        c=PHL_GREEN, alpha=0.65, edgecolors="white",
        linewidths=0.5, transform=proj, zorder=5,
    )

# ── Label key EEZs ──────────────────────────────────────────────────────
# Build a dict of iso_sov -> best row (highest fishing_hours)
iso_to_row = {}
for _, row in eez_effort_sorted.iterrows():
    iso = row["iso_sov"]
    src = row["source"]
    key = "HSE" if src == "high_seas" else iso
    if key not in iso_to_row:
        iso_to_row[key] = row

# Label config: (display_name, iso_key, dx, dy, fontsize, show_pct, show_hrs)
LABEL_CONFIG = [
    ("PNG",  "PNG", 8,   6,   9.5,  True,  True),
    ("FSM",  "FSM", -7,  4,   8,    True,  False),
    ("PHL",  "PHL", -8,  -3,  8,    True,  False),
    ("Kiribati", "KIR", 0, -4.5, 7.5, True, False),
    ("Nauru", "NRU", 6,  -3,  7,    True,  False),
    ("Solomon Is.", "SLB", -8, -2, 7, False, False),
    ("High Seas", "HSE", -6, 5, 7, True, False),
]

for display, iso_key, dx, dy, fsize, show_pct, show_hrs in LABEL_CONFIG:
    if iso_key not in iso_to_row:
        continue
    row = iso_to_row[iso_key]
    x, y = row["centroid_lon"], row["centroid_lat"]

    # Skip if outside extent
    if not (PANEL_A_EXTENT[0] <= x <= PANEL_A_EXTENT[1]
            and PANEL_A_EXTENT[2] <= y <= PANEL_A_EXTENT[3]):
        continue

    label_text = display
    if show_pct:
        label_text += f"\n{row['pct']:.1f}%"
    if show_hrs:
        label_text += f"\n({row['fishing_hours']/1e3:.0f}K hrs)"

    ax_a.annotate(
        label_text,
        xy=(x, y), xytext=(x + dx, y + dy),
        fontsize=fsize, color=ANNOTATION_COLOR,
        fontweight="bold", ha="center", va="center",
        path_effects=text_outline,
        arrowprops=dict(
            arrowstyle="-", color="#888888", lw=0.5,
            connectionstyle="arc3,rad=0.15",
        ),
        transform=proj, zorder=10,
    )

# ── Big curved arrow from PHL to PNG ────────────────────────────────────
phl_loc = centroids.loc[8322]
png_loc = centroids.loc[8324]

# Arrow from near PHL to PNG
ax_a.annotate(
    "",
    xy=(png_loc["centroid_lon"] - 2, png_loc["centroid_lat"] + 1),
    xytext=(phl_loc["centroid_lon"] + 3, phl_loc["centroid_lat"] - 3),
    arrowprops=dict(
        arrowstyle="->,head_width=0.4,head_length=0.25",
        color=PHL_GREEN, lw=2.2, alpha=0.85,
        connectionstyle="arc3,rad=-0.2",
    ),
    transform=proj, zorder=8,
)

# Label along arrow path
mid_lon = (phl_loc["centroid_lon"] + png_loc["centroid_lon"]) / 2
mid_lat = (phl_loc["centroid_lat"] + png_loc["centroid_lat"]) / 2 + 5
ax_a.text(
    mid_lon, mid_lat,
    "83.7% of PHL fishing\neffort goes to PNG",
    fontsize=25, fontweight="bold", color=PHL_GREEN,
    ha="center", va="center",
    path_effects=text_outline,
    transform=proj, zorder=10,
)

# "Only 2.4% in own EEZ" callout — annotated with connecting line to PHL bubble
ax_a.annotate(
    "Only 2.4%\nin own EEZ",
    xy=(phl_loc["centroid_lon"], phl_loc["centroid_lat"]),
    xytext=(phl_loc["centroid_lon"] - 4, phl_loc["centroid_lat"] + 10),
    fontsize=25, fontstyle="italic", color="#bbbbbb",
    ha="center", va="center",
    path_effects=text_outline,
    transform=proj, zorder=10,
    bbox=dict(
        boxstyle="round,pad=0.3",
        facecolor=BG_COLOR, edgecolor="#555577",
        alpha=0.8, linewidth=0.5,
    ),
    arrowprops=dict(
        arrowstyle="-", color="#777777", lw=0.6,
        linestyle="--",
        connectionstyle="arc3,rad=0.2",
    ),
)

# Panel A title
ax_a.set_title(
    "A   Where Philippine vessels fish",
    fontsize=31, fontweight="bold", color=TEXT_COLOR,
    loc="left", pad=10,
)
ax_a.text(
    0.02, 0.02,
    f"AIS fishing effort, 2017\u20132024  |  {total_fishing/1e3:,.0f}K total fishing hours",
    fontsize=24, color="#888888",
    transform=ax_a.transAxes, va="bottom",
    path_effects=text_outline_thin,
)


# ══════════════════════════════════════════════════════════════════════════
# PANEL B: Who fishes Philippine waters
# ══════════════════════════════════════════════════════════════════════════
setup_map_ax(ax_b, PANEL_B_EXTENT)

# PHL EEZ boundary (more visible on zoomed view)
ax_b.scatter(
    boundary_lons, boundary_lats,
    s=0.5, c=PHL_EEZ_COLOR, alpha=0.35,
    transform=proj, zorder=2, marker="s",
)

# Foreign fleet cells (amber/orange)
foreign = cells[cells["flag_group"] == "FOREIGN"].copy()
foreign_hrs_max = foreign["fishing_hours"].quantile(0.98)
foreign["size_val"] = 0.8 + 4.0 * np.clip(
    foreign["fishing_hours"] / foreign_hrs_max, 0.05, 1.0
)
foreign = foreign.sort_values("fishing_hours", ascending=True)

cmap_foreign = mcolors.LinearSegmentedColormap.from_list(
    "foreign", ["#553300", "#FF8C00", "#FFD700"], N=256
)
norm_foreign = mcolors.PowerNorm(gamma=0.4, vmin=0, vmax=foreign_hrs_max)

ax_b.scatter(
    foreign["cell_ll_lon"].values + 0.05,
    foreign["cell_ll_lat"].values + 0.05,
    s=foreign["size_val"].values,
    c=foreign["fishing_hours"].values,
    cmap=cmap_foreign, norm=norm_foreign,
    alpha=0.85, marker="s", edgecolors="none",
    transform=proj, zorder=4,
)

# PHL domestic fleet cells (green)
phl_domestic = cells[cells["flag_group"] == "PHL"].copy()
phl_hrs_max = phl_domestic["fishing_hours"].quantile(0.98)
phl_domestic["size_val"] = 1.2 + 5.0 * np.clip(
    phl_domestic["fishing_hours"] / max(phl_hrs_max, 1), 0.05, 1.0
)

cmap_phl = mcolors.LinearSegmentedColormap.from_list(
    "phl_dom", ["#1B5E20", "#4CAF50", "#A5D6A7"], N=256
)
norm_phl = mcolors.PowerNorm(gamma=0.4, vmin=0, vmax=max(phl_hrs_max, 1))

ax_b.scatter(
    phl_domestic["cell_ll_lon"].values + 0.05,
    phl_domestic["cell_ll_lat"].values + 0.05,
    s=phl_domestic["size_val"].values,
    c=phl_domestic["fishing_hours"].values,
    cmap=cmap_phl, norm=norm_phl,
    alpha=0.9, marker="s", edgecolors="none",
    transform=proj, zorder=5,
)

# ── Flag composition text box ────────────────────────────────────────────
detailed = pd.read_parquet("ais_phl_flag_detailed.parquet")
flag_agg = (
    detailed
    .groupby("flag")["fishing_hours"].sum()
    .sort_values(ascending=False)
)
total_in_phl = flag_agg.sum()

top_flags = [
    ("TWN", "Taiwan"),
    ("VNM", "Vietnam"),
    ("CHN", "China"),
    ("PHL", "Philippines"),
]
flag_lines = []
for iso, name in top_flags:
    hrs = flag_agg.get(iso, 0)
    pct = 100 * hrs / total_in_phl
    flag_lines.append(f"  {name:<12s} {pct:5.1f}%")

flag_text = "AIS fleet in PHL EEZ\n" + "\u2500" * 24 + "\n" + "\n".join(flag_lines)

ax_b.text(
    0.97, 0.97,
    flag_text,
    fontsize=24, color=TEXT_COLOR,
    fontfamily="monospace",
    transform=ax_b.transAxes,
    va="top", ha="right",
    bbox=dict(
        boxstyle="round,pad=0.5",
        facecolor=BG_COLOR, edgecolor="#555577",
        alpha=0.92, linewidth=0.6,
    ),
    path_effects=text_outline_thin,
    zorder=15,
)

# ── Geographic labels ────────────────────────────────────────────────────
geo_labels = [
    ("South\nChina\nSea", 115.5, 11, 7.5, "#8888aa"),
    ("Philippine\nSea", 128.5, 16, 7.5, "#8888aa"),
]
for text, lon, lat, fsize, color in geo_labels:
    ax_b.text(
        lon, lat, text,
        fontsize=fsize, color=color, fontstyle="italic",
        ha="center", va="center",
        path_effects=text_outline,
        transform=proj, zorder=10,
    )

# Scarborough Shoal marker
ax_b.scatter(
    117.8, 15.2, s=40, marker="^",
    c=FOREIGN_AMBER, edgecolors="white", linewidths=0.4,
    transform=proj, zorder=11,
)
ax_b.text(
    118.8, 15.8, "Scarborough\nShoal",
    fontsize=24, color=FOREIGN_AMBER, fontweight="bold",
    ha="left", va="center",
    path_effects=text_outline_thin,
    transform=proj, zorder=11,
)

# Arrow: foreign fleet enters from west
ax_b.annotate(
    "",
    xy=(116, 9.5), xytext=(113.3, 9.5),
    arrowprops=dict(
        arrowstyle="->,head_width=0.3,head_length=0.2",
        color=FOREIGN_AMBER, lw=1.8, alpha=0.75,
    ),
    transform=proj, zorder=8,
)
ax_b.text(
    113.5, 7.5,
    "Foreign fleet\nenters from\nthe west",
    fontsize=24, color=FOREIGN_AMBER, fontweight="bold",
    ha="center", va="top",
    path_effects=text_outline,
    transform=proj, zorder=10,
)

# Arrow/annotation: PHL fleet (tiny, coastal)
# Find centroid of PHL fishing
phl_dom_lat = (phl_domestic["cell_ll_lat"] * phl_domestic["fishing_hours"]).sum() / phl_domestic["fishing_hours"].sum()
phl_dom_lon = (phl_domestic["cell_ll_lon"] * phl_domestic["fishing_hours"]).sum() / phl_domestic["fishing_hours"].sum()

ax_b.annotate(
    "PHL fleet\n(1.3% of effort,\ncoastal only)",
    xy=(phl_dom_lon, phl_dom_lat),
    xytext=(127, 5),
    fontsize=24, color=PHL_GREEN, fontweight="bold",
    ha="center", va="center",
    path_effects=text_outline_thin,
    arrowprops=dict(
        arrowstyle="->,head_width=0.2,head_length=0.15",
        color=PHL_GREEN, lw=1.0, alpha=0.7,
        connectionstyle="arc3,rad=0.2",
    ),
    transform=proj, zorder=10,
)

# Panel B title
ax_b.set_title(
    "B   Who fishes Philippine waters",
    fontsize=31, fontweight="bold", color=TEXT_COLOR,
    loc="left", pad=10,
)
ax_b.text(
    0.02, 0.02,
    f"AIS fishing cells, 2017\u20132024\n"
    f"Foreign: {len(foreign):,} cells  |  PHL: {len(phl_domestic):,} cells",
    fontsize=24, color="#888888",
    transform=ax_b.transAxes, va="bottom",
    path_effects=text_outline_thin,
)


# ── Legend ────────────────────────────────────────────────────────────────
legend_elements = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=PHL_GREEN,
           markeredgecolor="white", markersize=8, label="Philippine fleet"),
    Line2D([0], [0], marker="s", color="none", markerfacecolor=FOREIGN_AMBER,
           markeredgecolor="none", markersize=8, label="Foreign fleet (AIS)"),
    Line2D([0], [0], marker="s", color="none", markerfacecolor=PHL_EEZ_COLOR,
           markeredgecolor="none", markersize=6, alpha=0.4, label="PHL EEZ boundary"),
]

fig.legend(
    handles=legend_elements,
    loc="lower center", ncol=3,
    fontsize=25, frameon=False,
    labelcolor=TEXT_COLOR,
    bbox_to_anchor=(0.5, -0.005),
)

# ── Save ─────────────────────────────────────────────────────────────────
fig.subplots_adjust(left=0.03, right=0.98, bottom=0.06, top=0.94, wspace=0.06)

out_path = "intro/fig_phl_spatial_inversion.png"
fig.savefig(
    out_path, dpi=300, bbox_inches="tight",
    facecolor=BG_COLOR, edgecolor="none",
)
plt.close()
print(f"Saved: {out_path}")
