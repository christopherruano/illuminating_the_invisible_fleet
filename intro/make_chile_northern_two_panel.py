#!/usr/bin/env python3
"""
Chile northern two-panel figure for Section 3 case study.

Panel A: Cooperative monitoring only (AIS/VMS ship density + disabling events)
Panel B: Dark fishing fills the void (SAR dark detections overlaid)

Data inputs:
  - cell_indices_month/cell_indices_201911.parquet  (Nov 2019 cell-level data)
  - ais_disabling_events.csv                         (Welch et al. 2022 AIS gaps)
  - eezs/eez_v12.gpkg                               (EEZ boundaries)
  - Ship density via sd_fishing column               (proxy for cooperative presence)

Key manipulations:
  - Geographic zoom: Northern Chile, lat -30 to -18, lon -86 to -67
  - EEZs: Chile main (8465) + Islas San Félix y San Ambrosio (22756)
  - Cooperative monitoring: proxied by sd_fishing > 0 (ship density, not AIS hours)
  - Dark fishing: cells with distance_to_shore >= 100 km AND
    (n_detect_dark_fishing > 0 OR n_detect_sum > 0 OR s2_detect_dark_vessel > 0)
  - Clustering filter: dark cells must have >= 1 dark neighbor (4-connected)
    to exclude isolated single-cell detections (likely noise)
  - High-seas dark: cells outside any EEZ with dark detections (shown as legal)
  - Disabling events: filtered to within 100 km of EEZ boundary or start/end inside EEZ

Output: intro/fig_chile_northern_two_panel.png
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from shapely.geometry import Point
from pathlib import Path
import cartopy.io.shapereader as shpreader

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "intro"

# ── Load base data ────────────────────────────────────────────────────
land = gpd.read_file(
    shpreader.natural_earth(resolution="110m", category="physical", name="land")
)

ci = pd.read_parquet(ROOT / "cell_indices_month" / "cell_indices_201911.parquet")
CHILE_MAIN = 8465
CHILE_ISLAS = 22756

chile_cells = ci[ci["eez_id"].isin([CHILE_MAIN, CHILE_ISLAS])].copy()
chile_cells["sd_fishing"] = chile_cells["sd_fishing"].fillna(0)

# ── Classify cells ────────────────────────────────────────────────────
# Offshore = >= 100 km from shore
offshore = chile_cells["distance_to_shore_km"] >= 100

# Dark fishing: any sensor detected dark/unmatched vessels offshore
has_dark = offshore & (
    (chile_cells["n_detect_dark_fishing"].fillna(0) > 0)
    | (chile_cells["n_detect_sum"].fillna(0) > 0)
    | (chile_cells.get("s2_detect_dark_vessel",
                       pd.Series(0, index=chile_cells.index)).fillna(0) > 0)
)

# Cooperative monitoring proxy: ship density from AIS-derived rasters
has_coop = chile_cells["sd_fishing"] > 0

chile_cells["category"] = "Neither"
chile_cells.loc[has_dark & ~has_coop, "category"] = "Dark only"
chile_cells.loc[~has_dark & has_coop, "category"] = "Cooperative only"
chile_cells.loc[has_dark & has_coop, "category"] = "Both"

# ── Clustering filter: remove isolated dark cells (4-connected) ──────
dark_only_df = chile_cells[chile_cells["category"] == "Dark only"]
dark_coord_set = set(
    zip(dark_only_df["cell_ll_lat"], dark_only_df["cell_ll_lon"])
)
offsets_nb = [(-0.1, 0), (0.1, 0), (0, -0.1), (0, 0.1)]


def has_dark_neighbor(row):
    lat, lon = row["cell_ll_lat"], row["cell_ll_lon"]
    for dlat, dlon in offsets_nb:
        if (round(lat + dlat, 1), round(lon + dlon, 1)) in dark_coord_set:
            return True
    return False


clustered_mask = dark_only_df.apply(has_dark_neighbor, axis=1)
chile_cells.loc[dark_only_df[~clustered_mask].index, "category"] = "Neither"

coop_all = chile_cells[chile_cells["category"].isin(["Cooperative only", "Both"])]
dark_cells = chile_cells[chile_cells["category"] == "Dark only"]
coop_main = coop_all[coop_all["eez_id"] == CHILE_MAIN]

# ── AIS disabling events (Welch et al. 2022) ─────────────────────────
dis = pd.read_csv(ROOT / "ais_disabling_events.csv")
dis["gap_start_timestamp"] = pd.to_datetime(dis["gap_start_timestamp"])

eez_gdf = gpd.read_file(
    ROOT / "eezs" / "eez_v12.gpkg", where="MRGID IN (8465, 22756, 8432)"
)
PERU = 8432
chile_all_geom = eez_gdf[eez_gdf["MRGID"] == CHILE_MAIN].geometry.iloc[0].union(
    eez_gdf[eez_gdf["MRGID"] == CHILE_ISLAS].geometry.iloc[0]
)
chile_line = chile_all_geom.boundary

# Filter disabling events to Chile vicinity
mask = dis["gap_start_lat"].between(-55, -10) & dis["gap_start_lon"].between(
    -110, -65
)
cw = dis[mask].copy()
start_dists, start_inside, end_inside = [], [], []
for _, row in cw.iterrows():
    pt_s = Point(row["gap_start_lon"], row["gap_start_lat"])
    pt_e = Point(row["gap_end_lon"], row["gap_end_lat"])
    cos_lat = np.cos(np.radians(abs(row["gap_start_lat"])))
    start_dists.append(pt_s.distance(chile_line) * 111 * cos_lat)
    start_inside.append(chile_all_geom.contains(pt_s))
    end_inside.append(chile_all_geom.contains(pt_e))
cw["start_dist_km"] = start_dists
cw["start_inside"] = start_inside
cw["end_inside"] = end_inside
close = cw[
    (cw["start_dist_km"] < 100) | cw["start_inside"] | cw["end_inside"]
].copy()

# EEZ boundaries for plotting
chile_boundary = eez_gdf[eez_gdf["MRGID"] == CHILE_MAIN]
islas_boundary = eez_gdf[eez_gdf["MRGID"] == CHILE_ISLAS]
peru_boundary = eez_gdf[eez_gdf["MRGID"] == PERU]

# ── High-seas dark fishing (outside any EEZ) ─────────────────────────
VIEW_LAT = (-30, -18)
VIEW_LON = (-86, -67)
view_mask = (
    ci["cell_ll_lat"].between(VIEW_LAT[0], VIEW_LAT[1])
    & ci["cell_ll_lon"].between(VIEW_LON[0], VIEW_LON[1])
    & (~ci["eez_id"].isin([CHILE_MAIN, CHILE_ISLAS]))
)
hs_dark = ci[
    view_mask
    & (
        (ci["n_detect_dark_fishing"].fillna(0) > 0)
        | (ci["n_detect_sum"].fillna(0) > 0)
    )
]

# ── Colors (light academic scheme — matches Argentina figure) ─────────
CELL_SIZE = 0.16
OCEAN = "#dce9f5"           # pale blue ocean
LAND_COLOR = "#f0ece3"      # warm off-white land
LAND_EDGE = "#b0a898"       # subtle land border
EEZ_LINE = "#1a5276"        # dark teal boundary
DARK_COLOR = "#c0392b"      # strong red for dark fishing
COOP_COLOR = "#5b9bd5"      # blue for cooperative (AIS/VMS)
HS_DARK_COLOR = "#d4ac0d"   # gold for high-seas dark
DISABLING_COLOR = "#1e8449"  # deep green for disabling events
TEXT_DARK = "#1a1a1a"
TEXT_MID = "#555555"
BG = "#ffffff"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 13,
    "figure.facecolor": BG,
    "text.color": TEXT_DARK,
    "axes.labelcolor": TEXT_DARK,
    "axes.edgecolor": "#999999",
    "xtick.color": TEXT_MID,
    "ytick.color": TEXT_MID,
})

close_view = close[close["gap_start_lat"].between(VIEW_LAT[0], VIEW_LAT[1])]

# ── Build figure — stacked: top=cooperative, bottom=dark fills void ──
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(14, 14), gridspec_kw={"hspace": 0.15}
)

for panel_idx, ax in enumerate([ax1, ax2]):
    ax.set_facecolor(OCEAN)
    land.plot(ax=ax, color=LAND_COLOR, edgecolor=LAND_EDGE, linewidth=0.5, zorder=6)
    chile_boundary.boundary.plot(ax=ax, color=EEZ_LINE, linewidth=1.8,
                                    linestyle="--", alpha=0.85, zorder=5)
    islas_boundary.boundary.plot(
        ax=ax, color=EEZ_LINE, linewidth=1.2, linestyle="--", zorder=5
    )
    peru_boundary.boundary.plot(
        ax=ax, color=EEZ_LINE, linewidth=1.2, linestyle="--", alpha=0.5, zorder=5
    )

    # Cooperative monitoring cells (light blue rectangles)
    coop_alpha = 0.4 if panel_idx == 0 else 0.25
    for _, row in coop_main.iterrows():
        if not (VIEW_LAT[0] <= row["cell_ll_lat"] <= VIEW_LAT[1]):
            continue
        rect = plt.Rectangle(
            (row["cell_ll_lon"], row["cell_ll_lat"]),
            CELL_SIZE, CELL_SIZE,
            facecolor=COOP_COLOR, edgecolor="none", alpha=coop_alpha, zorder=2,
        )
        ax.add_patch(rect)

    # High-seas dark fishing (amber rectangles)
    hs_alpha = 0.45 if panel_idx == 0 else 0.35
    for _, row in hs_dark.iterrows():
        rect = plt.Rectangle(
            (row["cell_ll_lon"], row["cell_ll_lat"]),
            CELL_SIZE, CELL_SIZE,
            facecolor=HS_DARK_COLOR, edgecolor="none", alpha=hs_alpha, zorder=2,
        )
        ax.add_patch(rect)

    # AIS disabling events (green X markers)
    dis_size = 80 if panel_idx == 0 else 65
    dis_alpha = 0.9 if panel_idx == 0 else 0.7
    ax.scatter(
        close_view["gap_start_lon"], close_view["gap_start_lat"],
        s=dis_size, c=DISABLING_COLOR, marker="X",
        edgecolors="white", linewidths=0.4, zorder=12, alpha=dis_alpha,
    )
    if panel_idx == 0:
        # Soft glow behind markers in panel A
        ax.scatter(
            close_view["gap_start_lon"], close_view["gap_start_lat"],
            s=140, c=DISABLING_COLOR, marker="o",
            edgecolors="none", alpha=0.06, zorder=9,
        )

    # Arrows from gap start to gap end
    arrow_alpha = 0.18 if panel_idx == 0 else 0.12
    for _, row in close_view.iterrows():
        s_lon, s_lat = row["gap_start_lon"], row["gap_start_lat"]
        e_lon, e_lat = row["gap_end_lon"], row["gap_end_lat"]
        if (
            VIEW_LAT[0] <= e_lat <= VIEW_LAT[1]
            and VIEW_LON[0] <= e_lon <= VIEW_LON[1]
            and abs(e_lon - s_lon) + abs(e_lat - s_lat) > 0.3
        ):
            ax.annotate(
                "", xy=(e_lon, e_lat), xytext=(s_lon, s_lat),
                arrowprops=dict(
                    arrowstyle="-|>", color=DISABLING_COLOR,
                    alpha=arrow_alpha, lw=0.4, shrinkA=1, shrinkB=1,
                ),
                zorder=8,
            )

    ax.set_xlim(VIEW_LON)
    ax.set_ylim(VIEW_LAT)
    ax.set_ylabel("Latitude", fontsize=14)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.1, linewidth=0.3)

    # Land labels
    ax.text(-68.2, -24, "CHILE", fontsize=11, fontweight="bold",
            color="#5D4E37", alpha=0.8, ha="center", va="center",
            style="italic", rotation=90, zorder=8,
            fontfamily="serif")
    ax.text(-68.5, -18.4, "Peru", fontsize=8,
            color=LAND_EDGE, alpha=0.6, ha="center", va="center",
            style="italic", zorder=8)

# ── Panel-specific labels ─────────────────────────────────────────────
ax1.set_title(
    "(a)  Chile: AIS/VMS fishing effort only",
    fontsize=18, fontweight="bold", loc="left", pad=6,
)
ax1.text(
    -73, -25.5, "effort\nvoid", fontsize=15, fontweight="bold",
    color="#C0392B", alpha=0.55, ha="center", va="center", style="italic", zorder=7,
)

ax2.set_title(
    "(b)  Dark fishing fills the void",
    fontsize=18, fontweight="bold", loc="left", pad=6,
)
ax2.set_xlabel("Longitude", fontsize=14)

# Dark cells on panel B only
for _, row in dark_cells.iterrows():
    if not (VIEW_LAT[0] <= row["cell_ll_lat"] <= VIEW_LAT[1]):
        continue
    rect = plt.Rectangle(
        (row["cell_ll_lon"], row["cell_ll_lat"]),
        CELL_SIZE, CELL_SIZE,
        facecolor=DARK_COLOR, edgecolor="none", alpha=0.85, zorder=4,
    )
    ax2.add_patch(rect)

n_dark_view = dark_cells[
    dark_cells["cell_ll_lat"].between(VIEW_LAT[0], VIEW_LAT[1])
].shape[0]

# ── Legend ─────────────────────────────────────────────────────────────
legend_elements = [
    Patch(facecolor=COOP_COLOR, alpha=0.5, label="Cooperative monitoring (AIS/VMS)"),
    Line2D(
        [0], [0], marker="X", color="w", markerfacecolor=DISABLING_COLOR,
        markersize=8, markeredgecolor="white", markeredgewidth=0.5,
        label=f"AIS disabling events ({len(close_view)})",
    ),
    Patch(
        facecolor=DARK_COLOR, alpha=0.85,
        label=f"Illegal fishing detected ({n_dark_view} cells)",
    ),
    Patch(facecolor=HS_DARK_COLOR, alpha=0.5, label="High-seas dark fishing (legal)"),
    Line2D([0], [0], color=EEZ_LINE, linewidth=1.5, label="Chile EEZ boundary"),
]
fig.legend(
    handles=legend_elements, loc="lower center", ncol=3, fontsize=13,
    framealpha=0.95, edgecolor="#CBD5E1", fancybox=True,
    bbox_to_anchor=(0.5, 0.002), handletextpad=0.5, columnspacing=1.5,
)

plt.subplots_adjust(bottom=0.07, top=0.96, left=0.06, right=0.97)
fig.savefig(OUT / "fig_chile_northern_two_panel.png", dpi=250, bbox_inches="tight")
print(f"Saved: {OUT / 'fig_chile_northern_two_panel.png'}")
print(f"Dark cells in view: {n_dark_view}")
print(f"Disabling events in view: {len(close_view)}")
print(f"Cooperative cells in view: {coop_main[coop_main['cell_ll_lat'].between(*VIEW_LAT)].shape[0]}")
plt.close()
print("Done.")
