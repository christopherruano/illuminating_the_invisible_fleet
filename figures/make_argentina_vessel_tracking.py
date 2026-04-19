"""
Argentina vessel tracking figure — Jing Yuan 626 going dark.

Two panels:
  Left:  Feb 22, 2018 — dark fleet at boundary, chase location marked
  Right: Shelf break zoom — dark fishing hotspot + Jing Yuan 626 timeline

Output: figures/argentina_vessel_tracking.png
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import interpolate
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT = ROOT / "figures" / "argentina_vessel_tracking.png"

# ── Colors (light academic scheme) ────────────────────────────────────
OCEAN = "#dce9f5"          # pale blue ocean
LAND = "#f0ece3"           # warm off-white land
LAND_EDGE = "#b0a898"      # subtle land border
EEZ_LINE = "#1a5276"       # dark teal boundary
DARK_CORE = "#c0392b"      # strong red for dark vessels
DARK_GLOW = "#e74c3c"      # lighter red halo
MATCHED_DIM = "#5b9bd5"    # blue for AIS-matched
TRACK_ON = "#1e8449"       # deep green = AIS on
TRACK_DARK = "#c0392b"     # red = AIS off / intercept
TEXT_DARK = "#1a1a1a"      # near-black text
TEXT_MID = "#555555"        # mid-gray for secondary text
GOLD = "#d4ac0d"           # boundary-proximity diamonds
BG = "#ffffff"             # figure background

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "figure.facecolor": BG,
    "text.color": TEXT_DARK,
    "axes.labelcolor": TEXT_DARK,
    "axes.edgecolor": "#999999",
    "xtick.color": TEXT_MID,
    "ytick.color": TEXT_MID,
})

# ── Load land ─────────────────────────────────────────────────────────
countries = gpd.read_file(ROOT / "eezs" / "ne_50m_countries.gpkg")
south_am = countries[countries["CONTINENT"] == "South America"]
falklands = countries[countries["NAME"].str.contains("Falk|Malvin", case=False, na=False)]
land = pd.concat([south_am, falklands], ignore_index=True)

# ── Build EEZ boundary ────────────────────────────────────────────────
eez = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet")
arg_cells = eez[eez["eez_id"] == 8466]

boundary_raw = arg_cells.groupby("cell_ll_lat")["cell_ll_lon"].max().reset_index()
boundary_raw.columns = ["lat", "lon_ll"]
boundary_raw["lon_edge"] = boundary_raw["lon_ll"] + 0.1
boundary_raw = boundary_raw.sort_values("lat")

west_boundary = arg_cells.groupby("cell_ll_lat")["cell_ll_lon"].min().reset_index()
west_boundary.columns = ["lat", "lon_west"]
west_boundary = west_boundary.sort_values("lat")

f_boundary = interpolate.interp1d(
    boundary_raw["lat"].values, boundary_raw["lon_edge"].values,
    kind="linear", fill_value="extrapolate",
)


def load_sar(path, lat_range=(-55, -35), lon_range=(-66, -52)):
    df = pd.read_csv(path)
    df["timestamp_dt"] = pd.to_datetime(
        df["timestamp"].str.replace(" UTC", ""), format="mixed")
    df["date"] = df["timestamp_dt"].dt.date
    mask = ((df["lat"] >= lat_range[0]) & (df["lat"] <= lat_range[1]) &
            (df["lon"] >= lon_range[0]) & (df["lon"] <= lon_range[1]))
    df = df[mask].copy()
    df["is_dark"] = df["matched_category"] == "unmatched"
    df["boundary_lon"] = f_boundary(df["lat"].values)
    df["dist_to_boundary"] = df["lon"] - df["boundary_lon"]
    df["inside_eez"] = df["dist_to_boundary"] <= 0
    return df


def plot_land_on(ax, extent):
    land.plot(ax=ax, color=LAND, edgecolor=LAND_EDGE, linewidth=0.4, zorder=2)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])


def plot_boundary(ax, lat_range, glow=True, fill=True):
    bnd = boundary_raw[(boundary_raw["lat"] >= lat_range[0] - 1) &
                       (boundary_raw["lat"] <= lat_range[1] + 1)]
    # Clean dashed line for EEZ boundary
    ax.plot(bnd["lon_edge"], bnd["lat"], color=EEZ_LINE,
            linewidth=1.8, linestyle="--", alpha=0.85, zorder=5)
    if fill:
        west = west_boundary[(west_boundary["lat"] >= lat_range[0] - 1) &
                             (west_boundary["lat"] <= lat_range[1] + 1)]
        merged = bnd.merge(west, on="lat")
        if len(merged) > 0:
            ax.fill_betweenx(merged["lat"], merged["lon_west"],
                             merged["lon_edge"],
                             color="#a3c4e0", alpha=0.40)


# ══════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════
print("Loading SAR data...")
sar_feb = load_sar(ROOT / "radar/detections/sar_vessel_detections_pipev20231026_201802.csv")
sar_dec = load_sar(ROOT / "radar/detections/sar_vessel_detections_pipev20231026_201712.csv")
sar_jan = load_sar(ROOT / "radar/detections/sar_vessel_detections_pipev20231026_201801.csv")

feb22 = sar_feb[sar_feb["date"] == pd.Timestamp("2018-02-22").date()]
feb22_dark = feb22[feb22["is_dark"]]
feb22_matched = feb22[~feb22["is_dark"]]

# ══════════════════════════════════════════════════════════════════════
# Build figure — stacked: overview on top, zoom below
# ══════════════════════════════════════════════════════════════════════
print("Building figure...")
from matplotlib.patches import FancyBboxPatch, ConnectionPatch, Patch

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(13, 9))
fig.subplots_adjust(hspace=0.18)

# ── Zoom box coordinates (used by both panels) ───────────────────────
zoom_lat = (-46.8, -44.2)
zoom_lon = (-62.0, -59.0)

# ══════════════════════════════════════════════════════════════════════
# TOP PANEL: Feb 22, 2018 — full shelf overview with heatmap
# ══════════════════════════════════════════════════════════════════════
ax = ax_top
ax.set_facecolor(OCEAN)

lat_range = (-48.5, -41.0)
lon_range = (-65.5, -56.5)
extent = (lon_range[0], lon_range[1], lat_range[0], lat_range[1])

plot_land_on(ax, extent)
plot_boundary(ax, lat_range)

# Zone labels — small, unobtrusive
mid_lat = -44.8
bnd_mid = float(f_boundary(mid_lat))
ax.text(bnd_mid - 2.5, -41.5, "ARGENTINA EEZ",
        fontsize=10, fontweight="bold", color=EEZ_LINE, alpha=0.5,
        ha="center", style="italic")
ax.text(bnd_mid + 1.8, -41.5, "HIGH SEAS",
        fontsize=10, fontweight="bold", color="#7f8c8d", alpha=0.5,
        ha="center", style="italic")

# AIS-matched vessels — blue triangles
m = feb22_matched[
    (feb22_matched["lat"] >= lat_range[0]) & (feb22_matched["lat"] <= lat_range[1]) &
    (feb22_matched["lon"] >= lon_range[0]) & (feb22_matched["lon"] <= lon_range[1])
]
ax.scatter(m["lon"], m["lat"],
           s=np.clip(m["length_m"].fillna(30) * 0.5, 12, 40),
           c=MATCHED_DIM, alpha=0.75, edgecolors="#1a3a6a", linewidths=0.5,
           marker="^", zorder=10)

# Dark vessels — heatmap
d = feb22_dark[
    (feb22_dark["lat"] >= lat_range[0]) & (feb22_dark["lat"] <= lat_range[1]) &
    (feb22_dark["lon"] >= lon_range[0]) & (feb22_dark["lon"] <= lon_range[1])
]

hist_bins_lon = np.arange(lon_range[0], lon_range[1] + 0.1, 0.1)
hist_bins_lat = np.arange(lat_range[0], lat_range[1] + 0.1, 0.1)
H, xedges, yedges = np.histogram2d(
    d["lon"].values, d["lat"].values,
    bins=[hist_bins_lon, hist_bins_lat],
)
H_smooth = gaussian_filter(H.T, sigma=3)

dark_cmap = LinearSegmentedColormap.from_list("dark_fleet", [
    (0.0, (1.0, 0.92, 0.70, 0.0)),
    (0.10, (1.0, 0.85, 0.45, 0.25)),
    (0.30, (0.95, 0.60, 0.20, 0.50)),
    (0.55, (0.88, 0.30, 0.10, 0.65)),
    (0.80, (0.72, 0.12, 0.08, 0.78)),
    (1.0, (0.50, 0.05, 0.05, 0.88)),
])

H_masked = np.ma.masked_where(H_smooth < 0.05 * H_smooth.max(), H_smooth)
ax.pcolormesh(xedges, yedges, H_masked,
              cmap=dark_cmap, zorder=5, rasterized=True)

# Individual dark dots on top
ax.scatter(d["lon"], d["lat"], s=10,
           c="#4a0e0e", alpha=0.4, edgecolors="none", zorder=7)

# Zoom box — rectangle showing where bottom panel magnifies
rect = plt.Rectangle((zoom_lon[0], zoom_lat[0]),
                      zoom_lon[1] - zoom_lon[0], zoom_lat[1] - zoom_lat[0],
                      linewidth=2, edgecolor=TEXT_DARK, facecolor="none",
                      linestyle="-", zorder=15)
ax.add_patch(rect)

# Stats — inline with legend row
n_dark_inside = d["inside_eez"].sum()
stats_text = (f"SAR pass: Feb 22, 2018  |  {len(d)} dark vessels  |  "
              f"{n_dark_inside} inside EEZ  |  median 1.9 km from boundary")

ax.set_ylabel("Latitude", fontsize=9)
ax.set_title("(a)  The dark fleet at the boundary  \u2014  single SAR pass",
             fontsize=12, fontweight="bold", color=TEXT_DARK, loc="left", pad=6)
ax.set_aspect("equal")
ax.grid(True, alpha=0.12, linewidth=0.3, color="#888888")
ax.tick_params(labelsize=8)

# Legend — compact, one row, with stats text
legend_l = [
    Patch(facecolor=DARK_CORE, alpha=0.6, edgecolor="#4a1010",
          label="Dark fleet density"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=MATCHED_DIM,
           markersize=7, label="AIS-matched", linestyle="None",
           markeredgecolor="#1a3a6a", markeredgewidth=0.5),
    Line2D([0], [0], color=EEZ_LINE, linewidth=1.5, linestyle="--",
           label="EEZ boundary"),
]
ax.legend(handles=legend_l, loc="lower right", fontsize=7,
          framealpha=0.9, facecolor="white", edgecolor="#cccccc",
          labelcolor=TEXT_DARK, ncol=3)


# ══════════════════════════════════════════════════════════════════════
# BOTTOM PANEL: Shelf break zoom — vessel tracking
# ══════════════════════════════════════════════════════════════════════
ax = ax_bot
ax.set_facecolor(OCEAN)

zoom_extent = (zoom_lon[0], zoom_lon[1], zoom_lat[0], zoom_lat[1])
plot_land_on(ax, zoom_extent)
plot_boundary(ax, zoom_lat, glow=True, fill=True)

# Dark detections from Dec 2017 – Feb 2018
dark_layers = []
for sar_df, month_label, alpha_val in [
    (sar_dec, "Dec 2017", 0.25),
    (sar_jan, "Jan 2018", 0.30),
    (sar_feb, "Feb 2018", 0.40),
]:
    mask = (sar_df["is_dark"] &
            (sar_df["lat"] >= zoom_lat[0]) & (sar_df["lat"] <= zoom_lat[1]) &
            (sar_df["lon"] >= zoom_lon[0]) & (sar_df["lon"] <= zoom_lon[1]))
    dark_layers.append((sar_df[mask], month_label, alpha_val))

for dark_sub, label, alpha_val in dark_layers:
    ax.scatter(dark_sub["lon"], dark_sub["lat"], s=18,
               c=DARK_CORE, alpha=alpha_val * 0.8, edgecolors="#4a1010",
               linewidths=0.2, zorder=4)

# Matched vessels for context
for sar_df in [sar_dec, sar_jan, sar_feb]:
    matched_sub = sar_df[
        (~sar_df["is_dark"]) &
        (sar_df["lat"] >= zoom_lat[0]) & (sar_df["lat"] <= zoom_lat[1]) &
        (sar_df["lon"] >= zoom_lon[0]) & (sar_df["lon"] <= zoom_lon[1])
    ]
    ax.scatter(matched_sub["lon"], matched_sub["lat"], s=12,
               c=MATCHED_DIM, alpha=0.3, edgecolors="none", marker="^", zorder=3)

# ── Jing Yuan 626 — 3 tracking points ────────────────────────────────
jy_lat_dec, jy_lon_dec = -45.527, -60.511
jy_lat_dark, jy_lon_dark = -45.623, -60.568
jy_lat_chase, jy_lon_chase = -45.7, -60.8

# Trajectory arrows
ax.annotate("", xy=(jy_lon_dark, jy_lat_dark),
            xytext=(jy_lon_dec, jy_lat_dec),
            arrowprops=dict(arrowstyle="-|>", color=TRACK_DARK,
                            lw=2, alpha=0.6, connectionstyle="arc3,rad=0.2"))
ax.annotate("", xy=(jy_lon_chase, jy_lat_chase),
            xytext=(jy_lon_dark, jy_lat_dark),
            arrowprops=dict(arrowstyle="-|>", color=TRACK_DARK,
                            lw=2, alpha=0.8, connectionstyle="arc3,rad=0.15"))

# Point 1: AIS on — label upper-right, well clear
ax.scatter(jy_lon_dec, jy_lat_dec, s=180, c=TRACK_ON, alpha=0.95,
           edgecolors="white", linewidths=1.5, marker="*", zorder=9)
ax.annotate("Dec 2017 \u2014 AIS on", (jy_lon_dec, jy_lat_dec),
            textcoords="offset points", xytext=(60, 45),
            fontsize=9.5, fontweight="bold", color=TRACK_ON,
            arrowprops=dict(arrowstyle="-", color=TRACK_ON, lw=0.8, alpha=0.6),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor=TRACK_ON, alpha=0.95), zorder=12)

# Point 2: AIS off — label right, below point 1
ax.scatter(jy_lon_dark, jy_lat_dark, s=180, c=TRACK_DARK, alpha=0.95,
           edgecolors="white", linewidths=1.5, marker="X", zorder=9)
ax.annotate("Feb 9 \u2014 AIS off", (jy_lon_dark, jy_lat_dark),
            textcoords="offset points", xytext=(60, -5),
            fontsize=9.5, fontweight="bold", color=TRACK_DARK,
            arrowprops=dict(arrowstyle="-", color=TRACK_DARK, lw=0.8, alpha=0.6),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor=TRACK_DARK, alpha=0.95), zorder=12)

# Point 3: Intercepted — label lower-left, well below others
ax.scatter(jy_lon_chase, jy_lat_chase, s=200, c=TRACK_DARK, alpha=0.95,
           edgecolors="white", linewidths=2, marker="P", zorder=9)
ax.annotate("Feb 24 \u2014 intercepted, shots fired",
            (jy_lon_chase, jy_lat_chase),
            textcoords="offset points", xytext=(-100, -45),
            fontsize=9.5, fontweight="bold", color=TRACK_DARK,
            arrowprops=dict(arrowstyle="-", color=TRACK_DARK, lw=0.8, alpha=0.6),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor=TRACK_DARK, alpha=0.95, linewidth=1.5), zorder=12)

total_dark_zoom = sum(len(dl[0]) for dl in dark_layers)

# Zone labels
bnd_at_zoom = float(f_boundary(-45.5))
ax.text(bnd_at_zoom - 0.6, -44.4, "EEZ",
        fontsize=10, fontweight="bold", color=EEZ_LINE, alpha=0.5,
        ha="center", style="italic")
ax.text(bnd_at_zoom + 0.6, -44.4, "HIGH SEAS",
        fontsize=10, fontweight="bold", color="#7f8c8d", alpha=0.5,
        ha="center", style="italic")

ax.set_title("(b)  Tracking the Jing Yuan 626  \u2014  Dec 2017 to Feb 2018",
             fontsize=12, fontweight="bold", color=TEXT_DARK, loc="left", pad=6)
ax.set_xlabel("Longitude", fontsize=9)
ax.set_ylabel("Latitude", fontsize=9)
ax.set_aspect("equal")
ax.grid(True, alpha=0.12, linewidth=0.3, color="#888888")
ax.tick_params(labelsize=8)

# Legend — compact
legend_r = [
    Line2D([0], [0], marker="*", color="w", markerfacecolor=TRACK_ON,
           markersize=9, label="AIS on", linestyle="None"),
    Line2D([0], [0], marker="X", color="w", markerfacecolor=TRACK_DARK,
           markersize=9, label="AIS off", linestyle="None"),
    Line2D([0], [0], marker="P", color="w", markerfacecolor=TRACK_DARK,
           markersize=9, label="Intercepted", linestyle="None"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=DARK_CORE,
           markersize=6, label="Dark detections", linestyle="None"),
    Line2D([0], [0], color=EEZ_LINE, linewidth=1.5, linestyle="--",
           label="EEZ boundary"),
]
ax.legend(handles=legend_r, loc="lower right", fontsize=8,
          framealpha=0.9, facecolor="white", edgecolor="#cccccc",
          labelcolor=TEXT_DARK, ncol=2)

# ── Zoom connector lines between panels ───────────────────────────────
for (x_frac, y_corner) in [(0, 0), (1, 0), (0, 1), (1, 1)]:
    x = zoom_lon[0] + x_frac * (zoom_lon[1] - zoom_lon[0])
    y = zoom_lat[0] + y_corner * (zoom_lat[1] - zoom_lat[0])
    # Connect bottom corners of top-panel rect to top corners of bottom panel
    if y_corner == 0:  # bottom edge of rect → top edge of bottom panel
        con = ConnectionPatch(
            xyA=(x, y), xyB=(zoom_lon[0] + x_frac * (zoom_lon[1] - zoom_lon[0]),
                              zoom_lat[1]),
            coordsA="data", coordsB="data",
            axesA=ax_top, axesB=ax_bot,
            color="#666666", linewidth=0.8, linestyle=":", alpha=0.5)
        fig.add_artist(con)

fig.savefig(OUT, dpi=250, bbox_inches="tight", facecolor=BG)
print(f"Saved: {OUT}")
print(f"Size: {OUT.stat().st_size / 1024:.0f} KB")
