#!/usr/bin/env python3
"""
Chile VMS opener: overlay VMS, AIS, and dark fishing to see how
the dark fishing indicator fills holes in cooperative monitoring.

Produces 4 panels:
  1. Time series: VMS + AIS + dark detections (EEZ-month)
  2. Stacked-area: share of total effort by monitoring layer
  3. Spatial map: cells with dark-only vs AIS-present activity (sample month)
  4. Seasonal pattern: how each layer moves through the year
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "intro"

# ── 1. Load data ─────────────────────────────────────────────────────────
# VMS (EEZ-month, domestic CHL only for main series)
vms_raw = pd.read_parquet(ROOT / "vms" / "vms_eez_month.parquet")
vms = vms_raw[vms_raw["eez_id"] == 8465].copy()
vms["yyyymm"] = vms["year"].astype(int) * 100 + vms["month"].astype(int)
# Aggregate across source countries per month
vms_agg = (
    vms.groupby("yyyymm")
    .agg(vms_fishing_hours=("vms_fishing_hours", "sum"),
         vms_vessel_days=("vms_vessel_days", "sum"),
         n_cells_active=("n_cells_active", "max"))
    .reset_index()
)
vms_agg["date"] = pd.to_datetime(vms_agg["yyyymm"].astype(str), format="%Y%m")

# AIS (EEZ-month)
ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
ais_chl = ais[ais["eez_id"] == 8465].copy()
ais_chl["date"] = pd.to_datetime(ais_chl["yyyymm"].astype(str), format="%Y%m")

# Dark detections (EEZ-month, all sensors)
dark = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")
dark_chl = dark[dark["eez_id"] == 8465].copy()
dark_chl["yyyymm"] = dark_chl["year"].astype(int) * 100 + dark_chl["month"].astype(int)
dark_chl["date"] = pd.to_datetime(dark_chl["yyyymm"].astype(str), format="%Y%m")

# DFI v2 (EEZ-month, z-score index)
dfi = pd.read_parquet(ROOT / "dfi_v2_eez_month.parquet")
dfi_chl = dfi[dfi["eez_id"] == 8465].copy()
dfi_chl["date"] = pd.to_datetime(dfi_chl["yyyymm"].astype(str), format="%Y%m")

# AIS flag composition
flags = pd.read_parquet(ROOT / "ais_flag_global.parquet")
flags_chl = flags[flags["eez_id"] == 8465]

# ── 2. Build combined panel ──────────────────────────────────────────────
panel = (
    dark_chl[["date", "yyyymm", "total_dark_detections",
              "sar_detect_dark_fishing", "viirs_detections",
              "s2_detect_dark_vessel"]]
    .merge(ais_chl[["date", "ais_fishing_hours", "ais_n_vessels",
                    "ais_n_cells_active"]], on="date", how="left")
    .merge(vms_agg[["date", "vms_fishing_hours", "n_cells_active"]],
           on="date", how="left")
    .merge(dfi_chl[["date", "dfi_v2_mean", "z_sar_mean", "z_viirs_mean"]],
           on="date", how="left")
    .sort_values("date")
)

print(f"Panel: {len(panel)} months, {panel.date.min()} to {panel.date.max()}")
print(f"VMS coverage: {panel.vms_fishing_hours.notna().sum()} months with data")
print(f"AIS coverage: {panel.ais_fishing_hours.notna().sum()} months with data")
print(f"Dark detection coverage: {panel.total_dark_detections.notna().sum()} months")

# ── 3. Figure 1: Three-layer time series ─────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
fig.suptitle("Chile (EEZ 8465): Three Layers of Fishing Effort Monitoring",
             fontsize=21, fontweight="bold", y=0.98)

# Panel A: VMS fishing hours
ax = axes[0]
ax.fill_between(panel.date, 0, panel.vms_fishing_hours.fillna(0),
                alpha=0.4, color="#2196F3", label="VMS fishing hours")
ax.plot(panel.date, panel.vms_fishing_hours, color="#1565C0", linewidth=1.2)
# Mark pre-VMS era
vms_start = pd.Timestamp("2019-02-01")
ax.axvspan(panel.date.min(), vms_start, alpha=0.08, color="red")
ax.text(pd.Timestamp("2018-01-01"), ax.get_ylim()[1] * 0.5,
        "No VMS", ha="center", fontsize=18, color="red", alpha=0.7,
        fontweight="bold")
ax.set_ylabel("VMS fishing hours")
ax.set_title("A. VMS Effort (Chilean domestic fleet)", fontsize=18, loc="left")
ax.legend(loc="upper right", fontsize=18)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}K"))

# Panel B: AIS fishing hours
ax = axes[1]
ax.fill_between(panel.date, 0, panel.ais_fishing_hours.fillna(0),
                alpha=0.4, color="#4CAF50", label="AIS fishing hours")
ax.plot(panel.date, panel.ais_fishing_hours, color="#2E7D32", linewidth=1.2)
ax.set_ylabel("AIS fishing hours")
ax.set_title("B. AIS Effort (all flags: ~70 CHL + foreign vessels)", fontsize=18, loc="left")
ax.legend(loc="upper right", fontsize=18)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}K"))

# Panel C: Dark detections (SAR + VIIRS + S2)
ax = axes[2]
ax.bar(panel.date, panel.sar_detect_dark_fishing, width=25, alpha=0.7,
       color="#FF9800", label="SAR dark")
ax.bar(panel.date, panel.viirs_detections, width=25, alpha=0.5,
       bottom=panel.sar_detect_dark_fishing,
       color="#F44336", label="VIIRS")
s2_vals = panel.s2_detect_dark_vessel.fillna(0)
ax.bar(panel.date, s2_vals, width=25, alpha=0.5,
       bottom=panel.sar_detect_dark_fishing + panel.viirs_detections,
       color="#9C27B0", label="Sentinel-2")
ax.set_ylabel("Dark detections")
ax.set_title("C. Dark Fishing Detections (unmatched to AIS)", fontsize=18, loc="left")
ax.legend(loc="upper right", fontsize=18)
ax.set_xlabel("Date")

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "fig_chile_vms_three_layers.png", dpi=180, bbox_inches="tight")
print(f"Saved: {OUT / 'fig_chile_vms_three_layers.png'}")
plt.close()

# ── 4. Figure 2: Normalized overlay — who sees what? ────────────────────
fig, ax = plt.subplots(figsize=(14, 5))

# Normalize each series to [0,1] for visual comparison
for col, label, color, ls in [
    ("vms_fishing_hours", "VMS (domestic)", "#2196F3", "-"),
    ("ais_fishing_hours", "AIS (all flags)", "#4CAF50", "-"),
    ("total_dark_detections", "Dark detections", "#FF5722", "-"),
]:
    s = panel[col].copy()
    s_norm = (s - s.min()) / (s.max() - s.min())
    ax.plot(panel.date, s_norm, label=label, color=color, linewidth=2,
            linestyle=ls, alpha=0.85)

ax.axvspan(panel.date.min(), vms_start, alpha=0.08, color="red")
ax.text(pd.Timestamp("2018-01-01"), 0.92, "Pre-VMS", ha="center",
        fontsize=18, color="red", alpha=0.7, fontweight="bold")

# Annotate divergence periods
ax.set_ylabel("Normalized (0–1)")
ax.set_xlabel("Date")
ax.set_title("Chile: VMS vs AIS vs Dark Fishing (normalized)",
             fontsize=19, fontweight="bold")
ax.legend(loc="upper left", fontsize=18)
ax.set_ylim(-0.05, 1.15)
fig.savefig(OUT / "fig_chile_vms_normalized_overlay.png", dpi=180,
            bbox_inches="tight")
print(f"Saved: {OUT / 'fig_chile_vms_normalized_overlay.png'}")
plt.close()

# ── 5. Figure 3: Seasonal pattern by layer ──────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Chile: Seasonal Patterns by Monitoring Layer",
             fontsize=19, fontweight="bold")

for ax, (col, label, color, unit) in zip(axes, [
    ("vms_fishing_hours", "VMS (2019–2025)", "#2196F3", "hours"),
    ("ais_fishing_hours", "AIS (2017–2024)", "#4CAF50", "hours"),
    ("total_dark_detections", "Dark (2017–2025)", "#FF5722", "detections"),
]):
    sub = panel[panel[col].notna()].copy()
    sub["mo"] = sub.date.dt.month
    seasonal = sub.groupby("mo")[col].agg(["mean", "std"]).reset_index()
    ax.bar(seasonal.mo, seasonal["mean"], yerr=seasonal["std"],
           color=color, alpha=0.7, capsize=3)
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Mean {unit}/month")
    ax.set_title(label, fontsize=18)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J",
                         "J", "A", "S", "O", "N", "D"])

plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT / "fig_chile_vms_seasonal.png", dpi=180, bbox_inches="tight")
print(f"Saved: {OUT / 'fig_chile_vms_seasonal.png'}")
plt.close()

# ── 6. Figure 4: Cell-level spatial map (sample months) ─────────────────
try:
    import geopandas as gpd
    from shapely.geometry import box
    HAS_GEO = True
except ImportError:
    HAS_GEO = False
    print("geopandas not available — skipping spatial map")

if HAS_GEO:
    # Load cell data for the month with most dark-only cells (Apr 2024)
    ci = pd.read_parquet(ROOT / "cell_indices_month" / "cell_indices_202404.parquet")
    chl_cells = ci[ci["eez_id"] == 8465].copy()

    # Classify cells — exclude dark fishing within 100 km of shore
    offshore_mask = chl_cells["distance_to_shore_km"] >= 100
    has_dark = (
        offshore_mask &
        ((chl_cells["n_detect_dark_fishing"] > 0) |
         (chl_cells["n_detect_sum"] > 0) |
         (chl_cells.get("s2_detect_dark_vessel", pd.Series(0)) > 0))
    )

    # For this map we need to show where dark fishing occurs
    # Since AIS cell-level isn't in cell_indices for Chile,
    # use ship density as proxy for cooperative fishing presence
    has_coop = chl_cells["sd_fishing"] > 0

    chl_cells["category"] = "Neither"
    chl_cells.loc[has_dark & ~has_coop, "category"] = "Dark only"
    chl_cells.loc[~has_dark & has_coop, "category"] = "Cooperative only"
    chl_cells.loc[has_dark & has_coop, "category"] = "Both"

    cat_counts = chl_cells["category"].value_counts()
    print("\nCell classification (Jul 2021):")
    print(cat_counts)

    # Create spatial geometries
    res = 0.1
    geom = [
        box(row.cell_ll_lon, row.cell_ll_lat,
            row.cell_ll_lon + res, row.cell_ll_lat + res)
        for _, row in chl_cells[chl_cells["category"] != "Neither"].iterrows()
    ]
    gdf = gpd.GeoDataFrame(
        chl_cells[chl_cells["category"] != "Neither"].reset_index(drop=True),
        geometry=geom, crs="EPSG:4326"
    )

    color_map = {
        "Dark only": "#FF5722",
        "Cooperative only": "#2196F3",
        "Both": "#9C27B0",
    }

    fig, ax = plt.subplots(figsize=(8, 14))

    # Plot in order: cooperative first (background), both, dark on top
    for cat in ["Cooperative only", "Both", "Dark only"]:
        color = color_map[cat]
        sub = gdf[gdf["category"] == cat]
        if len(sub):
            sub.plot(ax=ax, color=color, alpha=0.6)

    # Manual legend with patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_map[c], alpha=0.6,
              label=f"{c} ({cat_counts.get(c, 0):,} cells)")
        for c in ["Dark only", "Both", "Cooperative only"]
    ]
    ax.legend(handles=legend_elements, loc="lower left", fontsize=18,
              framealpha=0.9)

    ax.set_xlim(-85, -65)
    ax.set_ylim(-57, -17)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Chile EEZ: Dark Fishing vs Cooperative Monitoring\n"
                 "April 2024 — ship density as cooperative proxy",
                 fontsize=19, fontweight="bold")
    ax.set_aspect("equal")

    fig.savefig(OUT / "fig_chile_vms_cell_map.png", dpi=180, bbox_inches="tight")
    print(f"Saved: {OUT / 'fig_chile_vms_cell_map.png'}")
    plt.close()

# ── 7. Figure 5: The "gap" — VMS + AIS vs Dark over time ────────────────
fig, ax = plt.subplots(figsize=(14, 6))

# Z-score normalize hours to make comparable
ais_z = (panel["ais_fishing_hours"] - panel["ais_fishing_hours"].mean()) / panel["ais_fishing_hours"].std()
vms_z = (panel["vms_fishing_hours"] - panel["vms_fishing_hours"].mean()) / panel["vms_fishing_hours"].std()

# Combined cooperative effort: VMS + AIS (z-scored, take max where both exist)
coop_z = pd.concat([ais_z, vms_z], axis=1).max(axis=1)

# Dark fishing index
dark_z = panel["dfi_v2_mean"]

ax.fill_between(panel.date, 0, coop_z.clip(lower=0), alpha=0.3,
                color="#2196F3", label="Cooperative effort (VMS+AIS)")
ax.plot(panel.date, coop_z, color="#1565C0", linewidth=1.5)
ax.plot(panel.date, dark_z, color="#FF5722", linewidth=2,
        label="Dark fishing index (DFI v2)")

# Highlight months where dark is high but cooperative is low
gap = (dark_z > 0.5) & (coop_z < 0)
for i, row in panel[gap].iterrows():
    ax.axvspan(row.date - pd.Timedelta(days=15),
               row.date + pd.Timedelta(days=15),
               alpha=0.08, color="red")

ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
ax.set_ylabel("Z-score")
ax.set_xlabel("Date")
ax.set_title("Chile: When Dark Fishing Fills the Monitoring Gap\n"
             "(Red shading = dark fishing high, cooperative effort low)",
             fontsize=19, fontweight="bold")
ax.legend(loc="upper left", fontsize=18)

fig.savefig(OUT / "fig_chile_vms_gap_analysis.png", dpi=180, bbox_inches="tight")
print(f"Saved: {OUT / 'fig_chile_vms_gap_analysis.png'}")
plt.close()

# ── 8. Print headline stats ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("CHILE VMS OPENER — HEADLINE STATS")
print("=" * 60)

# VMS vs AIS coverage
overlap = panel[(panel.vms_fishing_hours.notna()) & (panel.ais_fishing_hours.notna())]
print(f"\nOverlap period (both VMS+AIS): {len(overlap)} months")
if len(overlap):
    vms_mean = overlap["vms_fishing_hours"].mean()
    ais_mean = overlap["ais_fishing_hours"].mean()
    ratio = vms_mean / ais_mean
    print(f"  VMS mean: {vms_mean:,.0f} hrs/month")
    print(f"  AIS mean: {ais_mean:,.0f} hrs/month")
    print(f"  VMS/AIS ratio: {ratio:.1f}x (VMS sees {ratio:.0f}x more effort)")

# Pre-VMS era
pre_vms = panel[panel.date < vms_start]
print(f"\nPre-VMS era ({pre_vms.date.min().strftime('%Y-%m')} to "
      f"{pre_vms.date.max().strftime('%Y-%m')}):")
print(f"  AIS: {pre_vms.ais_fishing_hours.mean():,.0f} hrs/month")
print(f"  Dark detections: {pre_vms.total_dark_detections.mean():,.0f}/month")
print(f"  VMS: ZERO")

# Chinese fleet
chn = flags_chl[flags_chl["flag"] == "CHN"]
print(f"\nChinese fleet in Chile EEZ (AIS):")
for _, r in chn.iterrows():
    print(f"  {r['year']}: {r['n_vessels']} vessels, "
          f"{r['fishing_hours']:,.0f} fishing hrs "
          f"({r['fishing_hours']/r['n_vessels']:.1f} hrs/vessel)")

# Dark vs cooperative correlation
corr_ais_dark = panel[["ais_fishing_hours", "total_dark_detections"]].corr().iloc[0, 1]
corr_vms_dark = panel[["vms_fishing_hours", "total_dark_detections"]].corr().iloc[0, 1]
print(f"\nCorrelations with dark detections:")
print(f"  AIS vs dark: r={corr_ais_dark:.3f}")
print(f"  VMS vs dark: r={corr_vms_dark:.3f}")

print("\nDone.")
