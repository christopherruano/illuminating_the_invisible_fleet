#!/usr/bin/env python3
"""
section2_redux.py — V2 Index Construction Figures
==================================================
Adapted from make_section2_figures.py for the unified V2 DFI
(3-sensor residualized index: SAR 0.5, VIIRS 0.3, S2 0.2).

Key change from V1: no separate UVP. ALL three sensors are residualized
against shipping lanes + shore distance, then z-scored and combined.

Figures saved as index_redux/figures/s2r_*.png:
  2r.1  Raw detections — same 3-panel (VIIRS, SAR, S2) regional map
  2r.2  Observation coverage — same 3-panel coverage map
  2r.3  Bayesian smoothing — shrinkage illustration (now 3 sensors)
  2r.4  Residualization — before/after shipping lane removal (ALL sensors)
  2r.5  Per-sensor z-scores — 3-panel after residualization
  2r.6  Fixed-weight combination — how weights merge 3 sensors into DFI v2
  2r.7  Global DFI v2 — hero composite map

Usage:
    python3 -m index_redux.section2_redux               # default: Jan 2022
    python3 -m index_redux.section2_redux --month 202307
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

import cartopy.crs as ccrs
import cartopy.feature as cfeature

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS, W_SAR, W_VIIRS, W_S2

# ── Paths ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "cell_indices_month"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────
MAP_BG    = "#080818"
MAP_LAND  = "#1a1a2e"
MAP_COAST = "#555555"
MAP_TEXT  = "#cccccc"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
    "axes.titlesize": 18,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "figure.facecolor": "white",
})

WEST_AFRICA = {"lon": (-25, 15), "lat": (-12, 15), "name": "Gulf of Guinea"}
SE_ASIA     = {"lon": (95, 135), "lat": (-12, 22), "name": "Southeast Asia"}
LAT_MIN, LAT_MAX = -60, 75

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ── Data loading ───────────────────────────────────────────────────────
def load_month(yyyymm: str, min_dist_km: float = 10.0) -> pd.DataFrame:
    """Load a single cell_indices month and compute V2 on-the-fly."""
    path = INDEX_DIR / f"cell_indices_{yyyymm}.parquet"
    if not path.exists():
        sys.exit(f"Not found: {path}")
    df = pd.read_parquet(path)
    df = df[(df["cell_ll_lat"] >= LAT_MIN) & (df["cell_ll_lat"] <= LAT_MAX)].copy()
    if min_dist_km > 0 and "distance_to_shore_km" in df.columns:
        df = df[df["distance_to_shore_km"].isna() | (df["distance_to_shore_km"] >= min_dist_km)].copy()
    df["lat_c"] = df["cell_ll_lat"] + 0.05
    df["lon_c"] = df["cell_ll_lon"] + 0.05

    # Compute V2 columns on-the-fly
    v2 = compute_v2_for_month(df)
    df["v2_z_sar"] = v2["z_sar"]
    df["v2_z_viirs"] = v2["z_viirs"]
    df["v2_z_s2"] = v2["z_s2"]
    df["v2_dfi"] = v2["dfi_v2"]
    df["v2_n_sensors"] = v2["n_sensors"]
    df["v2_sar_rate_raw"] = v2["sar_rate_raw"]

    log.info("Loaded %s: %s cells, V2 computed", yyyymm, f"{len(df):,}")
    return df


def crop(df: pd.DataFrame, region: dict) -> pd.DataFrame:
    lo, la = region["lon"], region["lat"]
    return df[(df["cell_ll_lon"] >= lo[0]) & (df["cell_ll_lon"] <= lo[1])
              & (df["cell_ll_lat"] >= la[0]) & (df["cell_ll_lat"] <= la[1])].copy()


# ── Dark-background map helpers ───────────────────────────────────────
def _dark_ax(fig, nrows, ncols, idx, region, title=""):
    ax = fig.add_subplot(nrows, ncols, idx, projection=ccrs.PlateCarree())
    ax.set_extent([*region["lon"], *region["lat"]], crs=ccrs.PlateCarree())
    ax.set_facecolor(MAP_BG)
    ax.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color=MAP_COAST)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, color=MAP_COAST, linestyle=":")
    if title:
        ax.set_title(title, fontsize=48, fontweight="bold", color=MAP_TEXT, pad=10)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="#333333", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {"size": 11, "color": MAP_COAST}
    gl.ylabel_style = {"size": 11, "color": MAP_COAST}
    return ax


def _dark_cbar(fig, sc, ax, label="", shrink=0.7):
    cbar = fig.colorbar(sc, ax=ax, shrink=shrink, pad=0.02, aspect=25)
    cbar.set_label(label, fontsize=39, color=MAP_TEXT)
    cbar.ax.tick_params(colors=MAP_TEXT, labelsize=39)
    cbar.outline.set_edgecolor(MAP_COAST)
    return cbar


# ===================================================================
# FIGURE 2r.1: What Each Satellite Detects (same as V1)
# ===================================================================
def fig_2r_1(df, region, label):
    """Raw detection counts per sensor — 3-panel regional map."""
    sub = crop(df, region)
    fig = plt.figure(figsize=(31, 10), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, top=0.87)

    sensors = [
        {"col": "n_detect_sum", "title": "A.  VIIRS — Nighttime Vessel Lights",
         "cmap": "YlOrRd", "label": "Light detections"},
        {"col": "n_detect_dark_fishing", "title": "B.  SAR — Radar Dark Fishing",
         "cmap": "YlGn", "label": "Dark fishing detections"},
        {"col": "s2_detect_dark_vessel", "title": "C.  Sentinel-2 — Optical Dark Vessels",
         "cmap": "PuBu", "label": "Dark vessel detections"},
    ]

    for i, s in enumerate(sensors):
        ax = _dark_ax(fig, 1, 3, i + 1, region, s["title"])
        mask = sub[s["col"]].notna() & (sub[s["col"]] > 0)
        sv = sub.loc[mask]
        if len(sv) == 0:
            ax.text(0.5, 0.5, "No detections", transform=ax.transAxes,
                    ha="center", color=MAP_TEXT, fontsize=53)
            continue
        vals = sv[s["col"]].values
        vmax = max(np.percentile(vals, 97), 1)
        sc = ax.scatter(sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s",
                       linewidths=0, cmap=s["cmap"], vmin=0, vmax=vmax,
                       transform=ccrs.PlateCarree(), rasterized=True)
        _dark_cbar(fig, sc, ax, s["label"])
        ax.text(0.97, 0.97, f"{len(sv):,} cells with detections",
                transform=ax.transAxes, fontsize=39, color=MAP_TEXT,
                alpha=0.8, ha="right", va="top")

    fig.suptitle(f"What Each Satellite Detects — {region['name']}, {label}",
                fontsize=53, fontweight="bold", color="white", y=0.96)

    out = FIG_DIR / f"s2r_fig1_satellite_detections_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# ===================================================================
# FIGURE 2r.2: Observation Coverage (same as V1)
# ===================================================================
def fig_2r_2(df, region, label):
    """Sensor coverage maps — 3-panel regional."""
    sub = crop(df, region)
    fig = plt.figure(figsize=(31, 10), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, top=0.87)

    sensors = [
        {"col": "cvg_sum", "title": "A.  VIIRS — Cloud-Free Overpasses",
         "cmap": "YlOrBr", "label": "Overpasses per cell"},
        {"col": "n_scenes", "title": "B.  SAR — Scene Acquisitions",
         "cmap": "Greens", "label": "Scenes per cell"},
        {"col": "s2_effective_cov", "title": "C.  Sentinel-2 — Effective Coverage",
         "cmap": "Blues", "label": "Coverage index"},
    ]

    for i, s in enumerate(sensors):
        ax = _dark_ax(fig, 1, 3, i + 1, region, s["title"])
        mask = sub[s["col"]].notna() & (sub[s["col"]] > 0)
        sv = sub.loc[mask]
        if len(sv) == 0:
            ax.text(0.5, 0.5, "No coverage", transform=ax.transAxes,
                    ha="center", color=MAP_TEXT, fontsize=53)
            continue
        vals = sv[s["col"]].values
        vmax = max(np.percentile(vals, 98), 1)
        sc = ax.scatter(sv["lon_c"], sv["lat_c"], c=vals, s=3, marker="s",
                       linewidths=0, cmap=s["cmap"], vmin=0, vmax=vmax,
                       transform=ccrs.PlateCarree(), rasterized=True)
        _dark_cbar(fig, sc, ax, s["label"])
        covered = mask.sum()
        med_val = np.median(vals)
        ax.text(0.97, 0.97, f"{covered:,} cells observed\nMedian: {med_val:.1f}",
                transform=ax.transAxes, fontsize=39, color=MAP_TEXT,
                alpha=0.8, ha="right", va="top", linespacing=1.3)

    fig.suptitle(f"The Observation Problem — {region['name']}, {label}",
                fontsize=53, fontweight="bold", color="white", y=0.96)
    fig.text(0.5, 0.01, "Dark areas = unobserved (missing data, NOT zero activity).",
             ha="center", fontsize=43, color=MAP_TEXT, style="italic")

    out = FIG_DIR / f"s2r_fig2_observation_coverage_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# ===================================================================
# FIGURE 2r.3: Bayesian Smoothing (now 3 sensors)
# ===================================================================
def fig_2r_3(df, label):
    """Shrinkage illustration for all 3 sensors."""
    fig, axes = plt.subplots(1, 3, figsize=(28, 8))

    sensors = [
        {"det": "n_detect_dark_fishing", "cov": "n_scenes", "name": "SAR", "color": "#2ecc71"},
        {"det": "n_detect_sum", "cov": "cvg_sum", "name": "VIIRS", "color": "#e67e22"},
        {"det": "s2_detect_dark_vessel", "cov": "s2_effective_cov", "name": "S2", "color": "#3498db"},
    ]
    rng = np.random.RandomState(42)

    for ax, s in zip(axes, sensors):
        mask = df[s["cov"]].notna() & (df[s["cov"]] > 0)
        sub = df.loc[mask, [s["det"], s["cov"]]].copy()
        sub[s["det"]] = sub[s["det"]].fillna(0)
        raw = sub[s["det"]] / sub[s["cov"]]
        smooth = (sub[s["det"]] + 1) / (sub[s["cov"]] + 1)
        cov = sub[s["cov"]]

        n_plot = min(len(sub), 60_000)
        idx = rng.choice(len(sub), n_plot, replace=False)

        sc = ax.scatter(raw.values[idx], smooth.values[idx], c=cov.values[idx],
                       s=1.5, alpha=0.4, cmap="viridis",
                       norm=mcolors.LogNorm(vmin=1, vmax=max(cov.quantile(0.99), 2)),
                       rasterized=True)
        lim = min(max(raw.quantile(0.998), 0.5), 3.0)
        ax.plot([0, lim], [0, lim], "--", color="grey", linewidth=1.2, alpha=0.7)
        ax.axhline(1.0, color="red", linewidth=0.8, alpha=0.5, linestyle=":")

        cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
        cbar.set_label(f"{s['name']} coverage", fontsize=39)
        ax.set_xlabel("Raw rate", fontsize=43)
        ax.set_ylabel("Smoothed rate" if ax == axes[0] else "", fontsize=43)
        med = cov.median()
        ax.set_title(f"{s['name']} (median {med:.0f} obs/month, w={[W_SAR, W_VIIRS, W_S2][sensors.index(s)]})",
                     fontsize=43, fontweight="bold")
        ax.set_xlim(-0.05, lim)
        ax.set_ylim(-0.05, min(smooth.quantile(0.998), 1.5))

    fig.suptitle(f"Bayesian Smoothing: Beta(1,1) Shrinkage by Sensor — {label}",
                fontsize=53, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = FIG_DIR / f"s2r_fig3_bayesian_smoothing_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# ===================================================================
# FIGURE 2r.4: Residualization — shipping lane removal (V2 key step)
# ===================================================================
def fig_2r_4(df, region, label):
    """
    V2-specific: shows how residualization removes shipping lane contamination
    from ALL three sensors, not just S2.

    2x3 grid: top row = raw log-rates, bottom row = after residualization (z-scored).
    """
    sub = crop(df, region)
    fig = plt.figure(figsize=(31, 20), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, hspace=0.15, top=0.92)

    # Raw rates (before residualization) — use existing V1 columns
    raw_cols = [
        ("dfi_sar_z", "A.  SAR raw z-score (V1)"),
        ("dfi_viirs_z", "B.  VIIRS raw z-score (V1)"),
        ("uvp_s2_intensity", "C.  S2 raw intensity"),
    ]
    # V2 residualized z-scores
    v2_cols = [
        ("v2_z_sar", "D.  SAR residualized z-score (V2)"),
        ("v2_z_viirs", "E.  VIIRS residualized z-score (V2)"),
        ("v2_z_s2", "F.  S2 residualized z-score (V2)"),
    ]

    for row, cols in enumerate([raw_cols, v2_cols]):
        for col_i, (colname, title) in enumerate(cols):
            ax = _dark_ax(fig, 2, 3, row * 3 + col_i + 1, region, title)
            mask = sub[colname].notna()
            sv = sub.loc[mask]
            if len(sv) == 0:
                continue
            vals = sv[colname].values
            vlim = np.percentile(np.abs(vals[np.isfinite(vals)]), 98)
            if vlim < 0.01:
                vlim = 1.0
            sc = ax.scatter(sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s",
                           linewidths=0, cmap="RdYlBu_r", vmin=-vlim, vmax=vlim,
                           transform=ccrs.PlateCarree(), rasterized=True)
            _dark_cbar(fig, sc, ax, "z-score")
            ax.text(0.97, 0.97, f"{len(sv):,} cells",
                    transform=ax.transAxes, fontsize=39, color=MAP_TEXT,
                    ha="right", va="top")

    fig.suptitle(f"V2 Residualization: Removing Shipping Lane Contamination — {region['name']}, {label}",
                fontsize=53, fontweight="bold", color="white", y=0.97)
    fig.text(0.5, 0.005,
             r"V2: $z_i = \mathrm{zscore}\left(\mathrm{resid}\left[\ln\lambda_i "
             r"\sim \ln(\mathrm{commercial}+1) + \ln(\mathrm{nonfishing}+1) + "
             r"\mathrm{shore\ dummies}\right]\right)$",
             ha="center", fontsize=43, color=MAP_TEXT)

    out = FIG_DIR / f"s2r_fig4_residualization_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# ===================================================================
# FIGURE 2r.5: Per-sensor z-scores (after residualization)
# ===================================================================
def fig_2r_5(df, region, label):
    """3-panel map of residualized z-scores per sensor."""
    sub = crop(df, region)
    fig = plt.figure(figsize=(31, 10), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, top=0.87)

    sensors = [
        ("v2_z_sar", f"A.  SAR z-score (w = {W_SAR})", "RdYlBu_r"),
        ("v2_z_viirs", f"B.  VIIRS z-score (w = {W_VIIRS})", "RdYlBu_r"),
        ("v2_z_s2", f"C.  S2 z-score (w = {W_S2})", "RdYlBu_r"),
    ]

    for i, (col, title, cmap) in enumerate(sensors):
        ax = _dark_ax(fig, 1, 3, i + 1, region, title)
        mask = sub[col].notna()
        sv = sub.loc[mask]
        if len(sv) == 0:
            continue
        vals = sv[col].values
        vlim = np.percentile(np.abs(vals[np.isfinite(vals)]), 98)
        sc = ax.scatter(sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s",
                       linewidths=0, cmap=cmap, vmin=-vlim, vmax=vlim,
                       transform=ccrs.PlateCarree(), rasterized=True)
        _dark_cbar(fig, sc, ax, "z-score (residualized)")
        ax.text(0.97, 0.97, f"{len(sv):,} cells",
                transform=ax.transAxes, fontsize=39, color=MAP_TEXT,
                ha="right", va="top")

    fig.suptitle(f"V2 Per-Sensor z-Scores After Residualization — {region['name']}, {label}",
                fontsize=53, fontweight="bold", color="white", y=0.96)

    out = FIG_DIR / f"s2r_fig5_sensor_zscores_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# ===================================================================
# FIGURE 2r.6: Fixed-weight combination
# ===================================================================
def fig_2r_6(df, region, label):
    """
    Shows the combination step: per-sensor z → weighted average = DFI v2.

    Panel A: V1 DFI (SAR + VIIRS, exposure-weighted)
    Panel B: V2 DFI (SAR + VIIRS + S2, fixed-weight, residualized)
    Panel C: Difference (V2 - V1), highlighting where S2 adds information
    """
    sub = crop(df, region)
    fig = plt.figure(figsize=(31, 10), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, top=0.87)

    # Panel A: V1
    ax1 = _dark_ax(fig, 1, 3, 1, region, "A.  V1 DFI (SAR + VIIRS, exposure-weighted)")
    mask = sub["dfi_combined"].notna()
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["dfi_combined"].values
        vlim = np.percentile(np.abs(vals), 98)
        sc = ax1.scatter(sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s",
                        linewidths=0, cmap="RdYlBu_r", vmin=-vlim, vmax=vlim,
                        transform=ccrs.PlateCarree(), rasterized=True)
        _dark_cbar(fig, sc, ax1, "V1 DFI")

    # Panel B: V2
    ax2 = _dark_ax(fig, 1, 3, 2, region,
                   f"B.  V2 DFI (SAR {W_SAR} + VIIRS {W_VIIRS} + S2 {W_S2}, residualized)")
    mask2 = sub["v2_dfi"].notna()
    sv2 = sub.loc[mask2]
    if len(sv2) > 0:
        vals2 = sv2["v2_dfi"].values
        vlim2 = np.percentile(np.abs(vals2), 98)
        sc2 = ax2.scatter(sv2["lon_c"], sv2["lat_c"], c=vals2, s=4, marker="s",
                         linewidths=0, cmap="RdYlBu_r", vmin=-vlim2, vmax=vlim2,
                         transform=ccrs.PlateCarree(), rasterized=True)
        _dark_cbar(fig, sc2, ax2, "V2 DFI")

    # Panel C: Difference
    ax3 = _dark_ax(fig, 1, 3, 3, region, "C.  Difference (V2 - V1)")
    both = sub["dfi_combined"].notna() & sub["v2_dfi"].notna()
    sv3 = sub.loc[both].copy()
    if len(sv3) > 0:
        diff = sv3["v2_dfi"].values - sv3["dfi_combined"].values
        dlim = np.percentile(np.abs(diff), 98)
        sc3 = ax3.scatter(sv3["lon_c"], sv3["lat_c"], c=diff, s=4, marker="s",
                         linewidths=0, cmap="PiYG",
                         norm=mcolors.TwoSlopeNorm(vmin=-dlim, vcenter=0, vmax=dlim),
                         transform=ccrs.PlateCarree(), rasterized=True)
        _dark_cbar(fig, sc3, ax3, "V2 - V1")
        ax3.text(0.03, 0.04, f"r = {np.corrcoef(sv3['dfi_combined'], sv3['v2_dfi'])[0,1]:.3f}",
                transform=ax3.transAxes, fontsize=43, color="white",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG, alpha=0.7))

    fig.suptitle(f"V1 vs V2 DFI — {region['name']}, {label}",
                fontsize=53, fontweight="bold", color="white", y=0.96)
    fig.text(0.5, 0.005,
             r"V2: $\mathrm{DFI} = (0.5 \cdot z_{\mathrm{SAR}} + 0.3 \cdot z_{\mathrm{VIIRS}}"
             r" + 0.2 \cdot z_{\mathrm{S2}}) / w_{\mathrm{total}}$"
             r"  |  All z-scores residualized against shipping + shore",
             ha="center", fontsize=43, color=MAP_TEXT)

    out = FIG_DIR / f"s2r_fig6_v1_vs_v2_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# ===================================================================
# FIGURE 2r.7: Global DFI v2 (hero map)
# ===================================================================
def fig_2r_7(df, label):
    """Global Robinson projection showing DFI v2."""
    fig = plt.figure(figsize=(31, 15), facecolor=MAP_BG)

    ax = fig.add_subplot(111, projection=ccrs.Robinson())
    ax.set_global()
    ax.set_facecolor(MAP_BG)
    ax.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color=MAP_COAST)
    ax.set_extent([-180, 180, -50, LAT_MAX], crs=ccrs.PlateCarree())
    ax.set_title(f"Global Dark Fishing Intensity (V2) — {label}",
                 fontsize=53, fontweight="bold", color="white", pad=15)

    mask = (df["v2_dfi"].notna() & (df["v2_dfi"] > 0) & (df["cell_ll_lat"] >= -50))
    sub = df.loc[mask]
    vals = sub["v2_dfi"].values

    sc = ax.scatter(sub["lon_c"], sub["lat_c"], c=vals, s=0.08, marker="s",
                   linewidths=0, cmap="magma", vmin=0, vmax=4.0,
                   transform=ccrs.PlateCarree(), rasterized=True)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.45, pad=0.02, aspect=30, extend="both")
    cbar.set_label("DFI v2 (z-score)", fontsize=48, color=MAP_TEXT)
    cbar.ax.tick_params(colors=MAP_TEXT, labelsize=43)
    cbar.outline.set_edgecolor(MAP_COAST)

    hotspots = [
        (0, 5, "Gulf of Guinea"), (112, 12, "South China Sea"),
        (58, 18, "Arabian Sea"), (-78, -8, "South America"),
        (120, -4, "Maritime SE Asia"),
    ]
    for lon, lat, name in hotspots:
        ax.text(lon, lat, name, transform=ccrs.PlateCarree(),
                fontsize=39, fontweight="bold", color="white", alpha=0.85,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=MAP_BG,
                          alpha=0.6, edgecolor="white", linewidth=0.5))

    all_dfi = df["v2_dfi"].notna()
    n_cells = all_dfi.sum()
    n_eezs = df.loc[all_dfi & df["eez_name"].notna(), "eez_name"].nunique()
    n3 = (df["v2_n_sensors"] == 3).sum()
    fig.text(0.5, 0.02,
             f"{n_cells:,} ocean cells  |  {n_eezs} EEZs  |  "
             f"{n3:,} cells with all 3 sensors  |  "
             f"SAR ({W_SAR}) + VIIRS ({W_VIIRS}) + S2 ({W_S2}), residualized z-score",
             ha="center", fontsize=43, color=MAP_TEXT, alpha=0.8)

    out = FIG_DIR / f"s2r_fig7_global_dfi_v2_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# ===================================================================
# Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description="Section 2 Redux — V2 DFI figures")
    parser.add_argument("--month", type=str, default="202201")
    parser.add_argument("--min-distance", type=float, default=10.0)
    args = parser.parse_args()

    yyyymm = args.month
    year, month = int(yyyymm[:4]), int(yyyymm[4:6])
    label = f"{year}-{month:02d}"

    log.info("=" * 60)
    log.info("SECTION 2 REDUX — V2 INDEX CONSTRUCTION FIGURES")
    log.info("Month: %s", label)
    log.info("=" * 60)

    df = load_month(yyyymm, min_dist_km=args.min_distance)
    region = WEST_AFRICA

    figures = [
        ("2r.1  Satellite Detections",    lambda: fig_2r_1(df, region, label)),
        ("2r.2  Observation Coverage",     lambda: fig_2r_2(df, region, label)),
        ("2r.3  Bayesian Smoothing",       lambda: fig_2r_3(df, label)),
        ("2r.4  Residualization",          lambda: fig_2r_4(df, region, label)),
        ("2r.5  Per-sensor z-scores",      lambda: fig_2r_5(df, region, label)),
        ("2r.6  V1 vs V2 DFI",            lambda: fig_2r_6(df, region, label)),
        ("2r.7  Global DFI v2 (hero)",     lambda: fig_2r_7(df, label)),
    ]

    results = {}
    for name, func in figures:
        log.info("--- Generating Fig %s ---", name)
        try:
            path = func()
            results[name] = str(path)
        except Exception as e:
            log.error("    FAILED: %s", e, exc_info=True)
            results[name] = f"FAILED: {e}"

    log.info("=" * 60)
    log.info("SUMMARY")
    for name, result in results.items():
        status = "OK" if "FAILED" not in str(result) else "FAILED"
        log.info("  [%s] %s", status, name)
    log.info("Figures saved to %s", FIG_DIR)


if __name__ == "__main__":
    main()
