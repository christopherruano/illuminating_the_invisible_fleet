#!/usr/bin/env python3
"""
make_section2_figures.py
========================
Section 2 figures for thesis presentation: How three satellite systems
combine into two complementary dark fishing indices (DFI and UVP).

Figures generated:
  2.1  What Each Satellite Detects — raw detections per sensor (regional)
  2.2  The Observation Problem — sensor coverage maps (regional)
  2.3  Bayesian Smoothing — before/after shrinkage illustration
  2.4  Building the DFI — per-sensor z-scores → weighted combination
  2.5  Building the UVP — raw S2 → OLS residualized (shipping removed)
  2.6  Two Indices, Two Questions — DFI vs UVP independence
  2.7  Global Dark Fishing Intensity — hero composite map

Usage:
    python3 make_section2_figures.py                  # default: Jan 2022
    python3 make_section2_figures.py --month 202307   # specific month
"""

from __future__ import annotations

import argparse
import logging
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

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "cell_indices_month"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
# Satellite-style dark background for spatial maps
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

# ── Regions ────────────────────────────────────────────────────────────────
WEST_AFRICA = {"lon": (-25, 15), "lat": (-12, 15), "name": "Gulf of Guinea"}
SE_ASIA     = {"lon": (95, 135), "lat": (-12, 22), "name": "Southeast Asia"}
MALACCA     = {"lon": (96, 108), "lat": (-4, 10), "name": "Malacca Strait"}
LAT_MIN, LAT_MAX = -60, 75

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Data loading ───────────────────────────────────────────────────────────
def load_month(yyyymm: str, min_dist_km: float = 10.0) -> pd.DataFrame:
    """Load a single cell_indices month, crop to sensible bounds."""
    path = INDEX_DIR / f"cell_indices_{yyyymm}.parquet"
    if not path.exists():
        sys.exit(f"Not found: {path}")
    df = pd.read_parquet(path)
    df = df[(df["cell_ll_lat"] >= LAT_MIN) & (df["cell_ll_lat"] <= LAT_MAX)].copy()
    if min_dist_km > 0 and "distance_to_shore_km" in df.columns:
        df = df[
            df["distance_to_shore_km"].isna()
            | (df["distance_to_shore_km"] >= min_dist_km)
        ].copy()
    df["lat_c"] = df["cell_ll_lat"] + 0.05
    df["lon_c"] = df["cell_ll_lon"] + 0.05
    log.info("Loaded %s: %s cells", yyyymm, f"{len(df):,}")
    return df


def crop(df: pd.DataFrame, region: dict) -> pd.DataFrame:
    """Crop dataframe to a geographic bounding box."""
    lo, la = region["lon"], region["lat"]
    return df[
        (df["cell_ll_lon"] >= lo[0]) & (df["cell_ll_lon"] <= lo[1])
        & (df["cell_ll_lat"] >= la[0]) & (df["cell_ll_lat"] <= la[1])
    ].copy()


# ── Dark-background map helpers ───────────────────────────────────────────
def _dark_ax(fig, nrows, ncols, idx, region, title=""):
    """Cartopy regional axes with dark satellite-style background."""
    ax = fig.add_subplot(nrows, ncols, idx, projection=ccrs.PlateCarree())
    ax.set_extent([*region["lon"], *region["lat"]], crs=ccrs.PlateCarree())
    ax.set_facecolor(MAP_BG)
    ax.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color=MAP_COAST)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, color=MAP_COAST, linestyle=":")
    if title:
        ax.set_title(title, fontsize=47, fontweight="bold", color=MAP_TEXT, pad=10)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="#333333", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {"size": 11, "color": MAP_COAST}
    gl.ylabel_style = {"size": 11, "color": MAP_COAST}
    return ax


def _dark_robinson(fig, pos, title=""):
    """Global Robinson projection with dark background."""
    ax = fig.add_subplot(pos, projection=ccrs.Robinson())
    ax.set_global()
    ax.set_facecolor(MAP_BG)
    ax.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color=MAP_COAST)
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    if title:
        ax.set_title(title, fontsize=51, fontweight="bold", color="white", pad=15)
    return ax


def _dark_cbar(fig, sc, ax, label="", shrink=0.7):
    """Colorbar styled for dark backgrounds."""
    cbar = fig.colorbar(sc, ax=ax, shrink=shrink, pad=0.02, aspect=25)
    cbar.set_label(label, fontsize=37, color=MAP_TEXT)
    cbar.ax.tick_params(colors=MAP_TEXT, labelsize=37)
    cbar.outline.set_edgecolor(MAP_COAST)
    return cbar


# =====================================================================
# FIGURE 2.1: What Each Satellite Detects
# =====================================================================
def fig_2_1(df, region, label):
    """
    FIGURE 2.1: What Each Satellite Detects
    ========================================
    Three panels showing raw dark-vessel detection COUNTS per 0.1-degree
    cell for a single month in one region.

    Panel A — VIIRS (nighttime): n_detect_sum
      Vessels that use bright lights to attract fish at night.
      Near-daily global coverage; best for squid jiggers and purse seiners.

    Panel B — SAR (radar): n_detect_dark_fishing
      Synthetic Aperture Radar detects metallic vessel hulls.
      Day/night, cloud-penetrating. Sparse revisit (~2-6 scenes/month).
      "dark fishing" = GFW-flagged as likely fishing + no AIS match.

    Panel C — Sentinel-2 (optical): s2_detect_dark_vessel
      High-resolution daytime imagery. Cloud-dependent coverage.
      "dark vessel" = detected vessel without AIS match.

    PURPOSE: Ground the audience in what the satellites physically measure.
    No statistical processing yet — just raw counts.
    """
    sub = crop(df, region)

    fig = plt.figure(figsize=(30, 10.5), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, top=0.87)

    sensors = [
        {
            "col": "n_detect_sum",
            "title": "A.  VIIRS — Nighttime Vessel Lights",
            "sub": ("Near-infrared sensor detects boats using lights to attract catch\n"
                    "Coverage: ~daily global  |  Best for: squid jiggers, purse seiners"),
            "cmap": "YlOrRd",
            "label": "Light detections",
        },
        {
            "col": "n_detect_dark_fishing",
            "title": "B.  SAR — Radar Dark Fishing",
            "sub": ("Synthetic aperture radar detects vessel hulls in any conditions\n"
                    "Coverage: 2\u20136 passes/month  |  Best for: all vessel types"),
            "cmap": "YlGn",
            "label": "Dark fishing detections",
        },
        {
            "col": "s2_detect_dark_vessel",
            "title": "C.  Sentinel-2 — Optical Dark Vessels",
            "sub": ("High-resolution optical imagery identifies untracked vessels\n"
                    "Coverage: ~5-day revisit, cloud-dependent  |  Best for: ID & verification"),
            "cmap": "PuBu",
            "label": "Dark vessel detections",
        },
    ]

    for i, s in enumerate(sensors):
        ax = _dark_ax(fig, 1, 3, i + 1, region, s["title"])

        mask = sub[s["col"]].notna() & (sub[s["col"]] > 0)
        sv = sub.loc[mask]

        if len(sv) == 0:
            ax.text(
                0.5, 0.5, "No detections this month",
                transform=ax.transAxes, ha="center", color=MAP_TEXT, fontsize=51,
            )
            continue

        vals = sv[s["col"]].values
        vmax = max(np.percentile(vals, 97), 1)

        sc = ax.scatter(
            sv["lon_c"], sv["lat_c"],
            c=vals, s=4, marker="s", linewidths=0,
            cmap=s["cmap"], vmin=0, vmax=vmax,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax, s["label"])

        # Subtitle box
        ax.text(
            0.03, 0.04, s["sub"],
            transform=ax.transAxes, fontsize=35, color=MAP_TEXT,
            alpha=0.8, style="italic", va="bottom", linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

        # Cell count
        ax.text(
            0.97, 0.97, f"{len(sv):,} cells with detections",
            transform=ax.transAxes, fontsize=37, color=MAP_TEXT,
            alpha=0.8, ha="right", va="top",
        )

    fig.suptitle(
        f"What Each Satellite Detects \u2014 {region['name']}, {label}",
        fontsize=51, fontweight="bold", color="white", y=0.96,
    )

    out = FIG_DIR / f"s2_fig1_satellite_detections_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# FIGURE 2.2: The Observation Problem
# =====================================================================
def fig_2_2(df, region, label):
    """
    FIGURE 2.2: The Observation Problem
    ====================================
    Three panels showing sensor COVERAGE per cell — how many times each
    sensor observed a given 0.1-degree cell in this month.

    Panel A — VIIRS: cvg_sum (cloud-free overpasses)
    Panel B — SAR: n_scenes (radar acquisitions)
    Panel C — S2: s2_effective_cov (cloud-adjusted effective coverage)

    KEY INSIGHT — the three-state data model:
      1. Detection > 0 → dark activity confirmed
      2. Detection = 0, coverage > 0 → observed true zero (informative)
      3. No coverage at all → unobserved (missing, NOT zero)

    Sensors have wildly different coverage densities:
      VIIRS: ~20-60 overpasses/month (near-global)
      SAR: ~2-6 scenes/month (sparse, orbital tracks visible)
      S2: ~1-5 effective (patchy, cloud-limited)

    PURPOSE: Explain why raw counts can't be compared directly across
    sensors and why Bayesian smoothing is necessary.
    """
    sub = crop(df, region)

    fig = plt.figure(figsize=(30, 10.5), facecolor=MAP_BG)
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
            ax.text(
                0.5, 0.5, "No coverage", transform=ax.transAxes,
                ha="center", color=MAP_TEXT, fontsize=51,
            )
            continue

        vals = sv[s["col"]].values
        vmax = max(np.percentile(vals, 98), 1)

        sc = ax.scatter(
            sv["lon_c"], sv["lat_c"],
            c=vals, s=3, marker="s", linewidths=0,
            cmap=s["cmap"], vmin=0, vmax=vmax,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax, s["label"])

        # Coverage stats annotation
        total_cells = ((sub[s["col"]].notna()) | (sub[s["col"]].isna())).sum()
        covered = mask.sum()
        med_val = np.median(vals)
        ax.text(
            0.97, 0.97,
            f"{covered:,} cells observed\nMedian: {med_val:.1f}",
            transform=ax.transAxes, fontsize=37, color=MAP_TEXT,
            alpha=0.8, ha="right", va="top", linespacing=1.3,
        )

    fig.suptitle(
        f"The Observation Problem: Not All Cells Are Observed \u2014 {region['name']}, {label}",
        fontsize=51, fontweight="bold", color="white", y=0.96,
    )

    # Bottom annotation
    fig.text(
        0.5, 0.01,
        "Dark areas = unobserved (missing data, NOT zero activity).  "
        "This motivates the three-state data model and Bayesian smoothing.",
        ha="center", fontsize=42, color=MAP_TEXT, style="italic",
    )

    out = FIG_DIR / f"s2_fig2_observation_coverage_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# FIGURE 2.3: Bayesian Smoothing
# =====================================================================
def fig_2_3(df, label):
    """
    FIGURE 2.3: Bayesian Smoothing — Shrinkage Toward the Prior
    =============================================================
    Shows how Beta(1,1) add-one smoothing regularizes noisy raw rates,
    especially for cells with low observation counts.

    Math:
      Raw rate:      lambda_raw    = detections / coverage
      Smoothed rate: lambda_smooth = (detections + 1) / (coverage + 1)

    When coverage is low (1-2 scenes), smoothing pulls the rate toward 1.0.
    When coverage is high (50+ overpasses), smoothing is negligible.

    Panel A — SAR (sparse, ~3 scenes/month): dramatic shrinkage
      Low-coverage cells cluster near the prior; high-coverage cells
      lie close to the 45-degree line (smoothing ≈ no-op).

    Panel B — VIIRS (dense, ~30 overpasses/month): minimal shrinkage
      Nearly all cells near 45-degree line — dense coverage means
      the data overwhelms the prior.

    PURPOSE: Justify the smoothing step. SAR needs it (sparse coverage);
    VIIRS barely affected (dense coverage). Both get the same treatment
    for methodological consistency.
    """
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))

    # ---- Panel A: SAR scatter (raw vs smoothed rate) ----
    ax = axes[0]
    det_col, cov_col = "n_detect_dark_fishing", "n_scenes"
    mask = df[cov_col].notna() & (df[cov_col] > 0)
    sub_sar = df.loc[mask, [det_col, cov_col]].copy()
    sub_sar[det_col] = sub_sar[det_col].fillna(0)

    raw_sar = sub_sar[det_col] / sub_sar[cov_col]
    smooth_sar = (sub_sar[det_col] + 1) / (sub_sar[cov_col] + 1)
    cov_sar = sub_sar[cov_col]

    rng = np.random.RandomState(42)
    n_plot = min(len(sub_sar), 80_000)
    idx = rng.choice(len(sub_sar), n_plot, replace=False)

    sc = ax.scatter(
        raw_sar.values[idx], smooth_sar.values[idx],
        c=cov_sar.values[idx], s=1.5, alpha=0.5,
        cmap="viridis",
        norm=mcolors.LogNorm(vmin=1, vmax=max(cov_sar.quantile(0.99), 2)),
        rasterized=True,
    )

    lim_upper = min(max(raw_sar.quantile(0.998), 0.5), 3.0)
    ax.plot([0, lim_upper], [0, lim_upper], "--", color="grey",
            linewidth=1.2, alpha=0.7, label="No smoothing")
    ax.axhline(1.0, color="red", linewidth=0.8, alpha=0.5,
               linestyle=":", label="Prior rate = 1.0")

    cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label("SAR scenes (coverage)", fontsize=42)
    ax.set_xlabel("Raw detections per coverage unit", fontsize=42)
    ax.set_ylabel("Smoothed detections per coverage unit", fontsize=42)
    med_sar = cov_sar.median()
    ax.set_title(f"A.  SAR: raw vs smoothed (median {med_sar:.0f} scenes/month)",
                 fontsize=47, fontweight="bold")
    ax.legend(fontsize=37, loc="upper left", framealpha=0.9)
    ax.set_xlim(0, lim_upper)
    ax.set_ylim(0, min(smooth_sar.quantile(0.998), 1.5))
    ax.annotate(
        "Low-coverage cells\nshrink toward prior",
        xy=(0.15, 0.75), fontsize=37, color="red", alpha=0.8,
        xycoords="axes fraction", ha="center",
        arrowprops=dict(arrowstyle="->", color="red", alpha=0.5),
        xytext=(0.35, 0.60),
    )

    # ---- Panel B: Shrinkage (Δ = smoothed - raw) vs coverage, all 3 sensors ----
    ax2 = axes[1]

    # SAR shrinkage
    shrink_sar = np.abs(smooth_sar.values - raw_sar.values)

    # VIIRS shrinkage
    det_v, cov_v = "n_detect_sum", "cvg_sum"
    mask_v = df[cov_v].notna() & (df[cov_v] > 0)
    sub_viirs = df.loc[mask_v, [det_v, cov_v]].copy()
    sub_viirs[det_v] = sub_viirs[det_v].fillna(0)
    raw_viirs = sub_viirs[det_v] / sub_viirs[cov_v]
    smooth_viirs = (sub_viirs[det_v] + 1) / (sub_viirs[cov_v] + 1)
    cov_viirs_vals = sub_viirs[cov_v].values
    shrink_viirs = np.abs(smooth_viirs.values - raw_viirs.values)

    # S2 shrinkage
    det_s2, cov_s2 = "s2_detect_dark_vessel", "s2_effective_cov"
    mask_s2 = df[cov_s2].notna() & (df[cov_s2] > 0)
    sub_s2 = df.loc[mask_s2, [det_s2, cov_s2]].copy()
    sub_s2[det_s2] = sub_s2[det_s2].fillna(0)
    raw_s2 = sub_s2[det_s2] / sub_s2[cov_s2]
    smooth_s2 = (sub_s2[det_s2] + 1) / (sub_s2[cov_s2] + 1)
    cov_s2_vals = sub_s2[cov_s2].values
    shrink_s2 = np.abs(smooth_s2.values - raw_s2.values)

    # Binned medians for cleaner display
    def _binned_median(cov, shrink, n_bins=30):
        log_cov = np.log10(np.maximum(cov, 1))
        bins = np.linspace(log_cov.min(), log_cov.max(), n_bins + 1)
        centers, medians, q25s, q75s = [], [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (log_cov >= lo) & (log_cov < hi)
            if m.sum() > 50:
                centers.append((lo + hi) / 2)
                medians.append(np.median(shrink[m]))
                q25s.append(np.percentile(shrink[m], 25))
                q75s.append(np.percentile(shrink[m], 75))
        return (np.array(centers), np.array(medians),
                np.array(q25s), np.array(q75s))

    cx_s, med_s, q25_s, q75_s = _binned_median(cov_sar.values, shrink_sar)
    cx_v, med_v, q25_v, q75_v = _binned_median(cov_viirs_vals, shrink_viirs)
    cx_s2, med_s2, q25_s2, q75_s2 = _binned_median(cov_s2_vals, shrink_s2)

    ax2.fill_between(cx_s, q25_s, q75_s, alpha=0.2, color="#2ecc71")
    ax2.plot(cx_s, med_s, "o-", color="#2ecc71", linewidth=2, markersize=5,
             label=f"SAR (median {med_sar:.0f} scenes)")

    if len(cx_s2) > 0:
        med_s2_cov = np.median(cov_s2_vals)
        ax2.fill_between(cx_s2, q25_s2, q75_s2, alpha=0.2, color="#3498db")
        ax2.plot(cx_s2, med_s2, "^-", color="#3498db", linewidth=2, markersize=5,
                 label=f"Sentinel-2 (median {med_s2_cov:.0f} overpasses)")

    ax2.fill_between(cx_v, q25_v, q75_v, alpha=0.2, color="#e67e22")
    ax2.plot(cx_v, med_v, "s-", color="#e67e22", linewidth=2, markersize=5,
             label=f"VIIRS (median {cov_viirs_vals.mean():.0f} overpasses)")

    ax2.set_xlabel("Coverage (log$_{10}$ scale)", fontsize=42)
    ax2.set_ylabel("Shrinkage  $|\\lambda_{\\mathrm{smooth}} - \\lambda_{\\mathrm{raw}}|$",
                   fontsize=42)
    ax2.set_title("B.  Shrinkage magnitude vs sensor coverage",
                  fontsize=47, fontweight="bold")
    ax2.legend(fontsize=37, loc="upper right", framealpha=0.9)
    ax2.set_yscale("log")
    ax2.set_ylim(bottom=1e-8)

    # Annotations
    ax2.annotate("SAR: sparse coverage\n= large smoothing adjustments",
                 xy=(0.3, 0.8), xycoords="axes fraction", fontsize=37,
                 color="#2ecc71", fontweight="bold", ha="center")
    ax2.annotate("VIIRS: dense coverage\n= negligible smoothing",
                 xy=(0.75, 0.2), xycoords="axes fraction", fontsize=37,
                 color="#e67e22", fontweight="bold", ha="center")

    fig.suptitle(
        f"Bayesian Smoothing: How Coverage Determines Estimation Precision -- {label}",
        fontsize=51, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    out = FIG_DIR / f"s2_fig3_bayesian_smoothing_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# FIGURE 2.4: Building the DFI
# =====================================================================
def fig_2_4(df, region, label):
    """
    FIGURE 2.4: Building the Dark Fishing Intensity (DFI)
    =====================================================
    Four panels showing the full DFI construction pipeline for one region.

    Panel A — SAR z-score map
      z_SAR = (log(lambda_SAR) - mu_SAR) / sigma_SAR
      Red = high dark fishing intensity, blue = low.
      Only ~10% of cells have SAR coverage in a given month.

    Panel B — VIIRS z-score map
      z_VIIRS = (log(lambda_VIIRS) - mu_VIIRS) / sigma_VIIRS
      Same diverging colormap. Much denser coverage than SAR.

    Panel C — Exposure weight ratio
      Where both sensors overlap, this shows which dominates:
      SAR weight = min(n_scenes, P95) / total_weight
      Green = SAR dominates, Purple = VIIRS dominates.
      In practice, VIIRS dominates most cells (higher coverage).

    Panel D — Combined DFI
      DFI = (w_SAR * z_SAR + w_VIIRS * z_VIIRS) / (w_SAR + w_VIIRS)
      The final index: exposure-weighted average of z-scores.
      Where only one sensor exists, DFI = that sensor's z-score.

    PURPOSE: Transparent construction — the audience sees every step.
    """
    sub = crop(df, region)

    fig = plt.figure(figsize=(25, 21), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, hspace=0.18, top=0.92)

    # Panel A: SAR z-score
    ax1 = _dark_ax(fig, 2, 2, 1, region,
                   r"A.  SAR z-score:  $z = (\ln\lambda - \mu) / \sigma$")
    mask = sub["dfi_sar_z"].notna()
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["dfi_sar_z"].values
        vlim = np.percentile(np.abs(vals), 98)
        sc = ax1.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=6, marker="s", linewidths=0,
            cmap="RdYlBu_r", vmin=-vlim, vmax=vlim,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax1, "z-score")
        ax1.text(0.97, 0.97, f"{len(sv):,} cells",
                 transform=ax1.transAxes, fontsize=37, color=MAP_TEXT,
                 ha="right", va="top")

    # Panel B: VIIRS z-score
    ax2 = _dark_ax(fig, 2, 2, 2, region,
                   r"B.  VIIRS z-score:  $z = (\ln\lambda - \mu) / \sigma$")
    mask = sub["dfi_viirs_z"].notna()
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["dfi_viirs_z"].values
        vlim = np.percentile(np.abs(vals), 98)
        sc = ax2.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=3, marker="s", linewidths=0,
            cmap="RdYlBu_r", vmin=-vlim, vmax=vlim,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax2, "z-score")
        ax2.text(0.97, 0.97, f"{len(sv):,} cells",
                 transform=ax2.transAxes, fontsize=37, color=MAP_TEXT,
                 ha="right", va="top")

    # Panel C: Exposure weight ratio (SAR share of total weight)
    ax3 = _dark_ax(fig, 2, 2, 3, region,
                   "C.  Sensor weight share (green = SAR, purple = VIIRS)")
    both = sub["dfi_sar_z"].notna() & sub["dfi_viirs_z"].notna()
    sv_both = sub.loc[both].copy()
    if len(sv_both) > 0:
        sar_exp = sv_both["n_scenes"].clip(
            upper=sv_both["n_scenes"].quantile(0.95))
        viirs_exp = sv_both["cvg_sum"].clip(
            upper=sv_both["cvg_sum"].quantile(0.95))
        total = sar_exp + viirs_exp
        sar_share = np.where(total > 0, sar_exp / total, 0.5)
        sc = ax3.scatter(
            sv_both["lon_c"], sv_both["lat_c"],
            c=sar_share, s=6, marker="s", linewidths=0,
            cmap="PiYG", vmin=0, vmax=1,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax3, "SAR weight share")
        ax3.text(
            0.97, 0.97, f"{len(sv_both):,} cells with both sensors",
            transform=ax3.transAxes, fontsize=37, color=MAP_TEXT,
            ha="right", va="top",
        )
    # Also show VIIRS-only cells in faint purple
    viirs_only = sub["dfi_viirs_z"].notna() & sub["dfi_sar_z"].isna()
    sv_vo = sub.loc[viirs_only]
    if len(sv_vo) > 0:
        ax3.scatter(
            sv_vo["lon_c"], sv_vo["lat_c"],
            c="#9b59b6", s=0.5, marker="s", linewidths=0, alpha=0.3,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        ax3.text(
            0.03, 0.04,
            f"Faint purple = VIIRS-only ({len(sv_vo):,} cells)",
            transform=ax3.transAxes, fontsize=35, color="#bb88dd",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

    # Panel D: Combined DFI
    ax4 = _dark_ax(fig, 2, 2, 4, region,
                   "D.  Combined DFI (exposure-weighted mean)")
    mask = sub["dfi_combined"].notna()
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["dfi_combined"].values
        vlim = np.percentile(np.abs(vals), 98)
        sc = ax4.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=3, marker="s", linewidths=0,
            cmap="RdYlBu_r", vmin=-vlim, vmax=vlim,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax4, "DFI (z-score)")
        ax4.text(0.97, 0.97, f"{len(sv):,} cells",
                 transform=ax4.transAxes, fontsize=37, color=MAP_TEXT,
                 ha="right", va="top")

    fig.suptitle(
        f"Building the Dark Fishing Intensity (DFI) \u2014 {region['name']}, {label}",
        fontsize=51, fontweight="bold", color="white", y=0.97,
    )

    # Math formula at bottom
    fig.text(
        0.5, 0.005,
        r"DFI $= \frac{w_{\mathrm{SAR}} \cdot z_{\mathrm{SAR}}"
        r" + w_{\mathrm{VIIRS}} \cdot z_{\mathrm{VIIRS}}}"
        r"{w_{\mathrm{SAR}} + w_{\mathrm{VIIRS}}}$"
        r"$\quad$ where $w_i = \min(\mathrm{exposure}_i,\, P_{95})$"
        r" and $z_i = \frac{\ln \lambda_i - \mu_i}{\sigma_i}$",
        ha="center", fontsize=42, color=MAP_TEXT,
    )

    out = FIG_DIR / f"s2_fig4_dfi_construction_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# FIGURE 2.5: Building the UVP
# =====================================================================
def fig_2_5(df, region, label):
    """
    FIGURE 2.5: Building the Untracked Vessel Presence (UVP)
    ========================================================
    Three panels showing the UVP residualization process.

    Panel A — Raw S2 dark vessel intensity (Bayesian-smoothed)
      lambda_S2 = (dark_vessels + 1) / (coverage + 1)
      Shows shipping lanes as bright streaks — these are legitimate
      commercial vessels that S2 detects but that lack AIS matches
      (e.g., because matching algorithms fail near dense traffic).

    Panel B — Commercial shipping density (the confounder)
      log(sd_commercial + 1) from AIS-based ship density rasters.
      Shows the same shipping lane pattern — this is what generates
      the false positives in Panel A.

    Panel C — UVP excess (OLS residual)
      Regress: log(lambda_S2) ~ intercept + log(sd_commercial + 1)
                                 + shore_distance_dummies
      UVP = residual = dark vessel presence AFTER controlling for
      legitimate shipping traffic and proximity to shore.
      Shipping lanes vanish; genuine IUU signal remains.

    PURPOSE: UVP asks "where are there more dark vessels than expected
    given the local shipping traffic?" This is fundamentally different
    from DFI, which measures absolute dark fishing intensity.
    """
    sub = crop(df, region)

    fig = plt.figure(figsize=(30, 10.5), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, top=0.87)

    # Panel A: Raw S2 intensity
    ax1 = _dark_ax(fig, 1, 3, 1, region,
                   "A.  Raw S2 dark vessel intensity")
    mask = sub["uvp_s2_intensity"].notna() & (sub["uvp_s2_intensity"] > 0)
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["uvp_s2_intensity"].values
        vmax = np.percentile(vals, 99)
        sc = ax1.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s", linewidths=0,
            cmap="YlOrRd",
            norm=mcolors.LogNorm(vmin=max(0.005, np.percentile(vals, 2)),
                                 vmax=max(vmax, 0.1)),
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax1, "Smoothed intensity")
        ax1.text(
            0.03, 0.04,
            "Shipping lanes visible as bright streaks\n"
            "= false positives for IUU detection",
            transform=ax1.transAxes, fontsize=37, color="#ffaa44",
            style="italic", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

    # Panel B: Commercial ship density
    ax2 = _dark_ax(fig, 1, 3, 2, region,
                   "B.  Commercial shipping density (confounder)")
    mask = sub["sd_commercial"].notna() & (sub["sd_commercial"] > 0)
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = np.log1p(sv["sd_commercial"].values)
        vmax = np.percentile(vals, 98)
        sc = ax2.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=3, marker="s", linewidths=0,
            cmap="Oranges", vmin=0, vmax=max(vmax, 0.5),
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax2, "log(ship density + 1)")
        ax2.text(
            0.03, 0.04,
            "AIS-derived shipping traffic density\n"
            "= what we control for in OLS",
            transform=ax2.transAxes, fontsize=37, color="#ffaa44",
            style="italic", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

    # Panel C: UVP excess (residual)
    ax3 = _dark_ax(fig, 1, 3, 3, region,
                   "C.  UVP excess (shipping + shore removed)")
    mask = sub["uvp_excess"].notna()
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["uvp_excess"].values
        vlim = np.percentile(np.abs(vals), 98)
        sc = ax3.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s", linewidths=0,
            cmap="RdBu_r",
            norm=mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim),
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc, ax3, "UVP excess (OLS residual)")
        ax3.text(
            0.03, 0.04,
            "Shipping lanes removed.\n"
            "Genuine dark fishing signal remains",
            transform=ax3.transAxes, fontsize=37, color="#44ff88",
            style="italic", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

    fig.suptitle(
        f"Building the UVP: Removing Shipping Lane Contamination"
        f" \u2014 {region['name']}, {label}",
        fontsize=51, fontweight="bold", color="white", y=0.96,
    )

    fig.text(
        0.5, 0.005,
        r"UVP $=$ residual from:  $\ln(\lambda_{S2})$"
        r" $\sim$ $\ln(\mathrm{ship\ density} + 1)$"
        r" $+$ distance-to-shore dummies",
        ha="center", fontsize=42, color=MAP_TEXT,
    )

    out = FIG_DIR / f"s2_fig5_uvp_construction_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# FIGURE 2.5b: S2 Residualization — Malacca (Appendix)
# =====================================================================
def fig_2_5b_malacca(df, label):
    """
    Appendix figure: Sentinel-2 residualization at the Malacca Strait.

    Panel A — Raw S2 dark vessel intensity (Bayesian-smoothed)
    Panel B — Commercial shipping density (the confounder)
    Panel C — Residualized S2 z-score (shipping + shore removed)

    This shows how OLS residualization removes shipping lane contamination
    from the S2 input before it enters the DFI.
    """
    from index_redux.v2_core import _residualize, _zscore, SHORE_MAP

    region = MALACCA
    sub = crop(df, region)

    # Compute residualized S2 z-score for the cropped data
    cov_s2 = sub["s2_effective_cov"].fillna(0).values.astype(float)
    det_s2 = sub["s2_detect_dark_vessel"].fillna(0).values.astype(float)
    has_s2 = cov_s2 > 0

    s2_rate = np.full(len(sub), np.nan)
    if has_s2.any():
        s2_rate[has_s2] = (det_s2[has_s2] + 1) / (cov_s2[has_s2] + 1)
    log_s2 = np.where(has_s2, np.log(s2_rate), np.nan)

    sd_c = sub["sd_commercial"].values.astype(float)
    sd_n = sub["sd_nonfishing"].values.astype(float)
    sc = sub["shore_band"].map(SHORE_MAP).fillna(0).values.astype(np.int8)

    z_s2 = _zscore(_residualize(log_s2, sd_c, sd_n, sc))
    sub = sub.copy()
    sub["z_s2_resid"] = z_s2

    fig = plt.figure(figsize=(30, 10.5), facecolor=MAP_BG)
    fig.subplots_adjust(wspace=0.05, top=0.87)

    # Panel A: Raw S2 intensity
    ax1 = _dark_ax(fig, 1, 3, 1, region,
                   "A.  Raw S2 dark vessel intensity")
    mask = sub["uvp_s2_intensity"].notna() & (sub["uvp_s2_intensity"] > 0)
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["uvp_s2_intensity"].values
        vmax = np.percentile(vals, 99)
        sc_plot = ax1.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s", linewidths=0,
            cmap="YlOrRd",
            norm=mcolors.LogNorm(vmin=max(0.005, np.percentile(vals, 2)),
                                 vmax=max(vmax, 0.1)),
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc_plot, ax1, "Smoothed intensity")
        ax1.text(
            0.03, 0.04,
            "Shipping lanes visible as bright streaks\n"
            "= non-fishing vessel contamination",
            transform=ax1.transAxes, fontsize=37, color="#ffaa44",
            style="italic", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

    # Panel B: Commercial ship density
    ax2 = _dark_ax(fig, 1, 3, 2, region,
                   "B.  Commercial shipping density (AIS-derived)")
    mask = sub["sd_commercial"].notna() & (sub["sd_commercial"] > 0)
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = np.log1p(sv["sd_commercial"].values)
        vmax = np.percentile(vals, 98)
        sc_plot = ax2.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=3, marker="s", linewidths=0,
            cmap="Oranges", vmin=0, vmax=max(vmax, 0.5),
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc_plot, ax2, "log(ship density + 1)")
        ax2.text(
            0.03, 0.04,
            "AIS-derived commercial shipping traffic\n"
            "= what OLS residualization controls for",
            transform=ax2.transAxes, fontsize=37, color="#ffaa44",
            style="italic", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

    # Panel C: Residualized S2 z-score
    ax3 = _dark_ax(fig, 1, 3, 3, region,
                   "C.  Residualized S2 z-score (shipping + shore controlled)")
    mask = sub["z_s2_resid"].notna()
    sv = sub.loc[mask]
    if len(sv) > 0:
        vals = sv["z_s2_resid"].values
        vlim = np.percentile(np.abs(vals[np.isfinite(vals)]), 98)
        sc_plot = ax3.scatter(
            sv["lon_c"], sv["lat_c"], c=vals, s=4, marker="s", linewidths=0,
            cmap="RdBu_r",
            norm=mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim),
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        _dark_cbar(fig, sc_plot, ax3, "S2 z-score (residualized)")
        ax3.text(
            0.03, 0.04,
            "Shipping lanes removed.\n"
            "Residualized S2 enters the DFI as one sensor input",
            transform=ax3.transAxes, fontsize=37, color="#44ff88",
            style="italic", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=MAP_BG,
                      alpha=0.7, edgecolor="none"),
        )

    fig.suptitle(
        f"Controlling for Shipping Lanes: S2 Residualization"
        f" \u2014 {region['name']}, {label}",
        fontsize=51, fontweight="bold", color="white", y=0.96,
    )

    fig.text(
        0.5, 0.005,
        r"$z_{S2}$ $=$ z-score of residual from:  $\ln(\lambda_{S2})$"
        r" $\sim$ $\ln(\mathrm{commercial\ density} + 1)$"
        r" $+$ $\ln(\mathrm{nonfishing\ density} + 1)$"
        r" $+$ distance-to-shore dummies",
        ha="center", fontsize=42, color=MAP_TEXT,
    )

    out = FIG_DIR / f"s2_fig5_s2_residualization_malacca_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# FIGURE 2.6: Two Indices, Two Questions
# =====================================================================
def fig_2_6(df, label):
    """
    FIGURE 2.6: Two Indices, Two Questions
    =======================================
    Shows that DFI and UVP are largely independent — they capture
    different dimensions of dark fishing.

    Panel A — Scatter: DFI vs UVP excess
      Low correlation demonstrates complementarity.
      DFI = "how intense is dark fishing here?" (SAR + VIIRS)
      UVP = "are there more dark vessels than shipping explains?" (S2)
      Different sensors, different questions.

    Panel B — Global map: which index dominates where
      Blue = DFI signal stronger (remote waters, radar hotspots)
      Red = UVP signal stronger (near shipping lanes, optical excess)
      Shows geographic complementarity of the two approaches.

    PURPOSE: Justify maintaining two indices. Different sensors yield
    different information. Collapsing to one index loses signal.
    """
    fig = plt.figure(figsize=(28, 11))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.6], wspace=0.12)

    # Panel A: Scatter
    both = df["dfi_combined"].notna() & df["uvp_excess"].notna()
    sub = df.loc[both]

    ax1 = fig.add_subplot(gs[0])
    if len(sub) > 100:
        # Z-score UVP for comparable scale
        uvp_mu = sub["uvp_excess"].mean()
        uvp_sd = sub["uvp_excess"].std()
        if uvp_sd < 1e-10:
            uvp_sd = 1.0
        uvp_z = (sub["uvp_excess"] - uvp_mu) / uvp_sd

        n_plot = min(len(sub), 120_000)
        sample_idx = np.random.RandomState(42).choice(len(sub), n_plot,
                                                       replace=False)
        dfi_vals = sub["dfi_combined"].values[sample_idx]
        uvp_vals = uvp_z.values[sample_idx]

        # 2D histogram for density
        ax1.hexbin(
            dfi_vals, uvp_vals,
            gridsize=80, cmap="Greys", mincnt=1,
            extent=[-4, 6, -4, 6], linewidths=0,
        )

        corr = np.corrcoef(
            sub["dfi_combined"].values,
            uvp_z.values,
        )[0, 1]

        ax1.axhline(0, color="grey", linewidth=0.5, linestyle="--")
        ax1.axvline(0, color="grey", linewidth=0.5, linestyle="--")
        ax1.set_xlabel("DFI (Dark Fishing Intensity, z-score)", fontsize=42)
        ax1.set_ylabel("UVP excess (z-scored for comparison)", fontsize=42)
        ax1.set_title(
            f"A.  DFI vs UVP  (r = {corr:.3f},  n = {len(sub):,})",
            fontsize=47, fontweight="bold",
        )
        ax1.set_xlim(-4, 6)
        ax1.set_ylim(-4, 6)

        # Quadrant labels
        ax1.text(4.5, 4.5, "Both high\n(hotspot)", fontsize=37, ha="center",
                 color="#cc0000", alpha=0.8, fontweight="bold")
        ax1.text(-3, -3, "Both low\n(quiet)", fontsize=37, ha="center",
                 color="#0066cc", alpha=0.8, fontweight="bold")
        ax1.text(4.5, -3, "DFI high,\nUVP low", fontsize=37, ha="center",
                 color="#666666", alpha=0.7)
        ax1.text(-3, 4.5, "UVP high,\nDFI low", fontsize=37, ha="center",
                 color="#666666", alpha=0.7)

    # Panel B: Global dominance map
    ax2 = fig.add_subplot(gs[1], projection=ccrs.Robinson())
    ax2.set_global()
    ax2.add_feature(cfeature.LAND, facecolor="#e8e8e8", edgecolor="none")
    ax2.add_feature(cfeature.COASTLINE, linewidth=0.3, color="#999999")
    ax2.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())

    if len(sub) > 100:
        # Dominance = DFI - UVP_z (positive → DFI dominant)
        uvp_z_full = (sub["uvp_excess"] - uvp_mu) / uvp_sd
        dominance = sub["dfi_combined"].values - uvp_z_full.values

        sc = ax2.scatter(
            sub["lon_c"], sub["lat_c"],
            c=dominance, s=0.05, marker="s", linewidths=0,
            cmap="RdYlBu", vmin=-3, vmax=3,
            transform=ccrs.PlateCarree(), rasterized=True,
        )
        cbar = fig.colorbar(sc, ax=ax2, shrink=0.55, pad=0.02, extend="both")
        cbar.set_label(
            "<-- UVP dominant    |    DFI dominant -->", fontsize=42)

    ax2.set_title(
        "B.  Where each index dominates (DFI \u2212 UVP)",
        fontsize=47, fontweight="bold",
    )

    fig.suptitle(
        f"Two Indices, Two Questions \u2014 {label}",
        fontsize=51, fontweight="bold", y=1.02,
    )

    out = FIG_DIR / f"s2_fig6_index_independence_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# FIGURE 2.7: Global Dark Fishing Intensity (hero map)
# =====================================================================
def fig_2_7(df, label):
    """
    FIGURE 2.7: The Global Dark Fishing Map
    ========================================
    Single large Robinson projection showing DFI for the entire globe.

    This is the payoff of Section 2 — "here is what the index reveals."
    Every bright pixel is a 0.1-degree ocean cell where satellite
    sensors detected dark fishing activity above the global mean.

    Uses magma colormap (perceptually uniform, high dynamic range)
    on dark background for maximum visual impact.

    Annotates the five major hotspot regions:
      - Gulf of Guinea (West Africa)
      - South China Sea
      - NW Indian Ocean (Arabian Sea)
      - Maritime Southeast Asia (Indonesia corridor)
      - South America Pacific coast

    PURPOSE: The "money shot." This single image shows the global
    distribution of dark fishing and makes the thesis concrete.
    """
    fig = plt.figure(figsize=(30, 15), facecolor=MAP_BG)

    ax = fig.add_subplot(111, projection=ccrs.Robinson())
    ax.set_global()
    ax.set_facecolor(MAP_BG)
    ax.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color=MAP_COAST)
    # Crop to -50 to exclude the Southern Ocean squid belt (which is real
    # but dominates the visual at 95K cells between -60 and -55 lat)
    ax.set_extent([-180, 180, -50, LAT_MAX], crs=ccrs.PlateCarree())
    ax.set_title(f"Global Dark Fishing Intensity -- {label}",
                 fontsize=51, fontweight="bold", color="white", pad=15)

    # Only plot cells with DFI > 0 (above-average dark fishing).
    # Cells at or below the mean disappear into the dark background,
    # leaving just the hotspots visible — clean, high-impact visual.
    mask = (df["dfi_combined"].notna()
            & (df["dfi_combined"] > 0)
            & (df["cell_ll_lat"] >= -50))
    sub = df.loc[mask]
    vals = sub["dfi_combined"].values

    sc = ax.scatter(
        sub["lon_c"], sub["lat_c"],
        c=vals, s=0.08, marker="s", linewidths=0,
        cmap="magma", vmin=0, vmax=4.0,
        transform=ccrs.PlateCarree(), rasterized=True,
    )

    cbar = fig.colorbar(sc, ax=ax, shrink=0.45, pad=0.02, aspect=30,
                        extend="both")
    cbar.set_label("Dark Fishing Intensity (z-score)", fontsize=47,
                   color=MAP_TEXT)
    cbar.ax.tick_params(colors=MAP_TEXT, labelsize=42)
    cbar.outline.set_edgecolor(MAP_COAST)

    # Hotspot labels
    hotspots = [
        (0, 5, "Gulf of Guinea"),
        (112, 12, "South China Sea"),
        (58, 18, "Arabian Sea"),
        (-78, -8, "South America"),
        (120, -4, "Maritime SE Asia"),
    ]
    for lon, lat, name in hotspots:
        ax.text(
            lon, lat, name,
            transform=ccrs.PlateCarree(),
            fontsize=37, fontweight="bold", color="white", alpha=0.85,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=MAP_BG,
                      alpha=0.6, edgecolor="white", linewidth=0.5),
        )

    # Summary stats — count over all DFI cells, not just plotted
    all_dfi = df["dfi_combined"].notna()
    n_cells = all_dfi.sum()
    n_eezs = df.loc[all_dfi & df["eez_name"].notna(), "eez_name"].nunique()
    fig.text(
        0.5, 0.02,
        f"{n_cells:,} ocean cells  \u00b7  {n_eezs} EEZs  \u00b7  "
        f"SAR + VIIRS combined, Bayesian-smoothed, exposure-weighted z-score",
        ha="center", fontsize=42, color=MAP_TEXT, alpha=0.8,
    )

    out = FIG_DIR / f"s2_fig7_global_dfi_{label.replace('-', '')}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("Saved %s", out.name)
    return out


# =====================================================================
# Main
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Section 2 figures")
    parser.add_argument("--month", type=str, default="202201",
                        help="YYYYMM to visualize (default: 202201)")
    parser.add_argument("--min-distance", type=float, default=10.0,
                        help="Exclude cells closer than this to shore (km)")
    args = parser.parse_args()

    yyyymm = args.month
    year, month = int(yyyymm[:4]), int(yyyymm[4:6])
    label = f"{year}-{month:02d}"

    log.info("=" * 60)
    log.info("SECTION 2 FIGURE GENERATION")
    log.info("Month: %s  |  Min distance: %.0f km", label, args.min_distance)
    log.info("=" * 60)

    df = load_month(yyyymm, min_dist_km=args.min_distance)

    region = WEST_AFRICA

    figures = [
        ("2.1  Satellite Detections",   lambda: fig_2_1(df, region, label)),
        ("2.2  Observation Coverage",    lambda: fig_2_2(df, region, label)),
        ("2.3  Bayesian Smoothing",      lambda: fig_2_3(df, label)),
        ("2.4  DFI Construction",        lambda: fig_2_4(df, region, label)),
        ("2.5  UVP Construction",        lambda: fig_2_5(df, region, label)),
        ("2.5b S2 Resid. (Malacca)",     lambda: fig_2_5b_malacca(df, label)),
        ("2.6  Index Independence",      lambda: fig_2_6(df, label)),
        ("2.7  Global DFI (hero map)",   lambda: fig_2_7(df, label)),
    ]

    results = {}
    for name, func in figures:
        log.info("--- Generating Fig %s ---", name)
        try:
            path = func()
            results[name] = str(path)
            log.info("    OK: %s", path)
        except Exception as e:
            log.error("    FAILED: %s", e, exc_info=True)
            results[name] = f"FAILED: {e}"

    log.info("=" * 60)
    log.info("SUMMARY")
    for name, result in results.items():
        status = "OK" if "FAILED" not in str(result) else "FAILED"
        log.info("  [%s] %s", status, name)
    log.info("All figures saved to %s", FIG_DIR)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
