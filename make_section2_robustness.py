#!/usr/bin/env python3
"""
make_section2_robustness.py
============================
Robustness figures for Section 2: demonstrating that the DFI and UVP
indices are well-constructed, stable, and not driven by observational
artifacts.

Figures generated:
  R1  Sensor Decomposition — SAR-only vs VIIRS-only hexbin + combined
  R2  Coverage Growth — coverage rises every year, but index is stable
  R3  Temporal Persistence — year-to-year rank correlations (heatmap)
  R4  Shore Distance — EEZ rankings stable across distance thresholds
  R5  EEZ Stability — top-20 EEZ heatmap across years
  R6  Distribution — well-behaved z-score distributions

Usage:
    python3 make_section2_robustness.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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
MAP_BG    = "#080818"
MAP_LAND  = "#1a1a2e"
MAP_COAST = "#555555"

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

LAT_MIN, LAT_MAX = -60, 75

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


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
    return df


def load_month_light(yyyymm: str) -> pd.DataFrame:
    """Load only the columns needed for temporal/coverage analysis."""
    path = INDEX_DIR / f"cell_indices_{yyyymm}.parquet"
    if not path.exists():
        return pd.DataFrame()
    cols = [
        "i_lat", "i_lon", "cell_ll_lat", "cell_ll_lon",
        "cvg_sum", "n_scenes", "s2_effective_cov",
        "dfi_sar_z", "dfi_viirs_z", "dfi_combined",
        "uvp_excess", "distance_to_shore_km",
    ]
    df = pd.read_parquet(path, columns=[c for c in cols if c in pd.read_parquet(path, columns=[]).columns])
    # Actually, let's just read the needed columns more carefully
    return df


def load_month_cols(yyyymm: str, columns: list[str]) -> pd.DataFrame:
    """Load specific columns from a month file."""
    path = INDEX_DIR / f"cell_indices_{yyyymm}.parquet"
    if not path.exists():
        return pd.DataFrame()
    # Read only requested columns that exist
    import pyarrow.parquet as pq
    schema = pq.read_schema(path)
    available = [c for c in columns if c in schema.names]
    df = pd.read_parquet(path, columns=available)
    df = df[(df["cell_ll_lat"] >= LAT_MIN) & (df["cell_ll_lat"] <= LAT_MAX)].copy()
    if "distance_to_shore_km" in df.columns:
        df = df[
            df["distance_to_shore_km"].isna()
            | (df["distance_to_shore_km"] >= 10.0)
        ].copy()
    return df


# ═══════════════════════════════════════════════════════════════════════════
# R1: Sensor Decomposition — hexbin with proper visibility
# ═══════════════════════════════════════════════════════════════════════════
def fig_r1_sensor_decomposition(df: pd.DataFrame):
    """SAR z vs VIIRS z hexbin showing independent hotspot identification."""
    log.info("R1: Sensor Decomposition")

    # Cells where BOTH SAR and VIIRS observed
    both = df.dropna(subset=["dfi_sar_z", "dfi_viirs_z"]).copy()
    n_both = len(both)
    r_val = both["dfi_sar_z"].corr(both["dfi_viirs_z"])

    fig = plt.figure(figsize=(20, 8))
    gs = GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.35)

    # Panel A: SAR z vs VIIRS z — the key independence test
    ax1 = fig.add_subplot(gs[0])
    hb = ax1.hexbin(
        both["dfi_sar_z"], both["dfi_viirs_z"],
        gridsize=80, cmap="YlOrRd", mincnt=1,
        bins="log", extent=[-5, 6, -5, 6],
    )
    ax1.plot([-5, 6], [-5, 6], "--", color="gray", alpha=0.5, lw=0.8)
    # OLS fit
    slope, intercept = np.polyfit(both["dfi_sar_z"], both["dfi_viirs_z"], 1)
    x_fit = np.linspace(-5, 6, 100)
    ax1.plot(x_fit, slope * x_fit + intercept, "-", color="#3498db", lw=2,
             label=f"OLS (slope={slope:.2f})")
    ax1.set_xlabel("SAR z-score")
    ax1.set_ylabel("VIIRS z-score")
    ax1.set_title(f"A. SAR vs VIIRS (r = {r_val:.3f}, n = {n_both:,})",
                  fontsize=39, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=31)
    cb1 = fig.colorbar(hb, ax=ax1, shrink=0.7, pad=0.02)
    cb1.set_label("log10(cells)", fontsize=31)

    # Panel B: SAR z vs Combined DFI
    sar_ok = df.dropna(subset=["dfi_sar_z", "dfi_combined"]).copy()
    r_sc = sar_ok["dfi_sar_z"].corr(sar_ok["dfi_combined"])
    ax2 = fig.add_subplot(gs[1])
    hb2 = ax2.hexbin(
        sar_ok["dfi_sar_z"], sar_ok["dfi_combined"],
        gridsize=80, cmap="YlGn", mincnt=1,
        bins="log", extent=[-5, 6, -5, 6],
    )
    ax2.plot([-5, 6], [-5, 6], "--", color="gray", alpha=0.5, lw=0.8)
    slope2, int2 = np.polyfit(sar_ok["dfi_sar_z"], sar_ok["dfi_combined"], 1)
    ax2.plot(x_fit, slope2 * x_fit + int2, "-", color="#2ecc71", lw=2,
             label=f"OLS (slope={slope2:.2f})")
    ax2.set_xlabel("SAR z-score")
    ax2.set_ylabel("Combined DFI")
    ax2.set_title(f"B. SAR vs Combined DFI (r = {r_sc:.3f})", fontsize=39, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=31)
    cb2 = fig.colorbar(hb2, ax=ax2, shrink=0.7, pad=0.02)
    cb2.set_label("log10(cells)", fontsize=31)

    # Panel C: VIIRS z vs Combined DFI
    viirs_ok = df.dropna(subset=["dfi_viirs_z", "dfi_combined"]).copy()
    r_vc = viirs_ok["dfi_viirs_z"].corr(viirs_ok["dfi_combined"])
    ax3 = fig.add_subplot(gs[2])
    hb3 = ax3.hexbin(
        viirs_ok["dfi_viirs_z"], viirs_ok["dfi_combined"],
        gridsize=80, cmap="YlOrBr", mincnt=1,
        bins="log", extent=[-5, 6, -5, 6],
    )
    ax3.plot([-5, 6], [-5, 6], "--", color="gray", alpha=0.5, lw=0.8)
    slope3, int3 = np.polyfit(viirs_ok["dfi_viirs_z"], viirs_ok["dfi_combined"], 1)
    ax3.plot(x_fit, slope3 * x_fit + int3, "-", color="#e67e22", lw=2,
             label=f"OLS (slope={slope3:.2f})")
    ax3.set_xlabel("VIIRS z-score")
    ax3.set_ylabel("Combined DFI")
    ax3.set_title(f"C. VIIRS vs Combined DFI (r = {r_vc:.3f})", fontsize=39, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=31)
    cb3 = fig.colorbar(hb3, ax=ax3, shrink=0.7, pad=0.02)
    cb3.set_label("log10(cells)", fontsize=31)

    fig.suptitle(
        "Sensor Decomposition: Two Independent Systems Identify Similar Hotspots",
        fontsize=43, fontweight="bold", y=1.02,
    )

    out = FIG_DIR / "s2_robust_sensor_decomposition.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("  -> %s", out.name)


# ═══════════════════════════════════════════════════════════════════════════
# R2: Coverage Growth — coverage rises every year, index stays stable
# ═══════════════════════════════════════════════════════════════════════════
def fig_r2_coverage_growth():
    """Show that coverage grows over time but the DFI is not mechanically driven by it."""
    log.info("R2: Coverage Growth vs Index Stability")

    # Sample one month per year (January)
    years = list(range(2017, 2026))
    jan_months = [f"{y}01" for y in years]

    records = []
    for ym in jan_months:
        path = INDEX_DIR / f"cell_indices_{ym}.parquet"
        if not path.exists():
            continue
        import pyarrow.parquet as pq
        cols_needed = ["cell_ll_lat", "cell_ll_lon", "cvg_sum", "n_scenes",
                       "s2_effective_cov", "dfi_combined", "dfi_sar_z", "dfi_viirs_z",
                       "distance_to_shore_km"]
        schema = pq.read_schema(path)
        cols_avail = [c for c in cols_needed if c in schema.names]
        df = pd.read_parquet(path, columns=cols_avail)
        df = df[(df["cell_ll_lat"] >= LAT_MIN) & (df["cell_ll_lat"] <= LAT_MAX)]
        if "distance_to_shore_km" in df.columns:
            df = df[df["distance_to_shore_km"].isna() | (df["distance_to_shore_km"] >= 10.0)]

        year = int(ym[:4])
        rec = {"year": year, "month": ym}
        rec["viirs_cells"] = df["cvg_sum"].notna().sum()
        rec["sar_cells"] = df["n_scenes"].notna().sum() if "n_scenes" in df.columns else 0
        rec["s2_cells"] = df["s2_effective_cov"].notna().sum() if "s2_effective_cov" in df.columns else 0
        rec["viirs_median_cov"] = df["cvg_sum"].median()
        rec["sar_median_cov"] = df["n_scenes"].median() if "n_scenes" in df.columns else np.nan

        dfi = df["dfi_combined"].dropna()
        rec["dfi_mean"] = dfi.mean()
        rec["dfi_std"] = dfi.std()
        rec["dfi_median"] = dfi.median()
        rec["dfi_p75"] = dfi.quantile(0.75)
        rec["dfi_p95"] = dfi.quantile(0.95)
        rec["dfi_n"] = len(dfi)

        # Fraction of cells with DFI > 0 (above-average dark fishing)
        rec["frac_positive"] = (dfi > 0).mean()

        records.append(rec)
        log.info("  %s: VIIRS=%dk SAR=%dk S2=%dk DFI_mean=%.3f",
                 ym, rec["viirs_cells"]//1000, rec["sar_cells"]//1000,
                 rec["s2_cells"]//1000, rec["dfi_mean"])

    panel = pd.DataFrame(records)

    fig, axes = plt.subplots(2, 2, figsize=(20, 14))

    # Panel A: Coverage growth over time (cells observed)
    ax = axes[0, 0]
    ax.plot(panel["year"], panel["viirs_cells"] / 1e6, "o-", color="#e67e22",
            lw=2, ms=7, label="VIIRS", zorder=3)
    ax.plot(panel["year"], panel["sar_cells"] / 1e6, "s-", color="#2ecc71",
            lw=2, ms=7, label="SAR", zorder=3)
    ax.plot(panel["year"], panel["s2_cells"] / 1e6, "^-", color="#3498db",
            lw=2, ms=7, label="Sentinel-2", zorder=3)
    ax.set_xlabel("Year (January)")
    ax.set_ylabel("Cells observed (millions)")
    ax.set_title("A. Sensor Coverage Grows Over Time", fontsize=39, fontweight="bold")
    ax.legend(fontsize=35)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2016.5, 2025.5)

    # Panel B: DFI distribution stays centered at zero
    ax = axes[0, 1]
    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.fill_between(panel["year"],
                    panel["dfi_mean"] - panel["dfi_std"],
                    panel["dfi_mean"] + panel["dfi_std"],
                    alpha=0.15, color="#e74c3c")
    ax.plot(panel["year"], panel["dfi_mean"], "o-", color="#e74c3c",
            lw=2, ms=7, label="Mean", zorder=3)
    ax.plot(panel["year"], panel["dfi_median"], "s--", color="#9b59b6",
            lw=1.5, ms=6, label="Median", zorder=3)
    ax.set_xlabel("Year (January)")
    ax.set_ylabel("DFI value")
    ax.set_title("B. DFI Distribution Stable Despite Coverage Growth",
                 fontsize=39, fontweight="bold")
    ax.legend(fontsize=35)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2016.5, 2025.5)
    ax.set_ylim(-1.5, 1.5)

    # Panel C: Fraction above zero is stable (~constant)
    ax = axes[1, 0]
    ax.bar(panel["year"], panel["frac_positive"] * 100, color="#3498db",
           alpha=0.7, edgecolor="white", lw=0.5)
    overall_mean = panel["frac_positive"].mean() * 100
    ax.axhline(overall_mean, color="#e74c3c", ls="--", lw=1.5,
               label=f"Mean = {overall_mean:.1f}%")
    ax.set_xlabel("Year (January)")
    ax.set_ylabel("% of cells with DFI > 0")
    ax.set_title("C. Hotspot Prevalence Stable Across Years",
                 fontsize=39, fontweight="bold")
    ax.legend(fontsize=35)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2016.5, 2025.5)
    ax.set_ylim(0, 50)

    # Panel D: P95 tail behavior
    ax = axes[1, 1]
    ax.plot(panel["year"], panel["dfi_p75"], "s-", color="#2ecc71",
            lw=2, ms=7, label="75th percentile", zorder=3)
    ax.plot(panel["year"], panel["dfi_p95"], "^-", color="#e74c3c",
            lw=2, ms=7, label="95th percentile", zorder=3)
    ax.set_xlabel("Year (January)")
    ax.set_ylabel("DFI value")
    ax.set_title("D. Upper Tail Stable Over Time",
                 fontsize=39, fontweight="bold")
    ax.legend(fontsize=35)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2016.5, 2025.5)

    fig.suptitle(
        "Coverage Increases Every Year, But the Index Remains Stable",
        fontsize=43, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    out = FIG_DIR / "s2_robust_coverage_growth.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("  -> %s", out.name)
    return panel


# ═══════════════════════════════════════════════════════════════════════════
# R3: Temporal Persistence — year-to-year EEZ rank correlations
# ═══════════════════════════════════════════════════════════════════════════
def fig_r3_temporal_persistence():
    """Heatmap of year-to-year Spearman rank correlations of EEZ mean DFI."""
    log.info("R3: Temporal Persistence")

    # cell_indices already has eez_name — no separate EEZ merge needed
    years = list(range(2017, 2026))
    eez_dfi = {}

    for year in years:
        ym = f"{year}01"
        path = INDEX_DIR / f"cell_indices_{ym}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["cell_ll_lat", "dfi_combined", "eez_name"])
        df = df[(df["cell_ll_lat"] >= LAT_MIN) & (df["cell_ll_lat"] <= LAT_MAX)]
        df = df.dropna(subset=["dfi_combined", "eez_name"])
        eez_mean = df.groupby("eez_name")["dfi_combined"].mean()
        eez_dfi[year] = eez_mean
        log.info("  %d: %d EEZs", year, len(eez_mean))

    # Build correlation matrix
    all_years = sorted(eez_dfi.keys())
    n = len(all_years)
    corr_matrix = np.ones((n, n))

    for i, y1 in enumerate(all_years):
        for j, y2 in enumerate(all_years):
            if i < j:
                common = eez_dfi[y1].index.intersection(eez_dfi[y2].index)
                if len(common) > 10:
                    rho, _ = stats.spearmanr(
                        eez_dfi[y1].loc[common], eez_dfi[y2].loc[common]
                    )
                    corr_matrix[i, j] = rho
                    corr_matrix[j, i] = rho

    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(corr_matrix, cmap="RdYlGn", vmin=0.5, vmax=1.0,
                   interpolation="nearest")

    # Annotate each cell
    for i in range(n):
        for j in range(n):
            color = "white" if corr_matrix[i, j] < 0.7 else "black"
            ax.text(j, i, f"{corr_matrix[i,j]:.2f}", ha="center", va="center",
                    fontsize=35, fontweight="bold", color=color)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(all_years, fontsize=35)
    ax.set_yticklabels(all_years, fontsize=35)
    ax.set_title("EEZ Dark Fishing Rankings Are Persistent Across Years\n"
                 "(Spearman rank correlation of EEZ-mean DFI, January snapshots)",
                 fontsize=39, fontweight="bold", pad=15)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Spearman rho", fontsize=35)

    out = FIG_DIR / "s2_robust_temporal_persistence.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("  -> %s", out.name)


# ═══════════════════════════════════════════════════════════════════════════
# R4: Shore Distance Robustness — EEZ rankings stable across thresholds
# ═══════════════════════════════════════════════════════════════════════════
def fig_r4_shore_distance(df: pd.DataFrame):
    """EEZ mean DFI scatter at different distance-from-shore thresholds."""
    log.info("R4: Shore Distance Robustness")

    # cell_indices already has eez_name from the build step — no merge needed
    thresholds = [10, 50, 100]
    eez_means = {}

    for thresh in thresholds:
        sub = df.copy()
        if "distance_to_shore_km" in sub.columns:
            sub = sub[sub["distance_to_shore_km"].isna() | (sub["distance_to_shore_km"] >= thresh)]
        sub = sub.dropna(subset=["dfi_combined", "eez_name"])
        eez_means[thresh] = sub.groupby("eez_name")["dfi_combined"].mean()

    pairs = [(10, 50), (10, 100), (50, 100)]

    fig, axes = plt.subplots(1, 3, figsize=(22, 8))

    for idx, (t1, t2) in enumerate(pairs):
        ax = axes[idx]
        common = eez_means[t1].index.intersection(eez_means[t2].index)
        x = eez_means[t1].loc[common]
        y = eez_means[t2].loc[common]
        n_eez = len(common)

        rho, _ = stats.spearmanr(x, y)
        r_pearson = x.corr(y)

        ax.scatter(x, y, s=20, alpha=0.6, color="#2c3e50", edgecolor="white", lw=0.3, zorder=3)
        # 45-degree line
        lims = [min(x.min(), y.min()) - 0.1, max(x.max(), y.max()) + 0.1]
        ax.plot(lims, lims, "--", color="#e74c3c", lw=1.5, alpha=0.7)
        # OLS fit
        slope, intercept = np.polyfit(x, y, 1)
        x_fit = np.linspace(lims[0], lims[1], 100)
        ax.plot(x_fit, slope * x_fit + intercept, "-", color="#3498db", lw=1.5, alpha=0.8)

        ax.set_xlabel(f"Mean DFI (>{t1} km from shore)", fontsize=35)
        ax.set_ylabel(f"Mean DFI (>{t2} km from shore)", fontsize=35)
        ax.set_title(
            f"{chr(65+idx)}. {t1} km vs {t2} km\n"
            f"Spearman rho = {rho:.3f}, Pearson r = {r_pearson:.3f}",
            fontsize=35, fontweight="bold",
        )
        ax.text(0.95, 0.05, f"n = {n_eez} EEZs", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=31, color="gray")
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        "Shore Distance Robustness: EEZ Rankings Stable Across Distance Thresholds",
        fontsize=43, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    out = FIG_DIR / "s2_robust_shore_distance.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("  -> %s", out.name)


# ═══════════════════════════════════════════════════════════════════════════
# R5: EEZ Stability Heatmap — top 20 EEZs ranked across years
# ═══════════════════════════════════════════════════════════════════════════
def fig_r5_eez_stability():
    """Heatmap showing top-20 EEZs maintain high DFI across all years."""
    log.info("R5: EEZ Stability Heatmap")

    # cell_indices already has eez_name — no separate EEZ merge needed
    years = list(range(2017, 2026))
    eez_annual = {}

    for year in years:
        ym = f"{year}01"
        path = INDEX_DIR / f"cell_indices_{ym}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["cell_ll_lat", "dfi_combined",
                                              "distance_to_shore_km", "eez_name"])
        df = df[(df["cell_ll_lat"] >= LAT_MIN) & (df["cell_ll_lat"] <= LAT_MAX)]
        if "distance_to_shore_km" in df.columns:
            df = df[df["distance_to_shore_km"].isna() | (df["distance_to_shore_km"] >= 10.0)]
        df = df.dropna(subset=["dfi_combined", "eez_name"])
        eez_mean = df.groupby("eez_name")["dfi_combined"].mean()
        eez_annual[year] = eez_mean

    # Build a panel: EEZ × year
    all_eezs = set()
    for v in eez_annual.values():
        all_eezs.update(v.index)

    panel = pd.DataFrame(index=sorted(all_eezs), columns=years, dtype=float)
    for year, series in eez_annual.items():
        panel.loc[series.index, year] = series.values

    # Take top 20 by overall mean across years
    panel["overall_mean"] = panel[years].mean(axis=1)
    top20 = panel.nlargest(20, "overall_mean")
    top20 = top20.drop(columns=["overall_mean"])

    # Sort by overall mean (highest at top)
    top20 = top20.iloc[::-1]  # reverse so highest is at top when plotted

    fig, ax = plt.subplots(figsize=(17, 11))
    data = top20.values.astype(float)

    im = ax.imshow(data, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=np.nanpercentile(data, 95))

    # Annotate cells with rank
    for year_idx in range(len(years)):
        col_data = panel[years[year_idx]].dropna().sort_values(ascending=False)
        rank_map = {eez: rank + 1 for rank, eez in enumerate(col_data.index)}
        for eez_idx, eez_name in enumerate(top20.index):
            rank = rank_map.get(eez_name, None)
            if rank is not None:
                color = "white" if data[eez_idx, year_idx] > np.nanpercentile(data, 50) else "black"
                ax.text(year_idx, eez_idx, f"#{rank}", ha="center", va="center",
                        fontsize=31, fontweight="bold", color=color)

    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, fontsize=35)
    ax.set_yticks(range(len(top20)))
    # Truncate long EEZ names
    labels = [name[:30] + "..." if len(name) > 33 else name for name in top20.index]
    ax.set_yticklabels(labels, fontsize=31)
    ax.set_title(
        "Top-20 Dark Fishing EEZs Remain Consistent Across Years\n"
        "(Color = mean DFI, Number = global rank among all EEZs, January snapshots)",
        fontsize=39, fontweight="bold", pad=15,
    )
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Mean DFI", fontsize=35)

    out = FIG_DIR / "s2_robust_eez_stability.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("  -> %s", out.name)


# ═══════════════════════════════════════════════════════════════════════════
# R6: Distribution — z-scores with proper framing
# ═══════════════════════════════════════════════════════════════════════════
def fig_r6_distributions(df: pd.DataFrame):
    """Distributions of z-scores showing well-behaved structure."""
    log.info("R6: Distributions")

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    panels = [
        ("dfi_sar_z", "SAR z-score", "#2ecc71", "A"),
        ("dfi_viirs_z", "VIIRS z-score", "#e67e22", "B"),
        ("dfi_combined", "Combined DFI", "#e74c3c", "C"),
    ]

    for idx, (col, label, color, letter) in enumerate(panels):
        ax = axes[idx]
        vals = df[col].dropna()
        n = len(vals)
        mu, sigma = vals.mean(), vals.std()
        skew = vals.skew()
        kurt = vals.kurtosis()  # excess kurtosis

        # Clip for visualization (show the bulk, note the tails)
        clip_lo, clip_hi = np.percentile(vals, [0.5, 99.5])
        vals_clip = vals[(vals >= clip_lo) & (vals <= clip_hi)]

        ax.hist(vals_clip, bins=100, density=True, alpha=0.6, color=color,
                edgecolor="white", lw=0.3, label=f"Observed (n={n:,})")

        # Normal overlay using observed mean/std
        x_norm = np.linspace(clip_lo, clip_hi, 200)
        y_norm = stats.norm.pdf(x_norm, mu, sigma)
        ax.plot(x_norm, y_norm, "k--", lw=1.5, alpha=0.7,
                label=f"Normal({mu:.2f}, {sigma:.2f})")

        ax.set_xlabel(label, fontsize=35)
        ax.set_ylabel("Density" if idx == 0 else "", fontsize=35)
        ax.set_title(
            f"{letter}. {label}\n"
            f"skew={skew:.2f}, excess kurtosis={kurt:.1f}",
            fontsize=35, fontweight="bold",
        )
        ax.legend(fontsize=31, loc="upper right")
        ax.grid(True, alpha=0.2)

        # Add note about heavy tails for non-normal distributions
        if abs(kurt) > 5:
            ax.text(0.05, 0.95,
                    f"Heavy right tail:\n{(vals > mu + 3*sigma).mean()*100:.1f}% "
                    f"beyond 3 sigma\n(Normal: 0.13%)",
                    transform=ax.transAxes, fontsize=31,
                    va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                              edgecolor="gray", alpha=0.9))

    fig.suptitle(
        "Distribution of Dark Fishing Indices: SAR Near-Normal, VIIRS Right-Skewed (Fishing Concentrates)",
        fontsize=39, fontweight="bold", y=1.03,
    )
    fig.tight_layout()

    out = FIG_DIR / "s2_robust_distributions.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("  -> %s", out.name)


# ═══════════════════════════════════════════════════════════════════════════
# R7: Leave-One-Sensor-Out Global Map
# ═══════════════════════════════════════════════════════════════════════════
def fig_r7_leave_one_out(df: pd.DataFrame):
    """Side-by-side global maps: SAR-only hotspots vs VIIRS-only hotspots."""
    log.info("R7: Leave-One-Sensor-Out Maps")

    fig = plt.figure(figsize=(25, 14))
    fig.patch.set_facecolor(MAP_BG)
    gs = GridSpec(2, 2, wspace=0.05, hspace=0.2)

    transform = ccrs.PlateCarree()

    # SAR-only hotspots (top left)
    sar = df[df["dfi_sar_z"].notna() & (df["dfi_sar_z"] > 0)].copy()
    ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax1.set_global()
    ax1.set_facecolor(MAP_BG)
    ax1.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax1.add_feature(cfeature.COASTLINE, linewidth=0.3, color=MAP_COAST)
    ax1.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=transform)
    sc1 = ax1.scatter(
        sar["lon_c"], sar["lat_c"], c=sar["dfi_sar_z"],
        s=0.2, cmap="hot", vmin=0, vmax=4, alpha=0.6,
        transform=transform, rasterized=True,
    )
    ax1.set_title(f"A. SAR-Only Hotspots (n = {len(sar):,} cells with z > 0)",
                  fontsize=39, fontweight="bold", color="white", pad=10)

    # VIIRS-only hotspots (top right)
    viirs = df[df["dfi_viirs_z"].notna() & (df["dfi_viirs_z"] > 0)].copy()
    ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.Robinson())
    ax2.set_global()
    ax2.set_facecolor(MAP_BG)
    ax2.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax2.add_feature(cfeature.COASTLINE, linewidth=0.3, color=MAP_COAST)
    ax2.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=transform)
    sc2 = ax2.scatter(
        viirs["lon_c"], viirs["lat_c"], c=viirs["dfi_viirs_z"],
        s=0.2, cmap="hot", vmin=0, vmax=4, alpha=0.6,
        transform=transform, rasterized=True,
    )
    ax2.set_title(f"B. VIIRS-Only Hotspots (n = {len(viirs):,} cells with z > 0)",
                  fontsize=39, fontweight="bold", color="white", pad=10)

    # Combined DFI (bottom left)
    combined = df[df["dfi_combined"].notna() & (df["dfi_combined"] > 0)].copy()
    ax3 = fig.add_subplot(gs[1, 0], projection=ccrs.Robinson())
    ax3.set_global()
    ax3.set_facecolor(MAP_BG)
    ax3.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax3.add_feature(cfeature.COASTLINE, linewidth=0.3, color=MAP_COAST)
    ax3.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=transform)
    sc3 = ax3.scatter(
        combined["lon_c"], combined["lat_c"], c=combined["dfi_combined"],
        s=0.2, cmap="hot", vmin=0, vmax=4, alpha=0.6,
        transform=transform, rasterized=True,
    )
    ax3.set_title(f"C. Combined DFI (n = {len(combined):,} cells with DFI > 0)",
                  fontsize=39, fontweight="bold", color="white", pad=10)

    # UVP (bottom right)
    uvp = df[df["uvp_excess"].notna() & (df["uvp_excess"] > 0)].copy()
    ax4 = fig.add_subplot(gs[1, 1], projection=ccrs.Robinson())
    ax4.set_global()
    ax4.set_facecolor(MAP_BG)
    ax4.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax4.add_feature(cfeature.COASTLINE, linewidth=0.3, color=MAP_COAST)
    ax4.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=transform)
    sc4 = ax4.scatter(
        uvp["lon_c"], uvp["lat_c"], c=uvp["uvp_excess"],
        s=0.2, cmap="hot", vmin=0, vmax=4, alpha=0.6,
        transform=transform, rasterized=True,
    )
    ax4.set_title(f"D. UVP Excess (n = {len(uvp):,} cells with UVP > 0)",
                  fontsize=39, fontweight="bold", color="white", pad=10)

    fig.suptitle(
        "Leave-One-Sensor-Out: Each System Independently Identifies Global Hotspots",
        fontsize=43, fontweight="bold", color="white", y=0.98,
    )

    # Shared colorbar
    cbar_ax = fig.add_axes([0.25, 0.02, 0.5, 0.015])
    cb = fig.colorbar(sc3, cax=cbar_ax, orientation="horizontal")
    cb.set_label("Index value (z-score / residual)", fontsize=35, color="white")
    cb.ax.tick_params(colors="white", labelsize=31)

    out = FIG_DIR / "s2_robust_leave_one_out.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=MAP_BG)
    plt.close(fig)
    log.info("  -> %s", out.name)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    log.info("Loading January 2022 snapshot...")
    df = load_month("202201", min_dist_km=0)  # keep all distances for R4
    log.info("Loaded %s cells", f"{len(df):,}")

    # Single-month figures
    fig_r1_sensor_decomposition(df)
    fig_r6_distributions(df)
    fig_r4_shore_distance(df)
    fig_r7_leave_one_out(df)

    # Multi-month figures
    fig_r2_coverage_growth()
    fig_r3_temporal_persistence()
    fig_r5_eez_stability()

    log.info("All robustness figures complete.")
