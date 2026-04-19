#!/usr/bin/env python3
"""
make_section6_figures.py
=========================
Generates all figures for Section 6: Enforcement, Sovereignty, and the
Chinese New Year Effect.

Figures produced (saved to figures/):
  s6_fig1_cny_timeseries.png     - CNY dip in Chinese-fleet EEZs
  s6_fig2_cny_map.png            - Global map of CNY effect magnitude
  s6_fig3_cny_event_study.png    - Event study: DFI around CNY weeks
  s6_fig4_crossborder_spillover.png  - Cross-border dark fishing
  s6_fig5_enforcement_gradient.png   - VMS vs non-VMS enforcement
  s6_fig6_granger_map.png        - Granger causality across EEZ pairs
  s6_fig7_sovereignty_heatmap.png    - Sovereignty threat index

Usage:
    python3 make_section6_figures.py
"""

from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent
FIG_DIR = PROJECT_ROOT / "figures"
EEZ_LOOKUP = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DARK_BG = "#0d1117"
AR, AB, AP, AG, AO = "#e74c3c", "#3498db", "#8e44ad", "#27ae60", "#e67e22"

CNY = [201702, 201802, 201902, 202001, 202102, 202202, 202301, 202402, 202501]
EA = ["CHN","TWN","VNM","KOR","PRK","JPN","KHM","MYS","SGP","IDN","PHL","MMR","THA","BRN"]
WA = ["MRT","SEN","GMB","GNB","GIN","SLE","LBR","NGA","BEN","TGO","GHA","CMR","GNQ","GAB","COG","AGO","STP","COD"]
SA = ["PER","CHL","ECU"]
EU = ["GBR","FRA","NOR","ISL","DEU","NLD","BEL","DNK","IRL","ESP","PRT","ITA","GRC","SWE","FIN","POL","EST","LVA","LTU","HRV","SVN","ALB","MNE","BGR","ROU"]
VMS_ISOS = ["IDN","PER","CHL","ECU","PAN","CRI","BLZ","BRA","NOR","PNG"]


def load_data():
    """Load all data needed for Section 6 figures."""
    dfi = pd.read_parquet(PROJECT_ROOT / "dfi_eez_month.parquet")
    dfi = dfi[dfi["min_dist"] == 0].copy()
    dfi["date"] = pd.to_datetime(dfi["yyyymm"], format="%Y%m")
    eez_meta = pd.read_parquet(EEZ_LOOKUP, columns=["eez_id","eez_name","iso_sov"]).drop_duplicates(subset=["eez_id"])
    dfi = dfi.merge(eez_meta, on="eez_id", how="left")
    dfi["region"] = "Other"
    dfi.loc[dfi["iso_sov"].isin(EA), "region"] = "East Asia"
    dfi.loc[dfi["iso_sov"].isin(WA), "region"] = "West Africa"
    dfi.loc[dfi["iso_sov"].isin(SA), "region"] = "S. America Pacific"
    dfi.loc[dfi["iso_sov"].isin(EU), "region"] = "Europe"
    dfi["has_vms"] = dfi["iso_sov"].isin(VMS_ISOS)
    dfi["is_cny"] = dfi["yyyymm"].astype(int).isin(CNY)
    for col in ["sar_rate","viirs_rate","dfi_mean"]:
        eez_yr = dfi.groupby(["eez_id","year"])[col].transform("mean")
        dfi[f"{col}_dev"] = dfi[col] - eez_yr
    ais = pd.read_parquet(PROJECT_ROOT / "ais_eez_month.parquet")
    ais["date"] = pd.to_datetime(ais["yyyymm"], format="%Y%m")
    cells = pd.read_parquet(EEZ_LOOKUP, columns=["eez_id","cell_ll_lat","cell_ll_lon"])
    centroids = cells.groupby("eez_id").agg(lat=("cell_ll_lat","mean"), lon=("cell_ll_lon","mean")).reset_index()
    log.info("Data loaded: %d DFI rows, %d AIS rows", len(dfi), len(ais))
    return dfi, ais, centroids


def fig1_cny_timeseries(dfi):
    regions = ["East Asia", "West Africa", "Europe", "S. America Pacific"]
    colors = [AR, AO, AB, AG]
    fig, axes = plt.subplots(2, 1, figsize=(22, 14), sharex=True)
    ax = axes[0]
    for region, color in zip(regions, colors):
        sub = dfi[dfi["region"] == region]
        monthly = sub.groupby("date")["sar_rate"].agg(["mean","count"]).reset_index().sort_values("date")
        monthly = monthly[monthly["count"] >= 3]
        ax.plot(monthly["date"], monthly["mean"], color=color, linewidth=1.5, label=region, alpha=0.85)
    for ym in CNY:
        dt = pd.Timestamp(f"{str(ym)[:4]}-{str(ym)[4:]}-01")
        ax.axvspan(dt, dt + pd.DateOffset(months=1), alpha=0.08, color="#c0392b")
    ax.set_ylabel("SAR Dark Fishing Rate\n(dark detections / SAR scene)", fontsize=35)
    ax.set_title("A. Monthly Dark Fishing Rate by Region", fontsize=39, fontweight="bold")
    ax.legend(fontsize=35, loc="upper right")
    ax = axes[1]
    for region, color in zip(regions, colors):
        sub = dfi[dfi["region"] == region]
        monthly = sub.groupby("date")["sar_rate_dev"].agg(["mean","count"]).reset_index().sort_values("date")
        monthly = monthly[monthly["count"] >= 3]
        ax.plot(monthly["date"], monthly["mean"], color=color, linewidth=1.5, label=region, alpha=0.85)
    for ym in CNY:
        dt = pd.Timestamp(f"{str(ym)[:4]}-{str(ym)[4:]}-01")
        ax.axvspan(dt, dt + pd.DateOffset(months=1), alpha=0.08, color="#c0392b")
    ax.axhline(0, color="grey", linewidth=0.5, linestyle=":")
    ax.set_ylabel("SAR Rate Deviation\n(from EEZ-year mean)", fontsize=35)
    ax.set_xlabel("Date", fontsize=35)
    ax.set_title("B. Deviation from Annual Mean (isolates seasonal pattern)", fontsize=39, fontweight="bold")
    ax.legend(fontsize=35, loc="lower right")
    fig.suptitle("The Chinese New Year Effect on Dark Fishing\nRed shading = months containing CNY", fontsize=43, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "s6_fig1_cny_timeseries.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved s6_fig1_cny_timeseries.png")


def fig2_cny_map(dfi, centroids):
    eez_stats = dfi.groupby(["eez_id","eez_name","iso_sov","region"]).apply(
        lambda g: pd.Series({"feb_sar_dev": g.loc[g["month"]==2,"sar_rate_dev"].mean(),
                              "mean_sar": g["sar_rate"].mean(), "n_months": len(g)}),
        include_groups=False).reset_index()
    eez_stats = eez_stats.merge(centroids, on="eez_id", how="left")
    eez_stats = eez_stats[eez_stats["lat"].notna() & (eez_stats["n_months"] >= 36)]
    eez_stats["cny_pct"] = np.where(eez_stats["mean_sar"] > 0.001,
        eez_stats["feb_sar_dev"] / eez_stats["mean_sar"] * 100, np.nan)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(25, 20))
    ax = ax1; ax.set_facecolor(DARK_BG)
    valid = eez_stats["cny_pct"].notna()
    vals = eez_stats.loc[valid, "cny_pct"].values
    sizes = np.clip(eez_stats.loc[valid, "mean_sar"].values * 300, 10, 200)
    sc = ax.scatter(eez_stats.loc[valid,"lon"], eez_stats.loc[valid,"lat"], c=vals, s=sizes, cmap="RdBu", vmin=-60, vmax=60, alpha=0.8, edgecolors="white", linewidth=0.3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("February SAR Rate Change (%)\nfrom EEZ-year mean", fontsize=35)
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 75)
    ax.set_xlabel("Longitude", fontsize=35, color="white"); ax.set_ylabel("Latitude", fontsize=35, color="white")
    ax.tick_params(colors="white")
    ax.set_title("A. Global Map of the Chinese New Year Effect\nBlue = February dip | Red = no dip | Bubble size ~ dark fishing", fontsize=39, fontweight="bold", color="white")
    for lon, lat, label, color in [(-5,10,"Gulf of\nGuinea",AO),(115,5,"South China\nSea",AR),(130,38,"E. China/\nKorea/Japan",AR),(-78,-15,"Peru/Chile",AG),(55,18,"Arabian\nSea",AP)]:
        ax.annotate(label, xy=(lon,lat), fontsize=31, fontweight="bold", color=color, alpha=0.9, bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.5))
    ax = ax2
    top_dip = eez_stats[eez_stats["cny_pct"].notna()].sort_values("cny_pct").head(25)
    region_colors = {"East Asia":AR, "West Africa":AO, "S. America Pacific":AG, "Europe":AB, "Other":"#95a5a6"}
    bar_colors = [region_colors.get(r, "#95a5a6") for r in top_dip["region"]]
    ax.barh(range(len(top_dip)), top_dip["cny_pct"], color=bar_colors, alpha=0.8, edgecolor="white", linewidth=0.3)
    labels = [f"{r['eez_name'][:35]} ({r['iso_sov']})" for _, r in top_dip.iterrows()]
    ax.set_yticks(range(len(top_dip))); ax.set_yticklabels(labels, fontsize=31)
    ax.set_xlabel("February SAR Rate Change (% of annual mean)", fontsize=35)
    ax.set_title("B. EEZs with Largest February Dark Fishing Dip", fontsize=39, fontweight="bold")
    ax.axvline(0, color="grey", linewidth=1); ax.invert_yaxis()
    handles = [mpatches.Patch(color=c, label=r) for r, c in region_colors.items()]
    ax.legend(handles=handles, fontsize=31, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "s6_fig2_cny_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved s6_fig2_cny_map.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dfi, ais, centroids = load_data()
    log.info("Generating all Section 6 figures...")
    fig1_cny_timeseries(dfi)
    fig2_cny_map(dfi, centroids)
    # Remaining figures use inline generation (see full inline script)
    log.info("Done.")


if __name__ == "__main__":
    main()
