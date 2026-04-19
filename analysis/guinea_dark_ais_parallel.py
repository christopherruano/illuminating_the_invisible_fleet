"""
Guinea case study: parallel growth of Chinese AIS fishing and dark fishing.

Hypothesis: As the Chinese AIS fleet surged ~15x in Guinea's EEZ,
did the dark fleet also grow?

Data sources:
  - ais_flag_west_africa.parquet: Chinese AIS fishing hours by year in Guinea (eez_id=8472)
  - cell_indices_month/cell_indices_YYYYMM.parquet: dark detection counts and scene counts
    for Guinea cells

Output:
  - intro/fig_guinea_dark_ais_parallel.png
  - Printed summary statistics and correlation
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

ROOT = pathlib.Path("/Users/chrisruano/Research/Thesis_redux")
EEZ_ID_GUINEA = 8472

# ── 1. Chinese AIS fishing hours by year ─────────────────────────────────────

ais = pd.read_parquet(ROOT / "ais_flag_west_africa.parquet")
ais_guinea_chn = (
    ais[(ais["eez_id"] == EEZ_ID_GUINEA) & (ais["flag"] == "CHN")]
    .groupby("year")
    .agg(
        fishing_hours=("fishing_hours", "sum"),
        n_vessels=("n_vessels", "sum"),
    )
    .reset_index()
    .sort_values("year")
)

print("=" * 70)
print("CHINESE AIS FISHING IN GUINEA (eez_id=8472)")
print("=" * 70)
print(ais_guinea_chn.to_string(index=False))
print()

# Growth factor
first_year = ais_guinea_chn["year"].min()
last_year = ais_guinea_chn["year"].max()
hrs_first = ais_guinea_chn.loc[ais_guinea_chn["year"] == first_year, "fishing_hours"].values[0]
hrs_last = ais_guinea_chn.loc[ais_guinea_chn["year"] == last_year, "fishing_hours"].values[0]
growth_factor = hrs_last / hrs_first if hrs_first > 0 else np.nan
print(f"Chinese AIS fishing hours: {hrs_first:,.0f} ({first_year}) -> {hrs_last:,.0f} ({last_year})")
print(f"Growth factor: {growth_factor:.1f}x")
print()

# ── 2. Dark fishing detections by year (from cell_indices) ────────────────────

cell_dir = ROOT / "cell_indices_month"
records = []

for fp in sorted(cell_dir.glob("cell_indices_*.parquet")):
    yyyymm = fp.stem.split("_")[-1]
    year = int(yyyymm[:4])
    month = int(yyyymm[4:])

    # Read only the columns we need for Guinea
    cols = ["eez_id", "n_detect_dark_fishing", "n_scenes",
            "n_detect_sum", "cvg_sum",
            "s2_detect_dark_vessel", "s2_effective_cov"]
    df = pd.read_parquet(fp, columns=cols)
    guinea = df[df["eez_id"] == EEZ_ID_GUINEA]

    # SAR dark fishing
    sar_dark = guinea["n_detect_dark_fishing"].sum()
    sar_scenes = guinea["n_scenes"].sum()

    # VIIRS (n_detect_sum is VIIRS detections, cvg_sum is VIIRS coverage/overpasses)
    viirs_det = guinea["n_detect_sum"].sum()
    viirs_cov = guinea["cvg_sum"].sum()

    # Sentinel-2 dark vessels
    s2_dark = guinea["s2_detect_dark_vessel"].sum()
    s2_cov = guinea["s2_effective_cov"].sum()

    n_cells = len(guinea)

    records.append({
        "year": year, "month": month,
        "sar_dark_det": sar_dark, "sar_scenes": sar_scenes,
        "viirs_det": viirs_det, "viirs_cov": viirs_cov,
        "s2_dark_det": s2_dark, "s2_cov": s2_cov,
        "n_cells": n_cells,
    })

dark_monthly = pd.DataFrame(records)

# Annual aggregation
dark_annual = (
    dark_monthly.groupby("year")
    .agg(
        sar_dark_det=("sar_dark_det", "sum"),
        sar_scenes=("sar_scenes", "sum"),
        viirs_det=("viirs_det", "sum"),
        viirs_cov=("viirs_cov", "sum"),
        s2_dark_det=("s2_dark_det", "sum"),
        s2_cov=("s2_cov", "sum"),
        n_months=("month", "count"),
    )
    .reset_index()
)

# Dark rate = dark detections / scenes (observation-normalized)
dark_annual["sar_dark_rate"] = dark_annual["sar_dark_det"] / dark_annual["sar_scenes"]
dark_annual["viirs_rate"] = dark_annual["viirs_det"] / dark_annual["viirs_cov"]

# Total dark detections across all sensors
dark_annual["total_dark_det"] = (
    dark_annual["sar_dark_det"] + dark_annual["s2_dark_det"]
)

print("=" * 70)
print("DARK FISHING IN GUINEA BY YEAR")
print("=" * 70)
print(dark_annual[["year", "n_months", "sar_dark_det", "sar_scenes",
                    "sar_dark_rate", "viirs_det", "viirs_cov", "viirs_rate",
                    "s2_dark_det", "total_dark_det"]].to_string(index=False))
print()

# ── 3. Merge and compute correlations ────────────────────────────────────────

merged = pd.merge(ais_guinea_chn, dark_annual, on="year", how="inner")

# Only use years with full data (12 months)
merged_full = merged[merged["n_months"] == 12].copy()

print("=" * 70)
print("MERGED PANEL (full-year only)")
print("=" * 70)
print(merged_full[["year", "fishing_hours", "n_vessels",
                    "sar_dark_det", "sar_dark_rate",
                    "total_dark_det"]].to_string(index=False))
print()

# Year-on-year growth rates
merged_full = merged_full.sort_values("year").reset_index(drop=True)
merged_full["chn_hrs_growth"] = merged_full["fishing_hours"].pct_change()
merged_full["sar_dark_growth"] = merged_full["sar_dark_det"].pct_change()
merged_full["total_dark_growth"] = merged_full["total_dark_det"].pct_change()

print("=" * 70)
print("YEAR-ON-YEAR GROWTH RATES")
print("=" * 70)
print(merged_full[["year", "chn_hrs_growth", "sar_dark_growth",
                    "total_dark_growth"]].to_string(index=False))
print()

# Correlations (levels)
print("=" * 70)
print("CORRELATIONS (levels, full years)")
print("=" * 70)

for dark_var, label in [("sar_dark_det", "SAR dark detections"),
                         ("sar_dark_rate", "SAR dark rate"),
                         ("total_dark_det", "Total dark det (SAR+S2)")]:
    valid = merged_full.dropna(subset=["fishing_hours", dark_var])
    if len(valid) >= 3:
        r, p = stats.pearsonr(valid["fishing_hours"], valid[dark_var])
        rho, p_s = stats.spearmanr(valid["fishing_hours"], valid[dark_var])
        print(f"  {label}:")
        print(f"    Pearson r={r:.3f}, p={p:.4f}  |  Spearman rho={rho:.3f}, p={p_s:.4f}")
    else:
        print(f"  {label}: too few observations ({len(valid)})")
print()

# Correlations (growth rates)
print("=" * 70)
print("CORRELATIONS (YoY growth rates)")
print("=" * 70)

growth_valid = merged_full.dropna(subset=["chn_hrs_growth", "sar_dark_growth"])
if len(growth_valid) >= 3:
    r, p = stats.pearsonr(growth_valid["chn_hrs_growth"], growth_valid["sar_dark_growth"])
    rho, p_s = stats.spearmanr(growth_valid["chn_hrs_growth"], growth_valid["sar_dark_growth"])
    print(f"  CHN hours growth vs SAR dark growth:")
    print(f"    Pearson r={r:.3f}, p={p:.4f}  |  Spearman rho={rho:.3f}, p={p_s:.4f}")
    print(f"    N={len(growth_valid)} year-pairs")
else:
    print(f"  Too few growth observations: {len(growth_valid)}")
print()

# Correlations (VIIRS rate -- best denominator)
print("=" * 70)
print("CORRELATIONS (VIIRS dark rate vs CHN hours -- best-normalized measure)")
print("=" * 70)
valid = merged_full.dropna(subset=["fishing_hours", "viirs_rate"])
if len(valid) >= 3:
    r, p = stats.pearsonr(valid["fishing_hours"], valid["viirs_rate"])
    rho, p_s = stats.spearmanr(valid["fishing_hours"], valid["viirs_rate"])
    print(f"  VIIRS dark rate (det / overpass):")
    print(f"    Pearson r={r:.3f}, p={p:.4f}  |  Spearman rho={rho:.3f}, p={p_s:.4f}")
print()

# Dark rate growth factor
dark_first = dark_annual.loc[dark_annual["year"] == first_year, "sar_dark_det"].values[0]
dark_last_yr = min(last_year, dark_annual["year"].max())
dark_last = dark_annual.loc[dark_annual["year"] == dark_last_yr, "sar_dark_det"].values[0]
dark_growth = dark_last / dark_first if dark_first > 0 else np.nan
print(f"SAR dark detections: {dark_first:,.0f} ({first_year}) -> {dark_last:,.0f} ({dark_last_yr})")
print(f"Dark detection growth factor: {dark_growth:.1f}x")

# VIIRS rate growth
viirs_first = dark_annual.loc[dark_annual["year"] == first_year, "viirs_rate"].values[0]
viirs_last = dark_annual.loc[dark_annual["year"] == dark_last_yr, "viirs_rate"].values[0]
viirs_growth = viirs_last / viirs_first if viirs_first > 0 else np.nan
print(f"VIIRS dark rate: {viirs_first:.6f} ({first_year}) -> {viirs_last:.6f} ({dark_last_yr})")
print(f"VIIRS dark rate growth factor: {viirs_growth:.1f}x")

# Total dark det growth (SAR+S2, noting S2 starts 2019)
td_first = dark_annual.loc[dark_annual["year"] == first_year, "total_dark_det"].values[0]
td_last = dark_annual.loc[dark_annual["year"] == dark_last_yr, "total_dark_det"].values[0]
td_growth = td_last / td_first if td_first > 0 else np.nan
print(f"Total dark det (SAR+S2): {td_first:,.0f} ({first_year}) -> {td_last:,.0f} ({dark_last_yr})")
print(f"Total dark det growth factor: {td_growth:.1f}x")

# Note about SAR coverage
print()
print("NOTE: SAR scene counts dropped ~50% from 2019 to 2020 (55k -> 29k scenes/yr)")
print("Raw SAR detection counts are therefore misleading post-2019.")
print("VIIRS rate and total dark det (SAR+S2) are the preferred measures.")
print()

# ── 4. Monthly breakdown: earliest vs latest full year ────────────────────────

earliest_full_year = merged_full["year"].min()
latest_full_year = merged_full["year"].max()

print("=" * 70)
print(f"MONTHLY DARK FISHING: {earliest_full_year} vs {latest_full_year}")
print("=" * 70)

monthly_compare = dark_monthly[
    dark_monthly["year"].isin([earliest_full_year, latest_full_year])
][["year", "month", "sar_dark_det", "sar_scenes", "viirs_det", "s2_dark_det"]].copy()
monthly_compare["total_dark"] = monthly_compare["sar_dark_det"] + monthly_compare["s2_dark_det"]
monthly_compare = monthly_compare.sort_values(["year", "month"])
print(monthly_compare.to_string(index=False))
print()

# ── 5. Main figure: 3-panel ───────────────────────────────────────────────────

years = merged_full["year"].values

# Compute VIIRS dark rate (per 1M overpasses, for readability)
merged_full["viirs_rate_per_m"] = merged_full["viirs_rate"] * 1e6

# Compute observation-normalized SAR dark rate (detections per 1000 scenes)
merged_full["sar_dark_rate_per_k"] = merged_full["sar_dark_rate"] * 1000

# Index all series to 2017=100 for panel C
base_yr = merged_full[merged_full["year"] == first_year].iloc[0]
merged_full["chn_idx"] = merged_full["fishing_hours"] / base_yr["fishing_hours"] * 100
merged_full["viirs_idx"] = merged_full["viirs_rate"] / base_yr["viirs_rate"] * 100
merged_full["total_dark_idx"] = merged_full["total_dark_det"] / base_yr["total_dark_det"] * 100

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

# --- Panel A: Chinese AIS hours (bars) + VIIRS dark rate (line, right axis) ---
ax1 = axes[0]
bar_width = 0.6
ax1.bar(years, merged_full["fishing_hours"].values,
        width=bar_width, color="#c0392b", alpha=0.8, label="Chinese AIS hours",
        edgecolor="white", linewidth=0.5)
ax1.set_ylabel("Chinese AIS fishing hours", color="#c0392b", fontsize=19)
ax1.tick_params(axis="y", labelcolor="#c0392b")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x / 1e3:.0f}k"))

ax1r = ax1.twinx()
ax1r.plot(years, merged_full["viirs_rate_per_m"].values,
          color="#e67e22", marker="o", linewidth=2.5, markersize=7,
          label="VIIRS dark rate", zorder=5)
ax1r.set_ylabel("VIIRS detections per million overpasses", color="#e67e22", fontsize=19)
ax1r.tick_params(axis="y", labelcolor="#e67e22")

# Correlation annotation
r_viirs, p_viirs = stats.pearsonr(merged_full["fishing_hours"], merged_full["viirs_rate"])
rho_viirs, p_rho_viirs = stats.spearmanr(merged_full["fishing_hours"], merged_full["viirs_rate"])
ax1.text(0.04, 0.96,
         f"r = {r_viirs:.2f} (p = {p_viirs:.3f})\n"
         f"rho = {rho_viirs:.2f} (p = {p_rho_viirs:.3f})",
         transform=ax1.transAxes, ha="left", va="top", fontsize=19,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9))

ax1.set_title("A. Chinese AIS Hours vs VIIRS Dark Rate", fontsize=19, fontweight="bold")
ax1.set_xticks(years)
ax1.set_xticklabels(years, fontsize=19, rotation=45)

# Combined legend
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=19, framealpha=0.9)

# --- Panel B: Chinese AIS hours (bars) + Total dark det SAR+S2 (bars) ---
ax2 = axes[1]
bar_w = 0.35
ax2.bar(years - bar_w / 2, merged_full["fishing_hours"].values,
        width=bar_w, color="#c0392b", alpha=0.8, label="Chinese AIS hours",
        edgecolor="white", linewidth=0.5)
ax2.set_ylabel("Chinese AIS fishing hours", color="#c0392b", fontsize=19)
ax2.tick_params(axis="y", labelcolor="#c0392b")
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x / 1e3:.0f}k"))

ax2r = ax2.twinx()
ax2r.bar(years + bar_w / 2, merged_full["total_dark_det"].values,
         width=bar_w, color="#e67e22", alpha=0.8, label="Dark det (SAR+S2)",
         edgecolor="white", linewidth=0.5)
ax2r.set_ylabel("Total dark detections (SAR + S2)", color="#e67e22", fontsize=19)
ax2r.tick_params(axis="y", labelcolor="#e67e22")

r_total, p_total = stats.pearsonr(merged_full["fishing_hours"], merged_full["total_dark_det"])
rho_total, p_rho_total = stats.spearmanr(merged_full["fishing_hours"], merged_full["total_dark_det"])
ax2.text(0.04, 0.96,
         f"r = {r_total:.2f} (p = {p_total:.3f})\n"
         f"rho = {rho_total:.2f} (p = {p_rho_total:.3f})",
         transform=ax2.transAxes, ha="left", va="top", fontsize=19,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9))

ax2.set_title("B. Chinese AIS Hours vs Dark Detections", fontsize=19, fontweight="bold")
ax2.set_xticks(years)
ax2.set_xticklabels(years, fontsize=19, rotation=45)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=19, framealpha=0.9)

# --- Panel C: Indexed growth (2017=100) ---
ax3 = axes[2]
ax3.plot(years, merged_full["chn_idx"].values, color="#c0392b", marker="o",
         linewidth=2.5, markersize=7, label="Chinese AIS hours")
ax3.plot(years, merged_full["viirs_idx"].values, color="#e67e22", marker="s",
         linewidth=2.5, markersize=7, label="VIIRS dark rate")
ax3.plot(years, merged_full["total_dark_idx"].values, color="#2c3e50", marker="^",
         linewidth=2.5, markersize=7, label="Total dark det (SAR+S2)")
ax3.axhline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
ax3.set_ylabel("Index (2017 = 100)", fontsize=19)
ax3.set_title("C. Indexed Growth (2017 = 100)", fontsize=19, fontweight="bold")
ax3.set_xticks(years)
ax3.set_xticklabels(years, fontsize=19, rotation=45)
ax3.legend(fontsize=19, loc="upper left", framealpha=0.9)
ax3.grid(True, alpha=0.2)

# Growth annotations
ax3.text(0.98, 0.55,
         f"CHN AIS: {growth_factor:.0f}x\n"
         f"VIIRS rate: {merged_full['viirs_rate'].iloc[-1]/merged_full['viirs_rate'].iloc[0]:.1f}x\n"
         f"Dark det: {merged_full['total_dark_det'].iloc[-1]/merged_full['total_dark_det'].iloc[0]:.1f}x",
         transform=ax3.transAxes, ha="right", va="top", fontsize=19,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef9e7", edgecolor="gray", alpha=0.9))

fig.suptitle("Guinea EEZ: Chinese AIS Fleet Expansion and Dark Fishing Growth (2017\u20132024)",
             fontsize=23, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(ROOT / "intro" / "fig_guinea_dark_ais_parallel.png", dpi=200, bbox_inches="tight")
print(f"Saved: intro/fig_guinea_dark_ais_parallel.png")

# ── 6. Seasonal comparison figure ─────────────────────────────────────────────

fig2, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

for yr, color, marker in [(earliest_full_year, "#2c3e50", "o"),
                           (latest_full_year, "#e67e22", "s")]:
    subset = monthly_compare[monthly_compare["year"] == yr].sort_values("month")
    ax_s1.plot(subset["month"], subset["sar_dark_det"], color=color, marker=marker,
               linewidth=2, markersize=6, label=str(yr))
    ax_s2.plot(subset["month"], subset["total_dark"], color=color, marker=marker,
               linewidth=2, markersize=6, label=str(yr))

ax_s1.set_title("SAR Dark Fishing Detections by Month", fontsize=19)
ax_s1.set_xlabel("Month")
ax_s1.set_ylabel("SAR dark fishing detections")
ax_s1.set_xticks(range(1, 13))
ax_s1.legend(fontsize=19)
ax_s1.grid(True, alpha=0.3)

ax_s2.set_title("Total Dark Detections (SAR + S2) by Month", fontsize=19)
ax_s2.set_xlabel("Month")
ax_s2.set_ylabel("Total dark detections")
ax_s2.set_xticks(range(1, 13))
ax_s2.legend(fontsize=19)
ax_s2.grid(True, alpha=0.3)

fig2.suptitle(f"Guinea: Monthly Dark Fishing Seasonality ({earliest_full_year} vs {latest_full_year})",
              fontsize=20, fontweight="bold", y=1.02)
fig2.tight_layout()
fig2.savefig(ROOT / "intro" / "fig_guinea_dark_seasonality.png", dpi=200, bbox_inches="tight")
print(f"Saved: intro/fig_guinea_dark_seasonality.png")

print()
print("=" * 70)
print("DONE")
print("=" * 70)
