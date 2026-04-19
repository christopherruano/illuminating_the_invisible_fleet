#!/usr/bin/env python3
"""
Create a "Two Calendars" figure for Chile (EEZ IDs 8465, 22756):
  - Top panel: AIS vs dark fleet seasonal activity (normalized to peak month)
  - Bottom panel: Dark fleet share by month

Key finding: The Chilean domestic fleet peaks May-Jun, while the offshore dark
fleet peaks Jul-Aug (squid season). Dark fleet returns to China in Jan-Feb (CNY),
creating a Christmas trough in AIS and a separate dark fleet trough.

Output: intro/fig_chile_two_calendars.png
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Configuration ────────────────────────────────────────────────────────
CHILE_MAIN = 8465
CHILE_ISLAS = 22756
EEZ_IDS = [CHILE_MAIN, CHILE_ISLAS]
OUT_PATH = "intro/fig_chile_two_calendars.png"
OFFSHORE_KM = 100  # dark fleet = offshore detections only

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Colors matching Guinea figure
AIS_COLOR = "#2b7bba"
AIS_FILL = "#7ec8e3"
DARK_COLOR = "#e07000"
DARK_FILL = "#ffb366"

# ── Load dark fleet data ─────────────────────────────────────────────────
print("Loading cell indices for Chile (all months)...")
dark_rows = []
for f in sorted(glob.glob("cell_indices_month/cell_indices_*.parquet")):
    df = pd.read_parquet(
        f,
        columns=["eez_id", "month", "n_detect_dark_fishing", "n_scenes",
                 "distance_to_shore_km"],
        filters=[("eez_id", "in", EEZ_IDS)],
    )
    if len(df) > 0:
        dark_rows.append(df)
dark_df = pd.concat(dark_rows, ignore_index=True)

# Offshore filter for dark fleet
dark_df = dark_df[dark_df["distance_to_shore_km"] >= OFFSHORE_KM]
print(f"  Dark fleet (offshore ≥{OFFSHORE_KM}km): {len(dark_df)} cell-month rows")

# Aggregate: sum detections and scenes per calendar month
dark_monthly = (
    dark_df.groupby("month")
    .agg(dark_det=("n_detect_dark_fishing", "sum"),
         dark_scenes=("n_scenes", "sum"))
    .reindex(range(1, 13), fill_value=0)
)
dark_monthly["dark_rate"] = dark_monthly["dark_det"] / dark_monthly["dark_scenes"].clip(lower=1)

# ── Load AIS data ────────────────────────────────────────────────────────
print("Loading AIS data for Chile...")
ais_df = pd.read_parquet(
    "ais_cell_month_displacement.parquet",
    columns=["eez_id", "month", "ais_fishing_hours"],
    filters=[("eez_id", "in", EEZ_IDS)],
)
print(f"  AIS fleet: {len(ais_df)} cell-month rows")

ais_monthly = (
    ais_df.groupby("month")["ais_fishing_hours"]
    .sum()
    .reindex(range(1, 13), fill_value=0)
)

# ── Normalize to peak month = 1.0 ───────────────────────────────────────
ais_norm = ais_monthly / ais_monthly.max()
dark_norm = dark_monthly["dark_rate"] / dark_monthly["dark_rate"].max()

print("\nNormalized seasonal profiles:")
for mo in range(1, 13):
    print(f"  {MONTH_LABELS[mo-1]:>3s}: AIS={ais_norm[mo]:.3f}  Dark={dark_norm[mo]:.3f}")

# ── Compute dark fleet share ─────────────────────────────────────────────
annual_dark_det = dark_monthly["dark_det"].sum()
annual_ais_hrs = ais_monthly.sum()

dark_frac_monthly = dark_monthly["dark_det"] / annual_dark_det
ais_frac_monthly = ais_monthly / annual_ais_hrs
dark_share = dark_frac_monthly / (dark_frac_monthly + ais_frac_monthly)

print("\nDark fleet share by month:")
for mo in range(1, 13):
    print(f"  {MONTH_LABELS[mo-1]:>3s}: {dark_share[mo]:.1%}")

# ── Figure ───────────────────────────────────────────────────────────────
print("\nCreating figure...")
fig, (ax_top, ax_bot) = plt.subplots(
    2, 1,
    figsize=(14, 10.5),
    gridspec_kw={"height_ratios": [2, 1], "hspace": 0.32},
    facecolor="white",
)

months = np.arange(1, 13)
x_ticks = np.arange(1, 13)

# ── Top panel: Two fleet seasonal profiles ───────────────────────────────
ax_top.fill_between(
    months, 0, ais_norm.values,
    color=AIS_FILL, alpha=0.5, zorder=1, label="AIS fishing (Chilean fleet)",
)
ax_top.plot(
    months, ais_norm.values,
    color=AIS_COLOR, linewidth=2.2, marker="o", markersize=5, zorder=3,
)

ax_top.fill_between(
    months, 0, dark_norm.values,
    color=DARK_FILL, alpha=0.5, zorder=2, label="Dark fishing >100km (foreign fleet)",
)
ax_top.plot(
    months, dark_norm.values,
    color=DARK_COLOR, linewidth=2.2, marker="s", markersize=5, zorder=4,
)

ax_top.set_xlim(0.5, 12.5)
ax_top.set_ylim(0, 1.25)
ax_top.set_xticks(x_ticks)
ax_top.set_xticklabels(MONTH_LABELS, fontsize=19)
ax_top.set_ylabel("Activity (fraction of peak month)", fontsize=19)
ax_top.set_title(
    "(a)  Chile: Two Fleets, Two Calendars",
    fontsize=21, fontweight="bold", pad=12, loc="left",
)
ax_top.legend(loc="upper left", fontsize=15, framealpha=0.9)
ax_top.grid(axis="y", alpha=0.2, linewidth=0.5)
ax_top.spines["top"].set_visible(False)
ax_top.spines["right"].set_visible(False)

# ── Annotations on top panel ─────────────────────────────────────────────
# Chilean fleet peak
ais_peak_mo = int(ais_norm.idxmax())
ax_top.annotate(
    "Chilean fleet\npeak",
    xy=(ais_peak_mo, ais_norm[ais_peak_mo]),
    xytext=(ais_peak_mo - 1.5, 1.12),
    fontsize=15, color=AIS_COLOR, fontweight="bold", ha="center",
    arrowprops=dict(arrowstyle="->", color=AIS_COLOR, lw=1.2),
)

# Dark fleet peak (squid season)
dark_peak_mo = int(dark_norm.idxmax())
ax_top.annotate(
    "Dark fleet\npeak (squid\nseason)",
    xy=(dark_peak_mo, dark_norm[dark_peak_mo]),
    xytext=(dark_peak_mo + 1.5, 1.08),
    fontsize=15, color=DARK_COLOR, fontweight="bold", ha="center",
    arrowprops=dict(arrowstyle="->", color=DARK_COLOR, lw=1.2),
)


# ── Bottom panel: Dark fleet share bars ──────────────────────────────────
bar_colors = []
for mo in months:
    if dark_share[mo] >= 0.55:
        bar_colors.append(DARK_COLOR)
    elif dark_share[mo] >= 0.50:
        bar_colors.append("#d48830")
    else:
        bar_colors.append(AIS_COLOR)

bars = ax_bot.bar(
    months, dark_share.values,
    color=bar_colors, alpha=0.85, width=0.7, zorder=2,
    edgecolor="white", linewidth=0.5,
)

# Add percentage labels on bars
for mo_idx, mo in enumerate(months):
    val = dark_share[mo]
    ax_bot.text(
        mo, val + 0.010, f"{val:.0%}",
        ha="center", va="bottom", fontsize=16, fontweight="bold",
        color=bar_colors[mo_idx],
    )

# Reference line at 50%
ax_bot.axhline(y=0.50, color="#999999", linewidth=0.8, linestyle="--", zorder=1)
ax_bot.text(12.45, 0.505, "50%", fontsize=15, color="#999999", va="bottom", ha="right")

ax_bot.set_xlim(0.5, 12.5)
ax_bot.set_ylim(0, max(dark_share.values) * 1.25)
ax_bot.set_xticks(x_ticks)
ax_bot.set_xticklabels(MONTH_LABELS, fontsize=19)
ax_bot.set_ylabel("Dark fleet share\nof total activity", fontsize=19)
ax_bot.set_title(
    "(b)  Who Owns the Water? Dark Fleet Share by Month",
    fontsize=21, fontweight="bold", pad=8, loc="left",
)
ax_bot.grid(axis="y", alpha=0.15, linewidth=0.5)
ax_bot.spines["top"].set_visible(False)
ax_bot.spines["right"].set_visible(False)
ax_bot.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))

# Annotate peak dark share months
peak_share_mo = int(dark_share.idxmax())
if dark_share[peak_share_mo] > 0.50:
    ax_bot.annotate(
        "Jul-Aug: Dark fleet\ndominates offshore",
        xy=(peak_share_mo, dark_share[peak_share_mo]),
        xytext=(peak_share_mo + 2.2, dark_share[peak_share_mo] + 0.04),
        fontsize=15, color=DARK_COLOR, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=DARK_COLOR, lw=1.2),
    )

# Save
os.makedirs("intro", exist_ok=True)
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"\nSaved: {OUT_PATH}")
