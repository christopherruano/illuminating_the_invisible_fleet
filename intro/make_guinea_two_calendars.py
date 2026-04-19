#!/usr/bin/env python3
"""
Create a "Two Calendars" figure for Guinea (EEZ ID 8472):
  - Top panel: AIS vs dark fleet seasonal activity (normalized to peak month)
  - Bottom panel: Dark fleet share by month

Key finding: Both fleets track the same productive season (peak May-Jun,
troughs in Jan and Jul-Aug), but the AIS fleet crashes much harder in
January (to 17% of peak) while the dark fleet only drops to 30%. This
means the dark fleet DOMINATES during the low season -- owning 64% of
activity in Jul and 63% in Jan.

The correlation reveals both fleets follow the same fish.
The asymmetric troughs reveal the dark fleet persists when the legal fleet
withdraws, consistent with distant-water fleets operating on a different
economic calculus.

Output: intro/fig_guinea_two_calendars.png
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Configuration ────────────────────────────────────────────────────────
EEZ_ID = 8472
OUT_PATH = "intro/fig_guinea_two_calendars.png"

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Colors matching Chile figure
AIS_COLOR = "#2b7bba"
AIS_FILL = "#7ec8e3"
DARK_COLOR = "#e07000"
DARK_FILL = "#ffb366"

# ── Load dark fleet data ─────────────────────────────────────────────────
print("Loading cell indices for Guinea (all months)...")
dark_rows = []
for f in sorted(glob.glob("cell_indices_month/cell_indices_*.parquet")):
    df = pd.read_parquet(
        f,
        columns=["eez_id", "month", "n_detect_dark_fishing", "n_scenes"],
        filters=[("eez_id", "==", EEZ_ID)],
    )
    if len(df) > 0:
        dark_rows.append(df)
dark_df = pd.concat(dark_rows, ignore_index=True)
print(f"  Dark fleet: {len(dark_df)} cell-month rows")

# Aggregate: sum detections and scenes per calendar month
dark_monthly = (
    dark_df.groupby("month")
    .agg(dark_det=("n_detect_dark_fishing", "sum"),
         dark_scenes=("n_scenes", "sum"))
    .reindex(range(1, 13), fill_value=0)
)
# Dark detection rate (detections per scene) -- controls for observation effort
dark_monthly["dark_rate"] = dark_monthly["dark_det"] / dark_monthly["dark_scenes"]

# ── Load AIS data ────────────────────────────────────────────────────────
print("Loading AIS data for Guinea...")
ais_df = pd.read_parquet(
    "ais_cell_month_displacement.parquet",
    columns=["eez_id", "month", "ais_fishing_hours"],
    filters=[("eez_id", "==", EEZ_ID)],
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
# Monthly dark share: both series expressed as fraction of their own annual total,
# then share = dark_frac / (dark_frac + ais_frac).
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
# AIS filled area
ax_top.fill_between(
    months, 0, ais_norm.values,
    color=AIS_FILL, alpha=0.5, zorder=1, label="AIS fishing (cooperative fleet)",
)
ax_top.plot(
    months, ais_norm.values,
    color=AIS_COLOR, linewidth=2.2, marker="o", markersize=5, zorder=3,
)

# Dark fleet filled area
ax_top.fill_between(
    months, 0, dark_norm.values,
    color=DARK_FILL, alpha=0.5, zorder=2, label="Dark fishing (uncooperative fleet)",
)
ax_top.plot(
    months, dark_norm.values,
    color=DARK_COLOR, linewidth=2.2, marker="s", markersize=5, zorder=4,
)

# Formatting
ax_top.set_xlim(0.5, 12.5)
ax_top.set_ylim(0, 1.25)
ax_top.set_xticks(x_ticks)
ax_top.set_xticklabels(MONTH_LABELS, fontsize=20)
ax_top.set_ylabel("Activity (fraction of peak month)", fontsize=20)
ax_top.set_title(
    "Guinea: Two Fleets, One Calendar",
    fontsize=24, fontweight="bold", pad=12,
)
ax_top.legend(loc="upper left", fontsize=18, framealpha=0.9)
ax_top.grid(axis="y", alpha=0.2, linewidth=0.5)
ax_top.spines["top"].set_visible(False)
ax_top.spines["right"].set_visible(False)

# ── Annotations on top panel ─────────────────────────────────────────────
# Highlight vertical bands for troughs
ax_top.axvspan(0.5, 1.5, color=DARK_COLOR, alpha=0.07, zorder=0)
ax_top.axvspan(6.5, 8.5, color="#888888", alpha=0.07, zorder=0)

# January: AIS crashes harder than dark fleet
# Both drop, but AIS goes to 0.167 while dark stays at 0.302
# Draw a double-headed arrow between the two values to highlight the gap
jan_ais = ais_norm[1]
jan_dark = dark_norm[1]

# Double-headed arrow showing the gap between AIS and dark in January
ax_top.annotate(
    "",
    xy=(0.75, jan_ais + 0.01), xytext=(0.75, jan_dark - 0.01),
    arrowprops=dict(arrowstyle="<->", color="#cc3333", lw=1.8),
    zorder=5,
)

# CNY annotation on dark
ax_top.annotate(
    "Dark drops to 30%",
    xy=(1, jan_dark), xytext=(2.8, 0.09),
    fontsize=18, color=DARK_COLOR, fontweight="bold",
    ha="center",
    arrowprops=dict(arrowstyle="->", color=DARK_COLOR, lw=1.2),
)

# AIS January annotation
ax_top.annotate(
    "AIS crashes to 17%",
    xy=(1, jan_ais), xytext=(3.2, 0.40),
    fontsize=18, color=AIS_COLOR, fontweight="bold",
    ha="center",
    arrowprops=dict(arrowstyle="->", color=AIS_COLOR, lw=1.2),
)

# Peak season label (May-Jun)
ax_top.annotate(
    "Peak season\n(both fleets)",
    xy=(5.5, 1.0), xytext=(5.5, 1.15),
    fontsize=18, color="#333333", fontweight="bold",
    ha="center",
    arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
)

# Monsoon trough (Jul-Aug)
ax_top.annotate(
    "Monsoon\ntrough",
    xy=(7.5, 0.30),
    xytext=(9.5, 0.08),
    fontsize=18, color="#555555", fontweight="bold",
    ha="center",
    arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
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
        ha="center", va="bottom", fontsize=18, fontweight="bold",
        color=bar_colors[mo_idx],
    )

# Reference line at 50%
ax_bot.axhline(y=0.50, color="#999999", linewidth=0.8, linestyle="--", zorder=1)
ax_bot.text(12.45, 0.505, "50%", fontsize=17, color="#999999", va="bottom", ha="right")

ax_bot.set_xlim(0.5, 12.5)
ax_bot.set_ylim(0, max(dark_share.values) * 1.25)
ax_bot.set_xticks(x_ticks)
ax_bot.set_xticklabels(MONTH_LABELS, fontsize=20)
ax_bot.set_ylabel("Dark fleet share\nof total activity", fontsize=20)
ax_bot.set_title(
    "Who Owns the Water? Dark Fleet Share by Month",
    fontsize=20, fontweight="bold", pad=8,
)
ax_bot.grid(axis="y", alpha=0.15, linewidth=0.5)
ax_bot.spines["top"].set_visible(False)
ax_bot.spines["right"].set_visible(False)
ax_bot.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))

# Highlight bands matching top panel
ax_bot.axvspan(0.5, 1.5, color=DARK_COLOR, alpha=0.07, zorder=0)
ax_bot.axvspan(6.5, 8.5, color="#888888", alpha=0.07, zorder=0)

# Annotate the insight: dark fleet dominates when AIS retreats
peak_share_mo = dark_share.idxmax()
ax_bot.annotate(
    f"Dark fleet dominates\nwhen AIS retreats",
    xy=(peak_share_mo, dark_share[peak_share_mo]),
    xytext=(peak_share_mo + 2.2, dark_share[peak_share_mo] + 0.04),
    fontsize=18, color=DARK_COLOR, fontweight="bold",
    ha="center",
    arrowprops=dict(arrowstyle="->", color=DARK_COLOR, lw=1.2),
)

# Bracket annotation: the middle months have lower dark share
# Use a subtle horizontal bracket/line under the Apr-Jun bars
ax_bot.annotate(
    "AIS reclaims\nshare",
    xy=(5, dark_share[5] + 0.015),
    xytext=(5, dark_share[5] + 0.09),
    fontsize=17, color=AIS_COLOR, fontweight="bold",
    ha="center", va="bottom",
    arrowprops=dict(arrowstyle="->", color=AIS_COLOR, lw=0.8),
)

# Save
os.makedirs("intro", exist_ok=True)
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"\nSaved: {OUT_PATH}")
