"""
Philippines holiday test — two-panel bar chart for thesis.

Panel A: All dark cells (domestic + foreign mix) — both Dec and Jan dip
Panel B: >100 km only (foreign fleet) — Dec vanishes, CNY persists

Output: intro/fig_holiday_test_bars.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT = ROOT / "intro" / "fig_holiday_test_bars.png"

# ── Colors (light academic scheme) ────────────────────────────────────
BG = "#ffffff"
TEXT_DARK = "#1a1a1a"
TEXT_MID = "#555555"
CHRISTMAS_COLOR = "#c0392b"   # red for December (Christmas)
OTHER_COLOR = "#5b9bd5"       # blue for all other months
BAR_EDGE = "#ffffff"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "figure.facecolor": BG,
    "text.color": TEXT_DARK,
    "axes.facecolor": "#f8f9fa",
    "axes.labelcolor": TEXT_DARK,
    "axes.edgecolor": "#cccccc",
    "xtick.color": TEXT_MID,
    "ytick.color": TEXT_MID,
    "grid.color": "#dddddd",
    "grid.alpha": 0.5,
})

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ── Load data ─────────────────────────────────────────────────────────
print("Loading data...")
dfi = pd.read_parquet(ROOT / "dfi_eez_month.parquet")
phl = dfi[dfi["eez_id"] == 8322].copy()

print(f"Columns: {list(phl.columns)}")
print(f"Available min_dist values: {sorted(phl['min_dist'].unique())}")


def seasonal_profile(df):
    """Compute % deviation from annual mean by month."""
    monthly = df.groupby("month")["sar_rate"].mean()
    annual_mean = monthly.mean()
    if annual_mean == 0:
        return monthly * 0
    pct_dev = (monthly - annual_mean) / annual_mean * 100
    return pct_dev


# Within 100 km (coastal, domestic+foreign mix) vs outside 100 km (foreign only)
# min_dist==0 means "all cells"; min_dist==100 means ">100km only"
# For "within 100km" we subtract: all - offshore
all_cells = phl[phl["min_dist"] == 0]
offshore = phl[phl["min_dist"] == 100]

# Build a within-100km subset by subtracting offshore counts from all
# Merge on year/month to get paired observations
merged = all_cells.merge(offshore[["year", "month", "sar_detections", "sar_scenes", "n_cells"]],
                         on=["year", "month"], suffixes=("", "_off"))
merged["sar_detections_near"] = merged["sar_detections"] - merged["sar_detections_off"]
merged["sar_scenes_near"] = merged["sar_scenes"] - merged["sar_scenes_off"]
merged["n_cells_near"] = merged["n_cells"] - merged["n_cells_off"]
# Compute rate for the near-shore subset
merged["sar_rate_near"] = np.where(merged["sar_scenes_near"] > 0,
                                    merged["sar_detections_near"] / merged["sar_scenes_near"],
                                    0)

prof_near = merged.groupby("month")["sar_rate_near"].mean()
annual_mean_near = prof_near.mean()
prof_near = (prof_near - annual_mean_near) / annual_mean_near * 100

prof_off = seasonal_profile(offshore)

n_cells_near = int(merged["n_cells_near"].mean()) if "n_cells_near" in merged.columns else "?"
n_cells_off = int(offshore["n_cells"].mean()) if "n_cells" in offshore.columns else "?"

# Print profiles
for label, prof in [("Within 100km", prof_near), ("Offshore >100km", prof_off)]:
    print(f"\n{label}:")
    for m in range(1, 13):
        print(f"  {MONTH_NAMES[m-1]}: {prof[m]:+.1f}%")


# ── Plot helper ───────────────────────────────────────────────────────
def plot_panel(ax, profile, title, subtitle):
    months = range(1, 13)
    vals = [profile[m] for m in months]

    colors = []
    for m in months:
        if m == 12:
            colors.append(CHRISTMAS_COLOR)
        else:
            colors.append(OTHER_COLOR)

    ax.bar(range(12), vals, color=colors, edgecolor=BAR_EDGE,
           linewidth=0.5, width=0.75, zorder=3)

    ax.axhline(0, color=TEXT_MID, linewidth=0.8, zorder=2)
    ax.set_xticks(range(12))
    ax.set_xticklabels(MONTH_NAMES, fontsize=12)
    ax.set_ylabel("% Deviation from Annual Mean", fontsize=13)
    ax.grid(axis="y", linewidth=0.3, zorder=1)

    ax.set_title(f"{title}\n{subtitle}",
                 fontsize=14, fontweight="bold", color=TEXT_DARK,
                 loc="center", pad=10)

    return vals


# ── Build figure ──────────────────────────────────────────────────────
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))

# Panel A — within 100 km (coastal)
vals_a = plot_panel(ax_a, prof_near, "(a)  Within 100 km",
                    "domestic + foreign mix")

# Panel B — beyond 100 km (offshore, foreign fleet)
vals_b = plot_panel(ax_b, prof_off, "(b)  Beyond 100 km",
                    "foreign fleet only")

# Independent y-axis limits per panel (different scales)
y_pad = 5
ax_a.set_ylim(min(vals_a) - y_pad, max(vals_a) + y_pad)
ax_b.set_ylim(min(vals_b) - y_pad, max(vals_b) + y_pad)
ax_a.tick_params(labelsize=11)
ax_b.tick_params(labelsize=11)

# Legend
legend_elements = [
    Patch(facecolor=CHRISTMAS_COLOR, label="December (Christmas)"),
    Patch(facecolor=OTHER_COLOR, label="All other months"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=2,
           fontsize=13, framealpha=0.95, facecolor="white",
           edgecolor="#cccccc", labelcolor=TEXT_DARK,
           bbox_to_anchor=(0.5, 0.0))

fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.12, wspace=0.22)
fig.savefig(OUT, dpi=250, bbox_inches="tight", facecolor=BG)
print(f"\nSaved: {OUT}")
print(f"Size: {OUT.stat().st_size / 1024:.0f} KB")
