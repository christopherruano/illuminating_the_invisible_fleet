"""
Guinea flag-state breakdown figure for thesis introduction.

Panel 1 (left): Who fishes Guinea's waters? Horizontal bar chart by flag category.
Panel 2 (right): Cross-EEZ comparison of domestic vs foreign fleet composition.

Data: ais_flag_west_africa.parquet (BigQuery GFW AIS fishing effort, 2017-2024)
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ── Load data ────────────────────────────────────────────────────────────────
df = pd.read_parquet("ais_flag_west_africa.parquet")

# ── Color scheme ─────────────────────────────────────────────────────────────
COLOR_CHN   = "#D32F2F"     # red for China
COLOR_ESP   = "#1565C0"     # dark blue for Spain
COLOR_EU    = "#64B5F6"     # lighter blue for other EU
COLOR_DOM   = "#2E7D32"     # green for domestic
COLOR_OTHER = "#9E9E9E"     # gray for other

EU_FLAGS = [
    "ESP", "ITA", "FRA", "DEU", "PRT", "GRC", "NLD", "BEL",
    "IRL", "POL", "LTU", "LVA", "SWE", "DNK",
]

# Only the clean flag counts as "domestic".
# UNKNOWN-XXX variants are ambiguous and fall into "Other",
# consistent with the user-specified domestic percentages.
DOMESTIC_MAP = {
    8472: ["GIN"],
    8369: ["MRT"],
    8371: ["SEN"],
    8390: ["SLE"],
    8400: ["GHA"],
    8465: ["CHL"],
}

EEZ_NAMES = {
    8472: "Guinea",
    8369: "Mauritania",
    8371: "Senegal",
    8390: "Sierra Leone",
    8400: "Ghana",
    8465: "Chile",
}


def categorize_eez(eez_id, flag_hours):
    """Categorize fishing hours into China / Spain / Other EU / Domestic / Other."""
    dom_flags = DOMESTIC_MAP[eez_id]
    chn = flag_hours.get("CHN", 0)
    esp = flag_hours.get("ESP", 0)
    other_eu = sum(flag_hours.get(f, 0) for f in EU_FLAGS if f != "ESP")
    domestic = sum(flag_hours.get(f, 0) for f in dom_flags)
    total = flag_hours.sum()
    other = total - chn - esp - other_eu - domestic
    return {
        "China": chn,
        "Spain": esp,
        "Other EU": other_eu,
        "Domestic": domestic,
        "Other": other,
        "Total": total,
    }


# ── Panel 1 data: Guinea flag breakdown ──────────────────────────────────────
gin = df[df["eez_id"] == 8472]
gin_flag = gin.groupby("flag")["fishing_hours"].sum().sort_values(ascending=False)
gin_cats = categorize_eez(8472, gin_flag)
gin_total = gin_cats["Total"]

panel1_labels = ["China", "Spain", "Other EU", "Guinea", "Other"]
panel1_values = [
    gin_cats["China"],
    gin_cats["Spain"],
    gin_cats["Other EU"],
    gin_cats["Domestic"],
    gin_cats["Other"],
]
panel1_colors = [COLOR_CHN, COLOR_ESP, COLOR_EU, COLOR_DOM, COLOR_OTHER]
panel1_pcts = [100 * v / gin_total for v in panel1_values]


# ── Panel 2 data: Cross-EEZ stacked bars ────────────────────────────────────
eez_data = []
for eez_id in [8390, 8369, 8472, 8371, 8400, 8465]:
    sub = df[df["eez_id"] == eez_id]
    flag_hours = sub.groupby("flag")["fishing_hours"].sum()
    cats = categorize_eez(eez_id, flag_hours)
    total = cats["Total"]
    dom_pct = 100 * cats["Domestic"] / total
    foreign_pct = 100 - dom_pct
    eez_data.append({
        "eez_id": eez_id,
        "name": EEZ_NAMES[eez_id],
        "China": 100 * cats["China"] / total,
        "Spain": 100 * cats["Spain"] / total,
        "Other EU": 100 * cats["Other EU"] / total,
        "Domestic": dom_pct,
        "Other": 100 * cats["Other"] / total,
        "foreign_pct": foreign_pct,
    })

# Sort by foreign percentage (most foreign at top)
eez_df = pd.DataFrame(eez_data).sort_values("foreign_pct", ascending=True)


# ── Build figure ─────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(18, 8),
    gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.35},
)

# ── Panel 1: Guinea flag breakdown (horizontal bar) ─────────────────────────
y_pos = np.arange(len(panel1_labels))
bars = ax1.barh(
    y_pos, panel1_pcts, color=panel1_colors,
    edgecolor="white", linewidth=0.5, height=0.62,
)

for i, (bar, pct, hrs) in enumerate(zip(bars, panel1_pcts, panel1_values)):
    if pct > 12:
        # Label inside bar
        ax1.text(
            bar.get_width() - 1.5, bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            ha="right", va="center", fontsize=28, fontweight="bold", color="white",
        )
    else:
        # Label outside bar
        ax1.text(
            bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            ha="left", va="center", fontsize=25, fontweight="bold",
            color=panel1_colors[i],
        )

ax1.set_yticks(y_pos)
ax1.set_yticklabels(panel1_labels, fontsize=28)
ax1.set_xlabel("Share of AIS fishing hours (%)", fontsize=25)
ax1.set_xlim(0, 70)
ax1.invert_yaxis()
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.tick_params(axis="x", labelsize=25)

# Title + subtitle
ax1.set_title(
    "Who fishes Guinea\u2019s waters?",
    fontsize=31, fontweight="bold", loc="left", pad=18,
)
ax1.text(
    0.0, 1.01,
    f"AIS-visible fleet, 2017\u20132024  |  {gin_total/1e3:,.0f}K fishing hours total",
    transform=ax1.transAxes, fontsize=23, color="#666666", va="bottom",
)


# ── Panel 2: Cross-EEZ stacked horizontal bar ───────────────────────────────
categories = ["China", "Spain", "Other EU", "Other", "Domestic"]
cat_colors = [COLOR_CHN, COLOR_ESP, COLOR_EU, COLOR_OTHER, COLOR_DOM]

y_pos2 = np.arange(len(eez_df))
left = np.zeros(len(eez_df))

for cat, color in zip(categories, cat_colors):
    vals = eez_df[cat].values
    ax2.barh(
        y_pos2, vals, left=left, color=color,
        edgecolor="white", linewidth=0.5, height=0.62, label=cat,
    )
    left += vals

# Annotate each bar
for i, row in enumerate(eez_df.itertuples()):
    dom_pct = row.Domestic
    foreign_pct = row.foreign_pct

    # Domestic percentage label
    if dom_pct > 12:
        # Inside the domestic (green) portion
        ax2.text(
            100 - dom_pct / 2, i,
            f"{dom_pct:.0f}%",
            ha="center", va="center", fontsize=25, fontweight="bold", color="white",
        )
    elif dom_pct > 3:
        # Narrow green bar — label just to the right of it
        ax2.text(
            100.5, i,
            f"{dom_pct:.0f}%",
            ha="left", va="center", fontsize=23, fontweight="bold", color=COLOR_DOM,
        )
    else:
        # Negligible domestic — label outside
        ax2.text(
            100.5, i,
            f"<1%",
            ha="left", va="center", fontsize=23, fontweight="bold", color=COLOR_DOM,
        )

    # Foreign percentage label (left side, white on dark bar)
    if foreign_pct > 50:
        ax2.text(
            1.5, i,
            f"{foreign_pct:.0f}% foreign",
            ha="left", va="center", fontsize=23, color="white", fontstyle="italic",
        )

ax2.set_yticks(y_pos2)
ax2.set_yticklabels(eez_df["name"].values, fontsize=28)
ax2.set_xlabel("Share of AIS fishing hours (%)", fontsize=25)
ax2.set_xlim(0, 107)
ax2.tick_params(axis="x", labelsize=25)
ax2.set_xticks([0, 20, 40, 60, 80, 100])
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# Title + subtitle
ax2.set_title(
    "Fleet composition across EEZs",
    fontsize=31, fontweight="bold", loc="left", pad=18,
)
ax2.text(
    0.0, 1.01,
    "AIS-visible fleet, 2017\u20132024  |  domestic share labeled in green",
    transform=ax2.transAxes, fontsize=23, color="#666666", va="bottom",
)

# Legend below Panel 2
handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white") for c in cat_colors
]
ax2.legend(
    handles, categories,
    loc="lower center", bbox_to_anchor=(0.45, -0.17),
    ncol=5, fontsize=23, frameon=False,
    handlelength=1.2, handletextpad=0.4, columnspacing=1.2,
)

# Panel labels
ax1.text(-0.12, 1.12, "A", transform=ax1.transAxes, fontsize=31, fontweight="bold", va="top")
ax2.text(-0.08, 1.12, "B", transform=ax2.transAxes, fontsize=31, fontweight="bold", va="top")

fig.subplots_adjust(bottom=0.12)
fig.savefig(
    "intro/fig_guinea_flag_breakdown.png",
    dpi=300, bbox_inches="tight", facecolor="white",
)
plt.close()
print("Saved: intro/fig_guinea_flag_breakdown.png")
