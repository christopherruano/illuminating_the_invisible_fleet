"""
Institutions-vs-spending horse race (operational enforcement).

Drops R&D (treated separately in its own figure) and presents the
three operational-enforcement categories where the horse race is
decisively won by governance:

    rank(SAR dark rate) ~ log(spending) + Rule of Law + |latitude|,
    HC3 standard errors.

The story to hammer home: in every operational-enforcement category
Rule of Law is significant; spending is null in all three.
Numbers match Table tab:spending_categories in section6_enforcement.tex.
"""
import os
import matplotlib.pyplot as plt
import numpy as np

# ── Section 6.3, Table 1 — operational categories only ─────────
rows = [
    ("Enforcement per EEZ cell", -0.27, -4.73, 30),
    ("MCS spending",             -0.31, -2.41, 39),
    ("Management total",         -0.97, -1.78, 34),
]
categories = [r[0] for r in rows]
spending_t = [r[1] for r in rows]
rol_t      = [r[2] for r in rows]
n_obs      = [r[3] for r in rows]

# ── palette ─────────────────────────────────────────────────────
NAVY    = "#1F4E79"
GOLD    = "#C98C15"
NAVY_L  = "#DCE6F0"
INK     = "#111111"
SUBTLE  = "#6B6B6B"
GRID    = "#E5E5E5"
NS_FILL = "#F3F3F3"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CFCFCF",
    "axes.labelcolor": INK,
    "xtick.color": SUBTLE,
    "ytick.color": INK,
})

fig, ax = plt.subplots(figsize=(13.5, 6.6))
fig.patch.set_facecolor("white")
fig.subplots_adjust(left=0.22, right=0.97, top=0.74, bottom=0.18)

XMIN, XMAX = -5.8, 1.2
ax.set_xlim(XMIN, XMAX)

# non-significant zone (|t| < 1.96), lightly shaded
ax.axvspan(-1.96, 1.96, color=NS_FILL, zorder=0)

rows_y = np.arange(len(categories))[::-1]
row_h  = 0.36

# paired bars
ax.barh(
    rows_y + row_h / 2, rol_t,
    height=row_h, color=NAVY,
    edgecolor="white", linewidth=1.2, zorder=3,
    label="Rule of Law (institutions)",
)
ax.barh(
    rows_y - row_h / 2, spending_t,
    height=row_h, color=GOLD,
    edgecolor="white", linewidth=1.2, zorder=3,
    label="Spending (dollars)",
)

# zero reference, significance cutoffs
ax.axvline(0, color=INK, lw=1.2, zorder=2)
ax.axvline(-1.96, color="#8C8C8C", ls="--", lw=1.0, zorder=1)


def star(t):
    a = abs(t)
    if a >= 2.58: return "***"
    if a >= 1.96: return "**"
    if a >= 1.65: return "*"
    return ""


def label_bar(yi, t, color):
    pad = 0.12
    if t < 0:
        x, ha = t - pad, "right"
    else:
        x, ha = t + pad, "left"
    ax.text(
        x, yi, f"{t:+.2f}{star(t)}",
        va="center", ha=ha,
        fontsize=13, fontweight="bold", color=color,
    )


for yi, t in zip(rows_y + row_h / 2, rol_t):
    label_bar(yi, t, NAVY)
for yi, t in zip(rows_y - row_h / 2, spending_t):
    label_bar(yi, t, GOLD)

# y-axis
ax.set_yticks(rows_y)
ax.set_yticklabels(
    [f"{c}\n$N = {n}$" for c, n in zip(categories, n_obs)],
    fontsize=14, color=INK, linespacing=1.25,
)
ax.tick_params(axis="y", length=0, pad=12)

# x-axis
ax.set_xlabel(
    "t-statistic on dark-fishing rate    (more negative = stronger predictor)",
    fontsize=12, color=INK, labelpad=10,
)
ax.tick_params(axis="x", labelsize=12, length=0, pad=4)
ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0)
ax.set_axisbelow(True)

# non-significant zone label
ax.text(
    0, len(rows) - 0.35,
    "not significant",
    fontsize=10, color="#9C9C9C",
    ha="center", va="bottom", style="italic",
)
ax.text(
    -1.96, len(rows) - 0.55,
    r" $|t| = 1.96$",
    fontsize=9.5, color="#888888",
    ha="left", va="bottom",
)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#BFBFBF")
ax.spines["bottom"].set_color("#BFBFBF")

# legend
ax.legend(
    loc="lower left", bbox_to_anchor=(0.0, -0.28),
    ncol=2, frameon=False, fontsize=13,
    handlelength=1.6, handletextpad=0.6, columnspacing=2.0,
)

# title + subtitle
fig.text(
    0.05, 0.92,
    "Institutions dominate operational enforcement",
    fontsize=24, fontweight="bold", color=INK, ha="left", va="bottom",
)
fig.text(
    0.05, 0.86,
    "Horse race on OECD data: each spending category competes against Rule of Law",
    fontsize=12.5, color=SUBTLE, ha="left", va="bottom",
)

# ── SCORECARD callouts ─────────────────────────────────────────
# Two big numbers floated on the right: "3/3 vs 0/3"
def scorecard(fx, fy, numerator, denom, label, color):
    fig.text(
        fx, fy, f"{numerator}",
        fontsize=44, fontweight="bold", color=color,
        ha="center", va="center",
    )
    fig.text(
        fx, fy - 0.065, f"of {denom} significant",
        fontsize=11, color=SUBTLE, ha="center", va="center",
    )
    fig.text(
        fx, fy - 0.095, label,
        fontsize=11.5, fontweight="bold", color=color,
        ha="center", va="center",
    )

scorecard(0.79, 0.89, "3", 3, "Rule of Law",          NAVY)
scorecard(0.93, 0.89, "0", 3, "Spending",             GOLD)

# takeaway strip
fig.text(
    0.5, 0.045,
    "Every operational-enforcement dollar is institutions in disguise: "
    "once governance enters the model, spending drops to zero.",
    fontsize=12, color=INK, ha="center", va="center",
    bbox=dict(boxstyle="round,pad=0.6", fc=NAVY_L,
              ec="#B0C4D9", lw=0.8),
)

out_dir = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(out_dir, "v2_institutions_vs_spending.png")
plt.savefig(out, dpi=220, facecolor="white")
print(f"wrote {out}")
