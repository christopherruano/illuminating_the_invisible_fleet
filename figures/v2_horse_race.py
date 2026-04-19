"""
Institutions vs. spending horse race — combined with R&D exception.

Three rows from Section 6, Table 1 (Management dropped — weakest row).
Each row regresses rank(SAR dark rate) on one spending category and
Rule of Law (HC3 errors, |latitude| control):

    Enforcement per EEZ cell  :  RoL  -4.73***   Spending  -0.27
    MCS spending               :  RoL  -2.41**    Spending  -0.31
    R&D spending               :  RoL  -1.13      Spending  -2.02*   ← flip

R&D is the only category where the pattern reverses and spending wins.
"""
import os
import matplotlib.pyplot as plt
import numpy as np

# ── rows ────────────────────────────────────────────────────────
# Rows 1, 3, 4 from Section 6, Table 1 (Management dropped — weakest).
# Row 2 (Total enforcement) from Section 6.2 prose / horse-race replication.
rows = [
    ("Enforcement per EEZ cell", -0.27, -4.73, False),
    ("Total enforcement $",      -0.85, -3.88, False),
    ("MCS spending",             -0.31, -2.41, False),
    ("R&D spending",             -2.02, -1.13, True),   # the exception
]
categories = [r[0] for r in rows]
spending_t = [r[1] for r in rows]
rol_t      = [r[2] for r in rows]
is_except  = [r[3] for r in rows]

# ── palette ─────────────────────────────────────────────────────
NAVY    = "#1F4E79"
GOLD    = "#C98C15"
INK     = "#111111"
SUBTLE  = "#6B6B6B"
GRID    = "#E5E5E5"
NS_FILL = "#F3F3F3"
HILITE  = "#FFF6D8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CFCFCF",
    "axes.labelcolor": INK,
    "xtick.color": SUBTLE,
    "ytick.color": INK,
})

fig, ax = plt.subplots(figsize=(8.4, 7.6))
fig.patch.set_facecolor("white")
fig.subplots_adjust(left=0.30, right=0.97, top=0.86, bottom=0.18)

XMIN, XMAX = -5.6, 1.0
ax.set_xlim(XMIN, XMAX)

# non-significant zone (|t| < 1.96)
ax.axvspan(-1.96, 1.96, color=NS_FILL, zorder=0)

rows_y = np.arange(len(categories))[::-1]
row_h  = 0.34

# highlight the R&D row
for yi, flag in zip(rows_y, is_except):
    if flag:
        ax.axhspan(yi - 0.5, yi + 0.5, color=HILITE, zorder=0)

# paired bars
ax.barh(
    rows_y + row_h / 2, rol_t,
    height=row_h, color=NAVY, edgecolor="white", linewidth=1.3,
    zorder=3, label="Rule of Law",
)
ax.barh(
    rows_y - row_h / 2, spending_t,
    height=row_h, color=GOLD, edgecolor="white", linewidth=1.3,
    zorder=3, label="Spending",
)

# reference lines
ax.axvline(0, color=INK, lw=1.1, zorder=2)
ax.axvline(-1.96, color="#8C8C8C", ls="--", lw=1.0, zorder=1)


def star(t):
    a = abs(t)
    if a >= 2.58: return "***"
    if a >= 1.96: return "**"
    if a >= 1.65: return "*"
    return ""


def label_bar(yi, t, color):
    pad = 0.13
    x = t - pad if t < 0 else t + pad
    ha = "right" if t < 0 else "left"
    ax.text(x, yi, f"{t:+.2f}{star(t)}",
            va="center", ha=ha,
            fontsize=14, fontweight="bold", color=color)


for yi, t in zip(rows_y + row_h / 2, rol_t):
    label_bar(yi, t, NAVY)
for yi, t in zip(rows_y - row_h / 2, spending_t):
    label_bar(yi, t, GOLD)

# y-axis: category names
ax.set_yticks(rows_y)
ax.set_yticklabels(categories, fontsize=14, color=INK)
ax.tick_params(axis="y", length=0, pad=12)

# x-axis
ax.set_xlabel("t-statistic on dark-fishing rate",
              fontsize=12, color=INK, labelpad=8)
ax.tick_params(axis="x", labelsize=11, length=0, pad=4)
ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0)
ax.set_axisbelow(True)

# (non-sig label suppressed — legend lives in that corner now)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#BFBFBF")
ax.spines["bottom"].set_color("#BFBFBF")

# "the exception" tag on the R&D row (inside the gold band)
exc_y = rows_y[is_except.index(True)]
ax.text(
    XMIN + 0.15, exc_y + 0.34,
    "the exception",
    fontsize=10.5, color="#7A5700", fontweight="bold",
    ha="left", va="bottom", style="italic",
)

# legend (upper right, in the non-sig shaded area)
ax.legend(
    loc="upper right", bbox_to_anchor=(0.99, 0.98),
    ncol=1, frameon=True, fontsize=11,
    handlelength=1.5, handletextpad=0.6,
    facecolor="white", edgecolor="#D5D5D5",
)

# title
fig.text(
    0.05, 0.93,
    "Institutions beat spending — except for R&D",
    fontsize=19, fontweight="bold", color=INK, ha="left", va="bottom",
)

out_dir = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(out_dir, "v2_horse_race.png")
plt.savefig(out, dpi=220, facecolor="white")
print(f"wrote {out}")
