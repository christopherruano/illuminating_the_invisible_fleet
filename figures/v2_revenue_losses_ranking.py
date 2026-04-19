"""
Country ranking of estimated annual revenue losses at the dock.

Matches Table tab:revenue_losses in section5_welfare.tex (upper-bound
estimate, directly measured coefficient beta_3 = -1.626 applied to
offshore DFI exposure in each EEZ).
"""
import os
import matplotlib.pyplot as plt

# ── Section 5, Table 2 (top 15 losers) ──────────────────────────
# (country, revenue loss $M/yr, directly-measured-prices flag)
rows = [
    ("Russia",       764, False),
    ("Canada",       573, True),
    ("China",        517, False),
    ("South Korea",  191, True),
    ("Denmark",      152, True),
    ("Malaysia",     147, False),
    ("Japan",        140, True),
    ("Iceland",      124, True),
    ("Peru",         121, False),
    ("Vietnam",      101, False),
    ("Argentina",     98, False),
    ("Philippines",   91, False),
    ("India",         79, False),
    ("Thailand",      62, False),
    ("Chile",         48, False),
]

# rows are already sorted descending; reverse so largest lands on top
rows = list(reversed(rows))
countries = [r[0] for r in rows]
losses    = [r[1] for r in rows]
dm_flags  = [r[2] for r in rows]

# ── palette ─────────────────────────────────────────────────────
NAVY_DARK  = "#1F4E79"   # directly measured (higher confidence)
NAVY_LITE  = "#7FA7C9"   # imputed
INK        = "#111111"
SUBTLE     = "#6B6B6B"
GRID       = "#ECECEC"
bar_colors = [NAVY_DARK if f else NAVY_LITE for f in dm_flags]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CFCFCF",
    "axes.labelcolor": INK,
    "xtick.color": SUBTLE,
    "ytick.color": INK,
})

fig, ax = plt.subplots(figsize=(12.0, 7.4))
fig.patch.set_facecolor("white")
fig.subplots_adjust(left=0.18, right=0.92, top=0.80, bottom=0.10)

y = list(range(len(countries)))

ax.barh(
    y, losses,
    color=bar_colors,
    edgecolor="white",
    linewidth=1.2,
    height=0.72,
    zorder=3,
)

# dollar labels at the end of each bar
for yi, val in zip(y, losses):
    ax.text(
        val + 12, yi,
        f"${val:,}M",
        va="center", ha="left",
        fontsize=13, fontweight="bold", color=INK,
    )

# y-axis: country names
ax.set_yticks(y)
ax.set_yticklabels(countries, fontsize=14, color=INK)
ax.tick_params(axis="y", length=0, pad=8)

# x-axis: dollars
ax.set_xlim(0, max(losses) * 1.22)
ax.set_xlabel("Estimated annual revenue loss (US$ millions)",
              fontsize=13, color=INK, labelpad=10)
ax.tick_params(axis="x", labelsize=11, length=0, pad=4)
ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0)
ax.set_axisbelow(True)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#BFBFBF")
ax.spines["bottom"].set_color("#BFBFBF")

# title + subtitle
fig.text(
    0.18, 0.92,
    "Who bears the loss at the dock",
    fontsize=22, fontweight="bold", color=INK, ha="left", va="bottom",
)
fig.text(
    0.18, 0.88,
    "Top 15 countries by estimated annual revenue loss from dark fishing",
    fontsize=13, color=SUBTLE, ha="left", va="bottom",
)
fig.text(
    0.18, 0.855,
    "Applies the directly-measured species-DD coefficient "
    r"($\hat\beta_3 = -1.626$) to offshore (>100 km) DFI exposure"
    "   •   Section 5, Table 2",
    fontsize=10, color=SUBTLE, ha="left", va="bottom",
)

# legend for shading
legend_y = 0.05
fig.patches.extend([
    plt.Rectangle((0.18, legend_y), 0.018, 0.022, transform=fig.transFigure,
                  facecolor=NAVY_DARK, edgecolor="none"),
    plt.Rectangle((0.38, legend_y), 0.018, 0.022, transform=fig.transFigure,
                  facecolor=NAVY_LITE, edgecolor="none"),
])
fig.text(0.205, legend_y + 0.011,
         "Directly measured prices",
         fontsize=10.5, color=INK, va="center", ha="left")
fig.text(0.405, legend_y + 0.011,
         "Imputed prices (CPD)",
         fontsize=10.5, color=INK, va="center", ha="left")

out_dir = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(out_dir, "v2_revenue_losses_ranking.png")
plt.savefig(out, dpi=220, facecolor="white")
print(f"wrote {out}")
