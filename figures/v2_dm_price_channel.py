"""
V2-only price channel figure, single axis.

Three bars side by side (Catch, Price, Revenue) on a shared y-axis,
showing beta_3 (DFI x IUU-target) from Section 5 Table 1 Panel A
(directly measured prices, 58 EEZs / 27 countries).
"""
import os
import matplotlib.pyplot as plt

# ── Panel A: directly measured prices (main.pdf §5 Table 1) ─────
outcomes = ["Catch", "Price", "Revenue"]
betas    = [-2.070, +0.448, -1.626]
ses      = [ 0.650,  0.179,  0.658]

# single harmonious color — deep navy for all three bars
NAVY       = "#1F4E79"
INK        = "#111111"
SUBTLE     = "#6B6B6B"
GRID       = "#ECECEC"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CFCFCF",
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": SUBTLE,
    "axes.titleweight": "bold",
})

# wide 16:9-friendly canvas with room for each bar to breathe
fig, ax = plt.subplots(figsize=(12.0, 6.4))
fig.patch.set_facecolor("white")
fig.subplots_adjust(left=0.11, right=0.97, top=0.82, bottom=0.14)

# wide spacing between bars (x spans 0→6 with bars at 1, 3, 5)
x  = [1, 3, 5]
ci = [1.96 * s for s in ses]

bars = ax.bar(
    x, betas,
    width=1.05,
    color=NAVY,
    edgecolor="white",
    linewidth=1.5,
    zorder=3,
)

ax.errorbar(
    x, betas, yerr=ci,
    fmt="none", ecolor=INK,
    capsize=12, capthick=1.8, elinewidth=1.8,
    zorder=4,
)

# zero reference line
ax.axhline(0, color="#2B2B2B", lw=1.2, zorder=2)

# y-axis bounds with breathing room
lo = min(b - c for b, c in zip(betas, ci)) - 0.55
hi = max(b + c for b, c in zip(betas, ci)) + 0.65
ax.set_ylim(lo, hi)
ax.set_xlim(0, 6)

# x-tick labels (large, readable at 10 ft)
ax.set_xticks(x)
ax.set_xticklabels(
    [f"log({o})" for o in outcomes],
    fontsize=20, fontweight="bold", color=INK,
)
ax.tick_params(axis="x", length=0, pad=14)
ax.tick_params(axis="y", labelsize=14, length=0, pad=6)

# y-axis label
ax.set_ylabel(
    r"$\hat\beta_3$  (DFI $\times$ IUU-target species)",
    fontsize=16, color=INK, labelpad=14,
)

# subtle horizontal gridlines
ax.yaxis.grid(True, color=GRID, lw=1.0, zorder=0)
ax.set_axisbelow(True)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#BFBFBF")
ax.spines["bottom"].set_color("#BFBFBF")

# title + subtitle, left-anchored above the plot
fig.text(
    0.11, 0.92,
    "Price Channel DD — Directly Measured Prices",
    fontsize=22, fontweight="bold", color=INK, ha="left", va="bottom",
)
fig.text(
    0.11, 0.88,
    "58 EEZs   •   27 countries   •   Section 5, Panel A",
    fontsize=13, color=SUBTLE, ha="left", va="bottom",
)

out_dir = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(out_dir, "v2_dm_price_channel.png")
plt.savefig(out, dpi=220, facecolor="white")
print(f"wrote {out}")
