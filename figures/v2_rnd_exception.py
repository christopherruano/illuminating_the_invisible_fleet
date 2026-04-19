"""
R&D is the exception to the institutions-beat-spending rule.

Contrasts two horse races from Table tab:spending_categories:

    Operational (representative: MCS):   Rule of Law t=-2.41**,
                                         MCS t=-0.31  (institutions win)

    R&D:                                  R&D t=-2.02*,
                                         Rule of Law t=-1.13  (dollars win)

Also displays the pairwise correlation between log(R&D) and Rule of
Law on the OECD sample (r=0.09, N=30) to show that R&D is not just
governance in disguise: a different identifying variation survives.
"""
import os
import matplotlib.pyplot as plt

NAVY   = "#1F4E79"
GOLD   = "#C98C15"
INK    = "#111111"
SUBTLE = "#6B6B6B"
NS_FILL = "#F3F3F3"
GRID    = "#E5E5E5"
GOLD_L  = "#FFF6D8"
NAVY_L  = "#EEF3F8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CFCFCF",
    "axes.labelcolor": INK,
    "xtick.color": SUBTLE,
    "ytick.color": INK,
})

fig = plt.figure(figsize=(13.8, 7.2))
fig.patch.set_facecolor("white")

gs = fig.add_gridspec(
    1, 2, width_ratios=[1, 1], wspace=0.32,
    left=0.06, right=0.97, top=0.74, bottom=0.28,
)
ax_L = fig.add_subplot(gs[0, 0])
ax_R = fig.add_subplot(gs[0, 1])

# ── common axis settings ───────────────────────────────────────
XMIN, XMAX = -5.5, 1.0
for ax in (ax_L, ax_R):
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(-0.6, 1.6)
    ax.axvspan(-1.96, 1.96, color=NS_FILL, zorder=0)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    ax.axvline(-1.96, color="#8C8C8C", ls="--", lw=1.0, zorder=1)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=12, length=0, pad=4)
    ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#BFBFBF")
    ax.spines["bottom"].set_color("#BFBFBF")


def star(t):
    a = abs(t)
    if a >= 2.58: return "***"
    if a >= 1.96: return "**"
    if a >= 1.65: return "*"
    return ""


def draw_pair(ax, top_label, top_t, bot_label, bot_t,
              top_color, bot_color):
    ax.barh([1], [top_t], height=0.55, color=top_color,
            edgecolor="white", linewidth=1.3, zorder=3)
    ax.barh([0], [bot_t], height=0.55, color=bot_color,
            edgecolor="white", linewidth=1.3, zorder=3)
    # bar labels (outside)
    for y, t, c in [(1, top_t, top_color), (0, bot_t, bot_color)]:
        pad = 0.12
        if t < 0:
            x, ha = t - pad, "right"
        else:
            x, ha = t + pad, "left"
        ax.text(x, y, f"{t:+.2f}{star(t)}",
                va="center", ha=ha,
                fontsize=14, fontweight="bold", color=c)
    # left-side variable labels
    ax.text(XMIN + 0.05, 1, top_label, va="center", ha="left",
            fontsize=13, color=INK, fontweight="bold")
    ax.text(XMIN + 0.05, 0, bot_label, va="center", ha="left",
            fontsize=13, color=INK, fontweight="bold")


# ── Left panel: operational (MCS representative) ──────────────
draw_pair(
    ax_L,
    "Rule of Law",     -2.41,
    "MCS spending",    -0.31,
    NAVY, GOLD,
)
ax_L.text(
    0.5, 1.02,
    "Operational enforcement",
    transform=ax_L.transAxes, fontsize=17, fontweight="bold",
    color=INK, ha="center", va="bottom",
)
ax_L.text(
    0.5, 0.97,
    "(MCS horse race, OECD $N=39$)",
    transform=ax_L.transAxes, fontsize=10.5, color=SUBTLE,
    ha="center", va="top",
)
ax_L.text(
    0.5, -0.33,
    "Institutions dominate   •   spending drops out",
    transform=ax_L.transAxes, fontsize=12, color=NAVY,
    fontweight="bold", ha="center", va="top",
    bbox=dict(boxstyle="round,pad=0.45", fc=NAVY_L,
              ec="#B0C4D9", lw=0.8),
)

# ── Right panel: R&D exception ────────────────────────────────
draw_pair(
    ax_R,
    "Rule of Law",     -1.13,
    "R&D spending",    -2.02,
    "#B8B8B8", GOLD,           # flip: RoL gray (it's the loser here)
)
ax_R.text(
    0.5, 1.02,
    "R&D: the exception",
    transform=ax_R.transAxes, fontsize=17, fontweight="bold",
    color=INK, ha="center", va="bottom",
)
ax_R.text(
    0.5, 0.97,
    "(R&D horse race, OECD $N=29$)",
    transform=ax_R.transAxes, fontsize=10.5, color=SUBTLE,
    ha="center", va="top",
)
ax_R.text(
    0.5, -0.33,
    "Dollars win   •   Rule of Law drops out",
    transform=ax_R.transAxes, fontsize=12, color="#7A5700",
    fontweight="bold", ha="center", va="top",
    bbox=dict(boxstyle="round,pad=0.45", fc=GOLD_L,
              ec="#E3C56A", lw=0.8),
)

# ── Shared x-label ─────────────────────────────────────────────
fig.text(
    0.5, 0.22,
    "t-statistic on dark-fishing rate    (more negative = stronger predictor)",
    fontsize=11.5, color=SUBTLE, ha="center", va="center",
)

# ── Title block ────────────────────────────────────────────────
fig.text(
    0.05, 0.92,
    "R&D is the one exception — and it\u2019s not institutions in disguise",
    fontsize=22, fontweight="bold", color=INK, ha="left", va="bottom",
)
fig.text(
    0.05, 0.875,
    "In the three operational categories, governance wins the horse race. "
    "For R&D, the pattern flips: dollars survive and institutions drop out.",
    fontsize=12.5, color=SUBTLE, ha="left", va="bottom",
)

# ── Orthogonality callout ─────────────────────────────────────
fig.text(
    0.5, 0.07,
    r"log(R&D spending)  vs  Rule of Law:   $r = +0.09$   "
    "— R&D is orthogonal to governance   •   Section 6, Table 1",
    fontsize=11, color=INK, ha="center", va="center",
    bbox=dict(boxstyle="round,pad=0.5", fc="#F7F7F7",
              ec="#D5D5D5", lw=0.8),
)

out_dir = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(out_dir, "v2_rnd_exception.png")
plt.savefig(out, dpi=220, facecolor="white")
print(f"wrote {out}")
