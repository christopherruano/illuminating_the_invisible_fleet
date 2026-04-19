"""
Legal-origin IV — minimal intuition figure.

DAG strip on top. Two bar panels with real group means + 95% CIs
pulled from the 144-country sample. One headline at the top; one
2SLS line at the bottom. Everything else removed.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

# ── palette ─────────────────────────────────────────────────────
NAVY   = "#1F4E79"
GRAY   = "#BFBFBF"
INK    = "#111111"
SUBTLE = "#6B6B6B"
GRID   = "#ECECEC"
CALL   = "#EEF3F8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CFCFCF",
    "axes.labelcolor": INK,
    "xtick.color": SUBTLE,
    "ytick.color": SUBTLE,
})

fig = plt.figure(figsize=(13.5, 8.8))
fig.patch.set_facecolor("white")

# ── DAG strip ───────────────────────────────────────────────────
dag_ax = fig.add_axes([0.05, 0.66, 0.92, 0.17])
dag_ax.set_xlim(0, 10)
dag_ax.set_ylim(-0.1, 2.2)
dag_ax.axis("off")

NODE_HW = 1.2
NODE_HH = 0.48


def node(x, text, color=NAVY, fc="white"):
    dag_ax.add_patch(mpatches.FancyBboxPatch(
        (x - NODE_HW, 1.0 - NODE_HH), 2 * NODE_HW, 2 * NODE_HH,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        fc=fc, ec=color, lw=1.8,
    ))
    dag_ax.text(x, 1.0, text, ha="center", va="center",
                fontsize=13.5, fontweight="bold", color=color)


node(1.6, "Legal origin", color="#7A7A7A", fc="#F7F7F7")
node(5.0, "Rule of Law",  color=NAVY, fc=CALL)
node(8.4, "Dark fishing", color=NAVY, fc=CALL)


def arrow(x0, x1):
    dag_ax.add_patch(FancyArrowPatch(
        (x0, 1.0), (x1, 1.0),
        arrowstyle="-|>", mutation_scale=26,
        lw=2.4, color="#2B2B2B",
    ))


arrow(2.85, 3.75)
arrow(6.25, 7.15)

# ── Bar panels ──────────────────────────────────────────────────
gs = fig.add_gridspec(
    1, 2,
    left=0.08, right=0.96, top=0.60, bottom=0.32,
    wspace=0.30,
)
ax_fs = fig.add_subplot(gs[0, 0])
ax_rf = fig.add_subplot(gs[0, 1])

xpos = [0, 1]
colors = [GRAY, NAVY]

# First stage: Rule of Law by legal origin
fs_groups = ["Other", "Common law"]
fs_means  = [-0.148,  0.223]
fs_cis    = [ 0.202,  0.244]

ax_fs.bar(xpos, fs_means, width=0.55, color=colors,
          edgecolor="white", linewidth=1.4, zorder=3)
ax_fs.errorbar(xpos, fs_means, yerr=fs_cis,
               fmt="none", ecolor=INK, capsize=10,
               capthick=1.6, elinewidth=1.6, zorder=4)
ax_fs.axhline(0, color=INK, lw=1.0, zorder=2)
ax_fs.set_ylim(-0.55, 0.65)
ax_fs.set_xticks(xpos)
ax_fs.set_xticklabels(fs_groups, fontsize=13, color=INK)
ax_fs.tick_params(axis="x", length=0, pad=10)
ax_fs.tick_params(axis="y", labelsize=11, length=0)
ax_fs.set_ylabel("Rule of Law", fontsize=13, color=INK, labelpad=8)
ax_fs.yaxis.grid(True, color=GRID, lw=1.0, zorder=0)
ax_fs.set_axisbelow(True)
for s in ("top", "right"):
    ax_fs.spines[s].set_visible(False)
ax_fs.spines["left"].set_color("#BFBFBF")
ax_fs.spines["bottom"].set_color("#BFBFBF")
ax_fs.set_title("First stage", fontsize=15, color=INK,
                fontweight="bold", pad=12)
ax_fs.text(
    0.5, -0.26,
    r"partial $F = 22.8$   •   $p < 0.0001$",
    transform=ax_fs.transAxes, fontsize=12, color=NAVY,
    fontweight="bold", ha="center", va="top",
)

# Reduced form
rf_groups = ["Other", "Common law"]
rf_means  = [54.7, 39.6]
rf_cis    = [ 5.3,  8.8]

ax_rf.bar(xpos, rf_means, width=0.55, color=colors,
          edgecolor="white", linewidth=1.4, zorder=3)
ax_rf.errorbar(xpos, rf_means, yerr=rf_cis,
               fmt="none", ecolor=INK, capsize=10,
               capthick=1.6, elinewidth=1.6, zorder=4)
ax_rf.set_ylim(0, 75)
ax_rf.set_xticks(xpos)
ax_rf.set_xticklabels(rf_groups, fontsize=13, color=INK)
ax_rf.tick_params(axis="x", length=0, pad=10)
ax_rf.tick_params(axis="y", labelsize=11, length=0)
ax_rf.set_ylabel("Dark-fishing rank", fontsize=13, color=INK, labelpad=8)
ax_rf.yaxis.grid(True, color=GRID, lw=1.0, zorder=0)
ax_rf.set_axisbelow(True)
for s in ("top", "right"):
    ax_rf.spines[s].set_visible(False)
ax_rf.spines["left"].set_color("#BFBFBF")
ax_rf.spines["bottom"].set_color("#BFBFBF")
ax_rf.set_title("Reduced form", fontsize=15, color=INK,
                fontweight="bold", pad=12)
ax_rf.text(
    0.5, -0.26,
    r"$\hat\beta_{\mathrm{RF}} = -0.169$   •   $p = 0.001$",
    transform=ax_rf.transAxes, fontsize=12, color=NAVY,
    fontweight="bold", ha="center", va="top",
)

# ── Single headline title ──────────────────────────────────────
fig.text(
    0.5, 0.92,
    "Legal origin predicts governance, and governance predicts dark fishing",
    fontsize=20, fontweight="bold", color=INK, ha="center", va="bottom",
)

# ── Single 2SLS line ───────────────────────────────────────────
fig.text(
    0.5, 0.10,
    r"$\bf{2SLS:}$     "
    r"$\hat\beta = -0.239$     •     "
    r"Anderson–Rubin 95% CI  $[-0.48,\ -0.08]$",
    fontsize=19, color=NAVY, ha="center", va="center",
    bbox=dict(boxstyle="round,pad=0.95", fc=CALL,
              ec="#B0C4D9", lw=1.2),
)

out_dir = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(out_dir, "v2_legal_origin_iv.png")
plt.savefig(out, dpi=220, facecolor="white")
print(f"wrote {out}")
