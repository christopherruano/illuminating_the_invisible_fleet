"""
SHADOW vs. naive heuristic — scenario-screening accuracy.

Visualizes Table tab:abm_validation in section7_abm.tex: directional
accuracy on 50 structured policy scenarios, broken out by tier.

Tiers:
    Thesis-derived        12    Tool 96%    Naive 75%
    Counter-intuitive      8    Tool 78%    Naive 13%
    Blind out-of-sample   12    Tool 83%    Naive 33%
    Published benchmarks  12    Tool 83%    Naive 42%
    Null discrimination   10    Tool 85%    Naive 50%
    ---- headline ----
    All scenarios         50    Tool 87%    Naive 44%

Results are means across 4 replications (GPT-4o, temp=0.3);
replication range on core 32 scenarios is 81–91%.
"""
import os
import matplotlib.pyplot as plt
import numpy as np

# ── rows (ordered to put headline at the bottom, counter-intuitive first)
rows = [
    ("Counter-intuitive",     8, 78, 13),
    ("Blind out-of-sample",  12, 83, 33),
    ("Published benchmarks", 12, 83, 42),
    ("Null discrimination",  10, 85, 50),
    ("Thesis-derived",       12, 96, 75),
    ("All scenarios",        50, 87, 44),   # headline
]
labels    = [r[0] for r in rows]
n_vals    = [r[1] for r in rows]
tool_acc  = [r[2] for r in rows]
naive_acc = [r[3] for r in rows]
is_head   = [lbl == "All scenarios" for lbl in labels]

# ── palette ─────────────────────────────────────────────────────
NAVY    = "#1F4E79"
GOLD    = "#C98C15"
INK     = "#111111"
SUBTLE  = "#6B6B6B"
GRID    = "#ECECEC"
HILITE  = "#EEF3F8"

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
fig.subplots_adjust(left=0.32, right=0.95, top=0.86, bottom=0.14)

rows_y = np.arange(len(labels))[::-1]
row_h  = 0.36

# highlight the headline row
for yi, is_h in zip(rows_y, is_head):
    if is_h:
        ax.axhspan(yi - 0.55, yi + 0.55, color=HILITE, zorder=0)

# paired bars: SHADOW (navy) on top, Naive (gold) on bottom
ax.barh(rows_y + row_h / 2, tool_acc,
        height=row_h, color=NAVY,
        edgecolor="white", linewidth=1.3, zorder=3,
        label="SHADOW")
ax.barh(rows_y - row_h / 2, naive_acc,
        height=row_h, color=GOLD,
        edgecolor="white", linewidth=1.3, zorder=3,
        label="Naive heuristic")

# random-guess reference line at 50%
ax.axvline(50, color="#9C9C9C", ls="--", lw=1.0, zorder=1)
ax.text(50.5, len(labels) - 0.25,
        "random guess (50%)",
        fontsize=9, color="#8C8C8C", style="italic",
        ha="left", va="bottom")

# bar labels
def label_bar(yi, val, color):
    ax.text(val + 1.2, yi, f"{val}%",
            va="center", ha="left",
            fontsize=12.5, fontweight="bold", color=color)

for yi, v in zip(rows_y + row_h / 2, tool_acc):
    label_bar(yi, v, NAVY)
for yi, v in zip(rows_y - row_h / 2, naive_acc):
    label_bar(yi, v, GOLD)

# y-axis: tier labels + N
ax.set_yticks(rows_y)
ax.set_yticklabels(
    [f"{lbl}\n$N={n}$" for lbl, n in zip(labels, n_vals)],
    fontsize=12, color=INK, linespacing=1.25,
)
ax.tick_params(axis="y", length=0, pad=10)

# x-axis
ax.set_xlim(0, 112)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.tick_params(axis="x", labelsize=11, length=0, pad=4)
ax.set_xlabel("Directional accuracy", fontsize=12, color=INK, labelpad=8)
ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0)
ax.set_axisbelow(True)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#BFBFBF")
ax.spines["bottom"].set_color("#BFBFBF")

# legend (upper-right inside the plot)
ax.legend(
    loc="lower right", bbox_to_anchor=(0.99, 0.02),
    ncol=1, frameon=True, fontsize=11,
    handlelength=1.5, handletextpad=0.6,
    facecolor="white", edgecolor="#D5D5D5",
)

# title
fig.text(
    0.05, 0.93,
    "SHADOW beats a naive heuristic across every tier",
    fontsize=19, fontweight="bold", color=INK, ha="left", va="bottom",
)

out_dir = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(out_dir, "v2_shadow_accuracy.png")
plt.savefig(out, dpi=220, facecolor="white")
print(f"wrote {out}")
