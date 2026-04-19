"""
Generate behavioral calibration comparison figure.
Shows pass/fail heatmap across methods and experiments,
including GPT-4o prompt-engineering methods, Minitaur 8B, and Centaur 70B.

Publication-quality layout: experiments as rows, methods as columns.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── Data ──

EXPERIMENTS = [
    "CPR Baseline",
    "CPR + Regulation",
    "CPR + Communication",
    "Deterrence 2×2",
    "Location Inertia",
    "Risk Preference",
    "Ultimatum Game",
    "Cooperation ± Monitoring",
    "Temporal Discounting",
    "Framing Effect",
]

EXP_CITATIONS = [
    "Cardenas (2000)",
    "Cardenas (2000)",
    "Cardenas (2000)",
    "Kuperan & Sutinen (1998)",
    "Holland & Sutinen (2000)",
    "Eggert & Lokina (2007)",
    "Henrich (2001)",
    "Carpenter & Seki (2011)",
    "Kahneman & Tversky (1979)",
    "Kahneman & Tversky (1979)",
]

METHOD_NAMES = [
    "Baseline",
    "Backstory",
    "Hybrid",
    "Adversarial",
    "Few-Shot",
    "Minitaur 8B",
    "Mix. + Centaur",
    "Centaur 70B",
    "Mix. + Few-Shot",
    "Mixture",
]

METHOD_FAMILIES = [
    "gpt4o", "gpt4o", "gpt4o", "gpt4o", "gpt4o",
    "centaur", "gpt4o", "centaur", "gpt4o", "gpt4o",
]

MATRIX = np.array([
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # baseline 2/10
    [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],  # backstory 3/10
    [1, 1, 1, 0, 0, 1, 0, 0, 0, 0],  # hybrid 4/10
    [1, 1, 1, 0, 0, 1, 0, 0, 1, 0],  # adversarial 5/10
    [1, 1, 1, 0, 1, 1, 0, 0, 0, 0],  # few_shot 5/10
    [1, 0, 1, 1, 0, 1, 0, 1, 1, 0],  # minitaur 8b 6/10
    [1, 1, 1, 0, 0, 1, 0, 1, 1, 0],  # mixture_centaur 6/10
    [1, 1, 1, 0, 0, 1, 1, 1, 1, 0],  # centaur 70b 7/10
    [1, 1, 1, 0, 0, 1, 1, 1, 1, 1],  # mixture_fewshot 8/10
    [1, 1, 1, 1, 0, 1, 1, 0, 1, 1],  # mixture 8/10
], dtype=float)

DATA = MATRIX.T
n_exp, n_meth = DATA.shape
scores = MATRIX.sum(axis=1).astype(int)
exp_scores = DATA.sum(axis=1).astype(int)

# ── Colors ──
C_PASS = "#3a8a6e"
C_FAIL = "#eeeeee"
C_PASS_TXT = "white"
C_CENTAUR = "#2962FF"
C_WINNER = "#D4940A"

# ── Layout ──
cell_w = 1.0
cell_h = 0.85

fig, ax = plt.subplots(figsize=(16, 12))

grid_w = n_meth * cell_w
grid_h = n_exp * cell_h

# ── Draw cells ──
for i_exp in range(n_exp):
    for i_meth in range(n_meth):
        val = DATA[i_exp, i_meth]
        fc = C_PASS if val == 1 else C_FAIL
        rect = plt.Rectangle(
            (i_meth * cell_w, i_exp * cell_h),
            cell_w, cell_h,
            facecolor=fc, edgecolor="white", linewidth=2.0,
        )
        ax.add_patch(rect)
        if val == 1:
            ax.text(
                i_meth * cell_w + cell_w / 2,
                i_exp * cell_h + cell_h / 2,
                "✓", ha="center", va="center",
                fontsize=20, fontweight="bold", color=C_PASS_TXT,
            )

# ── Column accent bars ──
bar_h = 0.09
for i_meth in range(n_meth):
    if METHOD_FAMILIES[i_meth] == "centaur":
        ax.add_patch(plt.Rectangle(
            (i_meth * cell_w, -bar_h), cell_w, bar_h,
            facecolor=C_CENTAUR, edgecolor="none", clip_on=False, zorder=5,
        ))

# Winner accent + border
ax.add_patch(plt.Rectangle(
    ((n_meth - 1) * cell_w, -bar_h), cell_w, bar_h,
    facecolor=C_WINNER, edgecolor="none", clip_on=False, zorder=5,
))
ax.add_patch(plt.Rectangle(
    ((n_meth - 1) * cell_w - 0.04, -0.04),
    cell_w + 0.08, grid_h + 0.08,
    facecolor="none", edgecolor=C_WINNER, linewidth=3.0, zorder=4,
))

# ── Row labels (left: experiment name + citation) ──
for i_exp in range(n_exp):
    cy = i_exp * cell_h + cell_h / 2
    ax.text(
        -0.35, cy - 0.09,
        EXPERIMENTS[i_exp],
        ha="right", va="center", fontsize=17, fontweight="bold",
        family="sans-serif",
    )
    ax.text(
        -0.35, cy + 0.20,
        EXP_CITATIONS[i_exp],
        ha="right", va="center", fontsize=12, fontstyle="italic",
        color="#555555", family="sans-serif",
    )

# ── Row scores (right side) ──
for i_exp in range(n_exp):
    ax.text(
        grid_w + 0.22, i_exp * cell_h + cell_h / 2,
        f"{exp_scores[i_exp]}",
        ha="left", va="center", fontsize=14, color="#777777",
        family="sans-serif",
    )

# ── Column headers (40° rotation) ──
for i_meth in range(n_meth):
    is_winner = (i_meth == n_meth - 1)
    is_centaur = METHOD_FAMILIES[i_meth] == "centaur"
    cx = i_meth * cell_w + cell_w * 0.42

    name_color = C_CENTAUR if is_centaur else "#222222"
    name_weight = "bold" if is_winner else "semibold"
    name = METHOD_NAMES[i_meth]

    ax.text(
        cx, -0.22, name,
        ha="left", va="bottom", fontsize=16, fontweight=name_weight,
        color=name_color, family="sans-serif",
        rotation=40, rotation_mode="anchor",
    )

# ── "GPT-4o Prompt Engineering" bracket ABOVE the rotated column labels ──
bk_y = -1.38
# Bracket: horizontal line with ticks down
ax.plot(
    [0.05, 4.95], [bk_y, bk_y],
    color="#444444", lw=1.5, clip_on=False, solid_capstyle="round",
)
ax.plot([0.05, 0.05], [bk_y, bk_y + 0.12],
        color="#444444", lw=1.5, clip_on=False)
ax.plot([4.95, 4.95], [bk_y, bk_y + 0.12],
        color="#444444", lw=1.5, clip_on=False)
# Label above the line
ax.text(
    2.5, bk_y - 0.22,
    "GPT-4o Prompt Engineering",
    ha="center", va="top", fontsize=15, color="#333333",
    family="sans-serif", fontweight="bold",
)

# ── Score row (bottom) ──
sep_y = grid_h + 0.05
ax.plot([0, grid_w], [sep_y, sep_y], color="#cccccc", lw=0.8, zorder=3)

score_y = grid_h + 0.32
for i_meth in range(n_meth):
    is_winner = (i_meth == n_meth - 1)
    ax.text(
        i_meth * cell_w + cell_w / 2, score_y,
        f"{scores[i_meth]}/10",
        ha="center", va="center", fontsize=14,
        fontweight="bold" if is_winner else "normal",
        family="sans-serif", color="#444444",
    )
ax.text(
    -0.35, score_y,
    "Score",
    ha="right", va="center", fontsize=14, fontweight="bold",
    family="sans-serif", color="#555555",
)

# ── Axis config ──
ax.set_xlim(-0.05, grid_w + 0.8)
ax.set_ylim(-0.05, grid_h + 0.55)
ax.invert_yaxis()
ax.axis("off")

# ── Title ──
ax.text(
    grid_w / 2, -2.10,
    "Behavioral Calibration Battery",
    ha="center", va="center", fontsize=26, fontweight="bold",
    family="sans-serif",
)

# ── Legend ──
legend_elements = [
    mpatches.Patch(facecolor=C_PASS, edgecolor="none", label="Pass"),
    mpatches.Patch(facecolor=C_FAIL, edgecolor="none", label="Fail"),
    mpatches.Patch(facecolor="none", edgecolor=C_CENTAUR, linewidth=2.0,
                   label="Fine-tuned (Binz et al. 2024)"),
    mpatches.Patch(facecolor="none", edgecolor=C_WINNER, linewidth=2.0,
                   label="Selected: GPT-4o Mixture"),
]
leg = ax.legend(
    handles=legend_elements, loc="lower center",
    bbox_to_anchor=(0.47, -0.05), ncol=4, fontsize=16,
    frameon=True, edgecolor="#dddddd", fancybox=False,
    handlelength=1.4, handletextpad=0.5, columnspacing=1.6,
)
leg.get_frame().set_linewidth(0.5)

plt.tight_layout()
outpath = (
    Path(__file__).parent.parent.parent
    / "figures" / "abm_validation" / "behavioral_calibration_heatmap.png"
)
outpath.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(outpath, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Saved to {outpath}")
plt.close()
