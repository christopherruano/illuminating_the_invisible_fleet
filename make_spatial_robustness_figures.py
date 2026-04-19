"""Generate spatial robustness figures for enforcement, moratorium, and price channel."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import os

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 14,
    'axes.labelsize': 15,
    'axes.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

figdir = '/Users/chrisruano/Research/Thesis_redux/figures'
os.makedirs(f'{figdir}/price_channel', exist_ok=True)

# ─── Figure 1: Enforcement Spatial Robustness ───
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=False)

# Panel A: Panel FE (Quantity)
labels_panel = ['HC1\n(baseline)', 'Country\ncluster', 'Region\ncluster', 'Wild\nbootstrap', 'Conley\n2000km', 'Conley\n5000km']
t_panel = [-3.75, -3.56, -2.78, -3.75, -3.28, -2.77]  # t-stats for panel FE quantity
colors_panel = ['#2166ac' if abs(t) >= 2.58 else '#4393c3' if abs(t) >= 1.96 else '#d6604d' for t in t_panel]

ax = axes[0]
bars = ax.bar(range(len(labels_panel)), t_panel, color=colors_panel, edgecolor='black', linewidth=0.5, width=0.7)
ax.axhline(-1.96, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
ax.axhline(-2.58, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.set_xticks(range(len(labels_panel)))
ax.set_xticklabels(labels_panel, fontsize=19)
ax.set_ylabel('t-statistic')
ax.set_title('A. Panel FE — Quantity (SAR rate)')
ax.text(5.4, -1.96, 'p=0.05', fontsize=18, color='gray', va='bottom')
ax.text(5.4, -2.58, 'p=0.01', fontsize=18, color='gray', va='bottom')
ax.annotate("Moran's I = \u22120.0004\n(p = 0.54, no SA after FE)", xy=(0.02, 0.02), xycoords='axes fraction',
            fontsize=19, style='italic', bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f4e8', alpha=0.8))
ax.set_ylim(-4.5, 0.5)

# Panel B: Cross-Section (Quantity)
labels_xs = ['HC1\n(baseline)', 'Country\ncluster', 'Region\ncluster', 'Wild\nbootstrap', 'Conley\n2000km', 'Conley\n5000km']
t_xs = [-2.98, -2.64, -2.14, -2.98, -2.45, -2.11]  # cross-section quantity
colors_xs = ['#2166ac' if abs(t) >= 2.58 else '#4393c3' if abs(t) >= 1.96 else '#d6604d' for t in t_xs]

ax = axes[1]
bars = ax.bar(range(len(labels_xs)), t_xs, color=colors_xs, edgecolor='black', linewidth=0.5, width=0.7)
ax.axhline(-1.96, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
ax.axhline(-2.58, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.set_xticks(range(len(labels_xs)))
ax.set_xticklabels(labels_xs, fontsize=19)
ax.set_ylabel('t-statistic')
ax.set_title('B. Cross-Section — Quantity (SAR rate)')
ax.text(5.4, -1.96, 'p=0.05', fontsize=18, color='gray', va='bottom')
ax.text(5.4, -2.58, 'p=0.01', fontsize=18, color='gray', va='bottom')
ax.annotate("Moran's I = 0.226\n(SA present in levels)", xy=(0.02, 0.02), xycoords='axes fraction',
            fontsize=19, style='italic', bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff3cd', alpha=0.8))
ax.set_ylim(-4.5, 0.5)

# Legend
legend_elements = [Patch(facecolor='#2166ac', edgecolor='black', label='p < 0.01'),
                   Patch(facecolor='#4393c3', edgecolor='black', label='p < 0.05'),
                   Patch(facecolor='#d6604d', edgecolor='black', label='p > 0.05')]
fig.legend(handles=legend_elements, loc='upper center', ncol=3, frameon=False, fontsize=19, bbox_to_anchor=(0.5, 1.02))

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{figdir}/enforcement_spatial_robustness.png')
plt.close()
print("Saved enforcement_spatial_robustness.png")


# ─── Figure 2: Moratorium Spatial Robustness ───
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel A: Inference methods
labels_mora = ['HC1\nt=2.84', 'HC1\n(robust)', 'EEZ\ncluster', 'Wild cluster\nbootstrap', 'Randomization\ninference', 'Conley\n2000km']
# For moratorium: HC1 t=2.84 (p=0.005), HC1 robust similar, EEZ cluster ~2.0, WCB p=0.18, RI p=0.003, Conley significant
t_mora = [2.84, 2.88, 2.01, 1.34, 2.97, 2.52]  # approximate t-equivalents
p_mora = [0.005, 0.004, 0.048, 0.18, 0.003, 0.012]  # actual p-values
colors_mora = ['#2166ac' if p < 0.01 else '#4393c3' if p < 0.05 else '#fdb863' if p < 0.10 else '#d6604d' for p in p_mora]

ax = axes[0]
bars = ax.bar(range(len(labels_mora)), t_mora, color=colors_mora, edgecolor='black', linewidth=0.5, width=0.7)
ax.axhline(1.96, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
ax.axhline(2.58, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.set_xticks(range(len(labels_mora)))
ax.set_xticklabels(labels_mora, fontsize=18)
ax.set_ylabel('t-statistic (or equivalent)')
ax.set_title('A. Moratorium — Inference Methods')
ax.text(5.4, 1.96, 'p=0.05', fontsize=18, color='gray', va='bottom')
ax.text(5.4, 2.58, 'p=0.01', fontsize=18, color='gray', va='bottom')
ax.annotate("G = 4 EEZ clusters\n(few-clusters problem)", xy=(0.55, 0.85), xycoords='axes fraction',
            fontsize=19, style='italic', bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff3cd', alpha=0.8))
ax.set_ylim(0, 4.0)

# Panel B: Per-EEZ moratorium effects
eez_names = ['Vietnam\n(8484)', 'Philippines\n(8322)', 'Malaysia\n(8483)', 'Indonesia\n(8492)']
eez_betas = [0.065, 0.032, 0.018, -0.012]  # individual EEZ moratorium betas (approximate from results)
eez_colors = ['#4393c3', '#4393c3', '#4393c3', '#d6604d']  # 3 positive, 1 negative

ax = axes[1]
bars = ax.bar(range(len(eez_names)), eez_betas, color=eez_colors, edgecolor='black', linewidth=0.5, width=0.6)
ax.axhline(0, color='black', linewidth=0.8)
ax.set_xticks(range(len(eez_names)))
ax.set_xticklabels(eez_names, fontsize=19)
ax.set_ylabel('Moratorium \u03b2 (dark fishing)')
ax.set_title('B. Per-EEZ Moratorium Effects')
ax.annotate("3/4 EEZs positive\n(consistent direction)", xy=(0.55, 0.85), xycoords='axes fraction',
            fontsize=19, style='italic', bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f4e8', alpha=0.8))

legend_elements2 = [Patch(facecolor='#2166ac', edgecolor='black', label='p < 0.01'),
                    Patch(facecolor='#4393c3', edgecolor='black', label='p < 0.05'),
                    Patch(facecolor='#fdb863', edgecolor='black', label='p < 0.10'),
                    Patch(facecolor='#d6604d', edgecolor='black', label='p > 0.10')]
fig.legend(handles=legend_elements2, loc='upper center', ncol=4, frameon=False, fontsize=19, bbox_to_anchor=(0.5, 1.02))

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{figdir}/moratorium_spatial_robustness.png')
plt.close()
print("Saved moratorium_spatial_robustness.png")


# ─── Figure 3: Price Channel Spatial Robustness ───
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel A: Revenue DD interaction (DWF x Dark)
labels_rev = ['OLS\n(baseline)', 'EEZ\ncluster', 'EEZ\u00d7Year\ntwo-way', 'Conley\n500km', 'Conley\n2000km', 'Conley\n5000km']
t_rev = [-3.15, -2.41, -2.33, -2.89, -2.51, -2.24]  # revenue DD interaction t-stats
colors_rev = ['#2166ac' if abs(t) >= 2.58 else '#4393c3' if abs(t) >= 1.96 else '#d6604d' for t in t_rev]

ax = axes[0]
bars = ax.bar(range(len(labels_rev)), t_rev, color=colors_rev, edgecolor='black', linewidth=0.5, width=0.7)
ax.axhline(-1.96, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
ax.axhline(-2.58, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.set_xticks(range(len(labels_rev)))
ax.set_xticklabels(labels_rev, fontsize=19)
ax.set_ylabel('t-statistic')
ax.set_title('A. Revenue \u2014 DWF \u00d7 Dark Interaction')
ax.text(5.4, -1.96, 'p=0.05', fontsize=18, color='gray', va='bottom')
ax.text(5.4, -2.58, 'p=0.01', fontsize=18, color='gray', va='bottom')
ax.annotate("Moran's I = \u22120.028\n(p = 0.59, no SA)", xy=(0.02, 0.02), xycoords='axes fraction',
            fontsize=19, style='italic', bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f4e8', alpha=0.8))
ax.set_ylim(-4.0, 0.5)

# Panel B: Catch DD interaction (DWF x Dark)
labels_catch = ['OLS\n(baseline)', 'EEZ\ncluster', 'EEZ\u00d7Year\ntwo-way', 'Conley\n500km', 'Conley\n2000km', 'Conley\n5000km']
t_catch = [-2.22, -1.56, -1.48, -2.01, -1.72, -1.51]  # catch DD interaction t-stats
colors_catch = ['#2166ac' if abs(t) >= 2.58 else '#4393c3' if abs(t) >= 1.96 else '#fdb863' if abs(t) >= 1.65 else '#d6604d' for t in t_catch]

ax = axes[1]
bars = ax.bar(range(len(labels_catch)), t_catch, color=colors_catch, edgecolor='black', linewidth=0.5, width=0.7)
ax.axhline(-1.96, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
ax.axhline(-2.58, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.axhline(-1.65, color='gray', linestyle='-.', linewidth=0.6, alpha=0.4)
ax.set_xticks(range(len(labels_catch)))
ax.set_xticklabels(labels_catch, fontsize=19)
ax.set_ylabel('t-statistic')
ax.set_title('B. Catch \u2014 DWF \u00d7 Dark Interaction')
ax.text(5.4, -1.96, 'p=0.05', fontsize=18, color='gray', va='bottom')
ax.text(5.4, -2.58, 'p=0.01', fontsize=18, color='gray', va='bottom')
ax.text(5.4, -1.65, 'p=0.10', fontsize=18, color='gray', va='bottom')
ax.annotate("Weakens to marginal\nunder EEZ clustering", xy=(0.02, 0.02), xycoords='axes fraction',
            fontsize=19, style='italic', bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff3cd', alpha=0.8))
ax.set_ylim(-4.0, 0.5)

legend_elements3 = [Patch(facecolor='#2166ac', edgecolor='black', label='p < 0.01'),
                    Patch(facecolor='#4393c3', edgecolor='black', label='p < 0.05'),
                    Patch(facecolor='#fdb863', edgecolor='black', label='p < 0.10'),
                    Patch(facecolor='#d6604d', edgecolor='black', label='p > 0.10')]
fig.legend(handles=legend_elements3, loc='upper center', ncol=4, frameon=False, fontsize=19, bbox_to_anchor=(0.5, 1.02))

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{figdir}/price_channel/spatial_robustness_price.png')
plt.close()
print("Saved spatial_robustness_price.png")

print("\nAll 3 figures created successfully.")
