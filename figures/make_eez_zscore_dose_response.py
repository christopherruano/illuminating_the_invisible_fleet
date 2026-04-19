"""
Figure: Displacement dose-response under global vs EEZ-level z-scoring.
Shows that displacement magnitude increases with surge intensity,
and is STRONGER under EEZ z-scores at high thresholds.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

df = pd.read_csv('analysis/output/eez_zscore_comparison.csv')

# Focus on lag 1 and lag 2 (the displacement lags)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

thresholds = [50, 75, 90]
x = np.arange(len(thresholds))
width = 0.35

colors = {'global': '#6BAED6', 'eez': '#E6550D'}
labels = {'global': 'Global z-score', 'eez': 'Within-EEZ z-score'}

for ax_idx, lag_k in enumerate([1, 2]):
    ax = axes[ax_idx]
    for i, variant in enumerate(['global', 'eez']):
        sub = df[(df['variant'] == variant) & (df['lag'] == lag_k)].sort_values('pct')
        betas = sub['beta'].values
        ses = sub['se'].values
        offset = -width/2 + i * width

        bars = ax.bar(x + offset, np.abs(betas), width,
                       color=colors[variant], alpha=0.85,
                       label=labels[variant],
                       edgecolor='white', linewidth=0.5)

        # Error bars (95% CI)
        ax.errorbar(x + offset, np.abs(betas), yerr=1.96 * ses,
                     fmt='none', color='black', capsize=3, linewidth=1)

        # Significance stars
        for j, (b, se, t) in enumerate(zip(betas, ses, sub['t'].values)):
            stars = '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''
            ax.text(x[j] + offset, np.abs(b) + 1.96 * se + 0.0005,
                    stars, ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([f'p{p}' for p in thresholds], fontsize=11)
    ax.set_xlabel('Surge threshold (within-cell percentile)', fontsize=11)
    ax.set_title(f'Lag {lag_k} (k = {lag_k})', fontsize=12, fontweight='bold')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f'))

    # Add percentage labels for EEZ vs global ratio at p90
    g90 = df[(df['variant'] == 'global') & (df['lag'] == lag_k) & (df['pct'] == 90)]['beta'].values[0]
    e90 = df[(df['variant'] == 'eez') & (df['lag'] == lag_k) & (df['pct'] == 90)]['beta'].values[0]
    se90 = df[(df['variant'] == 'eez') & (df['lag'] == lag_k) & (df['pct'] == 90)]['se'].values[0]
    pct_diff = (abs(e90) - abs(g90)) / abs(g90) * 100
    if pct_diff > 0:
        ypos = np.abs(e90) + 1.96 * se90 + 0.003
        ax.text(x[2] + width/2 + 0.05, ypos, f'+{pct_diff:.0f}%',
                fontsize=10, color=colors['eez'], fontweight='bold', ha='center', va='bottom')

axes[0].set_ylabel(r'$|\hat{\beta}|$ (displacement magnitude)', fontsize=11)
axes[0].legend(loc='upper left', fontsize=9, framealpha=0.9)

# Ensure top margin for annotations
for ax in axes:
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1.15)

fig.suptitle('Displacement Dose-Response: Global vs Within-EEZ Normalization',
             fontsize=13, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig('figures/displacement_dose_response_eez.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close()
print("Saved: figures/displacement_dose_response_eez.png")
