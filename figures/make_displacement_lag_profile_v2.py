"""
Figure 6: Two-panel displacement figure.
Top: Clean IRF at p50 (the canonical shape).
Bottom: Dose-response — displacement at Surge/Lag1/Lag2 across p50/p75/p90.
Data from Table 1 of the displacement section (full distributed-lag model).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import ConnectionPatch

# Full distributed-lag coefficients from Table 1 (columns 1-3)
horizons = [-2, -1, 0, 1, 2, 3]

data = {
    50:  {'beta': [0.000, 0.038, -0.022, -0.019,  0.005, 0.003],
          'se':   [0.002, 0.005,  0.003,  0.002,  0.001, 0.002]},
    75:  {'beta': [0.002, 0.048, -0.031, -0.024,  0.006, 0.003],
          'se':   [0.003, 0.007,  0.005,  0.003,  0.003, 0.002]},
    90:  {'beta': [0.011, 0.067, -0.042, -0.038, -0.003, 0.002],
          'se':   [0.004, 0.011,  0.008,  0.006,  0.003, 0.002]},
}

# ── Figure setup ───────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11, 8),
                                      gridspec_kw={'height_ratios': [3, 2]})

# ── Panel A: Clean IRF at p50 ──────────────────────────────────
betas_50 = np.array(data[50]['beta'])
ses_50 = np.array(data[50]['se'])
bar_colors = ['#d73027' if b > 0 else '#2166ac' for b in betas_50]

xlabels_top = ['Lead 2\n($k=-2$)', 'Lead 1\n($k=-1$)',
               'Surge\n($k=0$)', 'Lag 1\n($k=1$)',
               'Lag 2\n($k=2$)', 'Lag 3\n($k=3$)']

ax_top.axhline(0, color='gray', linewidth=0.8, linestyle='--')

# Dotted red line: pre/post surge divider
ax_top.axvline(1.5, color='#d73027', linewidth=1.5, linestyle=':', zorder=2)

ax_top.bar(range(6), betas_50, yerr=1.96 * ses_50,
           color=bar_colors, capsize=5, edgecolor='black', linewidth=0.5,
           width=0.65, zorder=3)

# Significance stars
for i, (b, se) in enumerate(zip(betas_50, ses_50)):
    t = b / se
    stars = '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''
    if stars:
        y_off = 1.96 * se + 0.003 if b >= 0 else -(1.96 * se + 0.003)
        va = 'bottom' if b >= 0 else 'top'
        ax_top.text(i, b + y_off, stars, ha='center', va=va,
                    fontsize=13, fontweight='bold')

ax_top.set_xticks(range(6))
ax_top.set_xticklabels(xlabels_top, fontsize=13)
ax_top.set_ylabel(r'$\hat{\beta}_k$ (effect on $\Delta$AIS z-score)', fontsize=14)
ax_top.set_title('(a)  Impulse Response Function (p50 threshold)',
                 fontsize=15, fontweight='bold', loc='left')
ax_top.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f'))
ax_top.tick_params(axis='y', labelsize=12)
ax_top.set_xlim(-0.6, 5.6)
ax_top.set_ylim(-0.038, 0.058)

# Shaded region highlighting k=0,1,2 (zoom target for panel b)
ax_top.axvspan(1.65, 4.35, color='#d0d8e8', alpha=0.40, zorder=1)

# Phase labels
ax_top.text(0.5, 0.92, 'Pre-surge', transform=ax_top.get_xaxis_transform(),
            ha='center', va='top', fontsize=12, fontstyle='italic', color='#555555')
ax_top.text(3.5, 0.92, 'Post-surge', transform=ax_top.get_xaxis_transform(),
            ha='center', va='top', fontsize=12, fontstyle='italic', color='#555555')

# ── Panel B: Dose-response ─────────────────────────────────────
dose_labels = ['Surge ($k=0$)', 'Lag 1 ($k=1$)', 'Lag 2 ($k=2$)']
thresholds = [50, 75, 90]
colors_dose = {50: '#9ECAE1', 75: '#4292C6', 90: '#08519C'}

x_dose = np.arange(3)
width = 0.23
offsets = [-width, 0, width]

ax_bot.axhline(0, color='gray', linewidth=0.8, linestyle='--')

for j, pct in enumerate(thresholds):
    # Surge=idx 2, Lag1=idx 3, Lag2=idx 4 in the full horizon array
    idxs = [2, 3, 4]
    betas = np.array([data[pct]['beta'][i] for i in idxs])
    ses = np.array([data[pct]['se'][i] for i in idxs])

    ax_bot.bar(x_dose + offsets[j], betas, width,
               color=colors_dose[pct], edgecolor='white', linewidth=0.6,
               label=f'p{pct}', zorder=3)
    ax_bot.errorbar(x_dose + offsets[j], betas, yerr=1.96 * ses,
                    fmt='none', color='#333333', capsize=3.5, linewidth=0.9, zorder=4)

    # Stars
    for k, (b, se) in enumerate(zip(betas, ses)):
        t = b / se
        stars = '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''
        if stars:
            y_off = 1.96 * se + 0.001 if b >= 0 else -(1.96 * se + 0.001)
            va = 'bottom' if b >= 0 else 'top'
            ax_bot.text(x_dose[k] + offsets[j], b + y_off, stars,
                        ha='center', va=va, fontsize=10, fontweight='bold', color='#333333')

ax_bot.set_xticks(x_dose)
ax_bot.set_xticklabels(dose_labels, fontsize=13)
ax_bot.set_ylabel(r'$\hat{\beta}_k$ (displacement magnitude)', fontsize=14)
ax_bot.set_title('(b)  Dose-Response: Higher Surge Intensity $\\rightarrow$ Larger Displacement',
                 fontsize=15, fontweight='bold', loc='left')
ax_bot.legend(title='Surge threshold', fontsize=12, title_fontsize=12,
              loc='lower right', framealpha=0.9)
ax_bot.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f'))
ax_bot.tick_params(axis='y', labelsize=12)
ax_bot.set_xlim(-0.5, 2.5)
ax_bot.set_ylim(-0.070, 0.016)

# ── Zoom connection lines from panel (a) shaded region to panel (b) ──
for x_a, x_b in [(1.65, -0.5), (4.35, 2.5)]:
    con = ConnectionPatch(
        xyA=(x_a, -0.038), xyB=(x_b, 0.016),
        coordsA='data', coordsB='data',
        axesA=ax_top, axesB=ax_bot,
        color='#888888', linewidth=1.0, linestyle='--')
    fig.add_artist(con)

plt.tight_layout(h_pad=2.2)
plt.savefig('figures/displacement_lag_profile.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: figures/displacement_lag_profile.png")
