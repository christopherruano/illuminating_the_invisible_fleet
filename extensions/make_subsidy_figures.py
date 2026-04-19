#!/usr/bin/env python3
"""
Publication figures for the fuel subsidy welfare finding.

Three figures that tell the story:
  1. The Subsidy Multiplier — $7.7B in, $20.1B out
  2. Sources and Recipients — who sends harm, who bears it
  3. Policy Connection — displacement channel + reform scenarios
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# ── Style ──
FONT_TITLE = 14
FONT_LABEL = 11
FONT_TICK = 9
FONT_ANNOT = 8.5

COL_BLUE = '#2c7bb6'
COL_CORAL = '#d6604d'
COL_GREEN = '#27ae60'
COL_PURPLE = '#756bb1'
COL_ORANGE = '#fc8d59'
COL_DARK = '#2c3e50'
COL_GRAY = '#7f8c8d'
COL_LIGHT = '#ecf0f1'

INCOME_COLORS = {
    'HI': '#2c7bb6', 'UMI': '#abd9e9', 'LMI': '#fc8d59',
    'LI': '#d73027', 'Unknown': '#bdc3c7',
}
INCOME_LABELS = {
    'HI': 'High income', 'UMI': 'Upper-middle',
    'LMI': 'Lower-middle', 'LI': 'Low income', 'Unknown': 'Unknown',
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load():
    """Load precomputed outputs."""
    host = pd.read_parquet(os.path.join(os.path.dirname(__file__),
                                         'fuel_subsidy_host_costs.parquet'))
    impacts = pd.read_parquet(os.path.join(os.path.dirname(__file__),
                                            'fuel_subsidy_country_impacts.parquet'))
    scenarios = pd.read_parquet(os.path.join(os.path.dirname(__file__),
                                              'fuel_subsidy_scenarios.parquet'))
    sub = pd.read_parquet(os.path.join(ROOT, 'prices', 'sumaila_subsidies.parquet'))
    return host, impacts, scenarios, sub


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: THE SUBSIDY MULTIPLIER
# ═══════════════════════════════════════════════════════════════════════════════

def figure_1(host, impacts, sub):
    """
    Panel A: The headline — $7.7B subsidies produce $20.1B harm (2.6x).
             Chinese case study nested inside.
    Panel B: Top 15 most-damaged host countries, colored by income.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5),
                                    gridspec_kw={'width_ratios': [1, 1.3]})

    # ── Panel A: The multiplier ──
    global_fuel = sub['fuel_subsidies'].sum()
    total_harm = host['total_foreign_damage'].sum()
    total_ext = host['foreign_extraction_suffered'].sum()
    total_disp = host['foreign_displacement_suffered'].sum()

    chn_fuel = sub[sub.iso3 == 'CHN']['fuel_subsidies'].values[0]
    chn_row = impacts[impacts.iso3 == 'CHN'].iloc[0]
    chn_harm = chn_row['total_harm']
    chn_ext = chn_row['extraction_corrected']

    # Paired bars: subsidies on left, harm on right
    x = [0, 1.2]
    w = 0.45

    # Global bars
    ax1.bar(x[0], global_fuel / 1e9, w, color=COL_PURPLE, edgecolor='white',
            linewidth=0.8, label='Fuel subsidies')
    # Harm stacked: extraction + displacement
    ax1.bar(x[1], total_ext / 1e9, w, color=COL_CORAL, edgecolor='white',
            linewidth=0.8, label='Extraction (transfer)')
    ax1.bar(x[1], total_disp / 1e9, w, bottom=total_ext / 1e9,
            color=COL_ORANGE, edgecolor='white', linewidth=0.8,
            label='Displacement (DWL)')

    # Chinese subset (narrower bars, overlaid)
    w2 = 0.22
    ax1.bar(x[0] + 0.14, chn_fuel / 1e9, w2, color='#9b59b6',
            edgecolor='white', linewidth=0.8, zorder=5, alpha=0.85)
    ax1.bar(x[1] + 0.14, chn_ext / 1e9, w2, color='#c0392b',
            edgecolor='white', linewidth=0.8, zorder=5, alpha=0.85)

    # Labels
    ax1.text(x[0], global_fuel / 1e9 + 0.4, f'${global_fuel/1e9:.1f}B',
             ha='center', fontsize=19, fontweight='bold', color=COL_PURPLE)
    ax1.text(x[1], total_harm / 1e9 + 0.4, f'${total_harm/1e9:.1f}B',
             ha='center', fontsize=19, fontweight='bold', color=COL_DARK)

    # Chinese labels
    ax1.text(x[0] + 0.14, chn_fuel / 1e9 + 0.3, f'CHN\n${chn_fuel/1e9:.1f}B',
             ha='center', fontsize=18, color='#9b59b6', fontweight='bold')
    ax1.text(x[1] + 0.14, chn_harm / 1e9 + 0.3, f'CHN\n${chn_harm/1e9:.1f}B',
             ha='center', fontsize=18, color='#c0392b', fontweight='bold')

    # Multiplier arrow — labeled as redistribution, not cost
    ax1.annotate(f'${total_harm/global_fuel:.1f} per\nfuel $',
                 xy=(x[1] - 0.05, total_harm / 1e9 * 0.5),
                 xytext=(x[0] + 0.05, global_fuel / 1e9 * 0.5),
                 fontsize=19, fontweight='bold', color=COL_GRAY,
                 ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color=COL_GRAY, lw=2.5,
                                 connectionstyle='arc3,rad=0.12'))
    # Chinese multiplier
    ax1.annotate(f'1.7x',
                 xy=(x[1] + 0.09, chn_harm / 1e9 * 0.5),
                 xytext=(x[0] + 0.19, chn_fuel / 1e9 * 0.4),
                 fontsize=18, fontweight='bold', color='#c0392b', alpha=0.7,
                 ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2,
                                 alpha=0.5, connectionstyle='arc3,rad=0.15'))

    # Transfer vs DWL annotation
    ax1.text(x[1], total_ext / 1e9 * 0.5,
             f'Transfer\n(96%)', ha='center', va='center',
             fontsize=18, color='white', fontweight='bold', alpha=0.9)
    ax1.text(x[1], total_ext / 1e9 + total_disp / 1e9 * 0.5,
             f'DWL\n(4%)', ha='center', va='center',
             fontsize=18, color='white', fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(['Fuel subsidies\n(cost to taxpayers)',
                          'Host-country effects\n(transfer + deadweight loss)'],
                         fontsize=FONT_TICK)
    ax1.set_ylabel('Billions USD / year', fontsize=FONT_LABEL)
    ax1.set_title('(A) Subsidies and Host-Country Effects',
                  fontsize=FONT_TITLE, fontweight='bold')
    ax1.set_ylim(0, total_harm / 1e9 * 1.25)
    ax1.legend(fontsize=FONT_ANNOT, loc='upper left')

    # ── Panel B: Top 15 most-damaged hosts ──
    top = host.nlargest(15, 'total_foreign_damage').sort_values(
        'total_foreign_damage', ascending=True).copy()
    y = np.arange(len(top))
    bar_colors = [INCOME_COLORS.get(inc, '#bdc3c7') for inc in top['income']]

    ext_vals = top['foreign_extraction_suffered'].values / 1e9
    disp_vals = top['foreign_displacement_suffered'].values / 1e9

    ax2.barh(y, ext_vals, height=0.65, color=bar_colors,
             edgecolor='white', linewidth=0.5)
    ax2.barh(y, disp_vals, left=ext_vals, height=0.65,
             color=bar_colors, alpha=0.4, edgecolor='white', linewidth=0.5)

    for i, (_, r) in enumerate(top.iterrows()):
        total_b = r['total_foreign_damage'] / 1e9
        pct = r['damage_pct']
        pct_str = f'  {pct:.0f}% of rev' if pct > 5 else ''
        ax2.text(total_b + 0.02, i, f'${total_b:.2f}B{pct_str}',
                 va='center', fontsize=18, fontweight='bold',
                 color=INCOME_COLORS.get(r['income'], COL_DARK))

    ax2.set_yticks(y)
    ax2.set_yticklabels(top['name'].values, fontsize=FONT_TICK)
    ax2.set_xlabel('Annual harm from foreign subsidized fleets ($B/yr)',
                   fontsize=FONT_LABEL)
    ax2.set_title('(B) Most-Damaged Host Countries',
                  fontsize=FONT_TITLE, fontweight='bold')

    legend_patches = [Patch(facecolor=INCOME_COLORS[k], label=INCOME_LABELS[k])
                      for k in ['HI', 'UMI', 'LMI', 'LI']
                      if k in host['income'].values]
    ax2.legend(handles=legend_patches, fontsize=FONT_ANNOT,
               loc='lower right', title='Host income level', title_fontsize=18)

    fig.tight_layout(w_pad=3)
    path = os.path.join(FIG_DIR, 's6_subsidy_multiplier.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {os.path.basename(path)}')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: SOURCES AND RECIPIENTS
# ═══════════════════════════════════════════════════════════════════════════════

def figure_2(host, impacts, sub):
    """
    Panel A: Top sources of harm (subsidizer flags) — paired bars:
             fuel subsidy paid vs. harm caused.
    Panel B: Distributional burden by income group — the regressivity finding.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={'width_ratios': [1.2, 1]})

    # ── Panel A: Top 10 sources — subsidy vs harm ──
    top_src = impacts.nlargest(10, 'total_harm').sort_values(
        'total_harm', ascending=True).copy()
    # Clean names
    NAME_MAP = {
        'CHN': 'China', 'TWN': 'Taiwan', 'ECU': 'Ecuador', 'FRO': 'Faroe Is.',
        'ESP': 'Spain', 'IDN': 'Indonesia', 'KOR': 'S. Korea', 'ITA': 'Italy',
        'PYF': 'Fr. Polynesia', 'RUS': 'Russia', 'JPN': 'Japan',
        'NOR': 'Norway', 'USA': 'United States',
    }
    top_src['name'] = top_src['iso3'].map(NAME_MAP).fillna(
        top_src['display_name'].fillna(top_src['iso3']))

    y = np.arange(len(top_src))
    h = 0.35

    # Fuel subsidy bars (left)
    ax1.barh(y + h/2, top_src['fuel_subsidies'].values / 1e9, h,
             color=COL_PURPLE, edgecolor='white', linewidth=0.5,
             label='Fuel subsidy paid')
    # Harm bars (right)
    ax1.barh(y - h/2, top_src['total_harm'].values / 1e9, h,
             color=COL_CORAL, edgecolor='white', linewidth=0.5,
             label='Host-country harm caused')

    for i, (_, r) in enumerate(top_src.iterrows()):
        harm_b = r['total_harm'] / 1e9
        fuel_b = r['fuel_subsidies'] / 1e9
        # Harm label
        ax1.text(harm_b + 0.03, i - h/2, f'${harm_b:.2f}B',
                 va='center', fontsize=18, fontweight='bold', color=COL_CORAL)
        # Fuel label (only if > 0)
        if fuel_b > 0.05:
            ax1.text(fuel_b + 0.03, i + h/2, f'${fuel_b:.2f}B',
                     va='center', fontsize=18, color=COL_PURPLE)

    ax1.set_yticks(y)
    ax1.set_yticklabels(top_src['name'].values, fontsize=FONT_TICK)
    ax1.set_xlabel('Billions USD / year', fontsize=FONT_LABEL)
    ax1.set_title('(A) Top Sources: Subsidy Paid vs. Harm Caused',
                  fontsize=FONT_TITLE, fontweight='bold')
    ax1.legend(fontsize=FONT_ANNOT, loc='lower right')

    # ── Panel B: Income group breakdown ──
    total_harm = host['total_foreign_damage'].sum()
    income_order = ['LI', 'LMI', 'UMI', 'HI']
    inc_data = []
    for inc in income_order:
        g = host[host.income == inc]
        if len(g) == 0:
            continue
        inc_data.append({
            'income': inc,
            'label': INCOME_LABELS[inc],
            'extraction': g['foreign_extraction_suffered'].sum(),
            'displacement': g['foreign_displacement_suffered'].sum(),
            'total': g['total_foreign_damage'].sum(),
            'n': len(g),
            'mean_pct_rev': g.loc[g['fishery_revenue'] > 0, 'damage_pct'].mean(),
        })
    idf = pd.DataFrame(inc_data)

    y_inc = np.arange(len(idf))
    bars = ax2.barh(y_inc, idf['total'].values / 1e9, height=0.6,
                     color=[INCOME_COLORS[i] for i in idf['income']],
                     edgecolor='white', linewidth=0.8)

    for i, (_, r) in enumerate(idf.iterrows()):
        total_b = r['total'] / 1e9
        pct = r['total'] / total_harm * 100
        ax2.text(total_b + 0.15, i,
                 f'${total_b:.1f}B  ({pct:.0f}%)\n'
                 f'{r["n"]} countries, avg {r["mean_pct_rev"]:.0f}% of fishery rev',
                 va='center', fontsize=FONT_ANNOT, fontweight='bold',
                 color=INCOME_COLORS.get(r['income'], COL_DARK))

    ax2.set_yticks(y_inc)
    ax2.set_yticklabels(idf['label'].values, fontsize=FONT_LABEL)
    ax2.set_xlabel('Annual harm from foreign subsidized fleets ($B/yr)',
                   fontsize=FONT_LABEL)
    ax2.set_title('(B) Who Bears the Cost? Burden by Income Level',
                  fontsize=FONT_TITLE, fontweight='bold')

    # Annotation: developing countries
    dev_total = idf[idf.income.isin(['LI', 'LMI'])]['total'].sum()
    ax2.text(0.97, 0.05,
             f'Low + lower-middle income:\n'
             f'${dev_total/1e9:.1f}B/yr ({dev_total/total_harm*100:.0f}% of total)',
             transform=ax2.transAxes, fontsize=FONT_ANNOT,
             ha='right', va='bottom', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#fde8e0',
                       edgecolor=COL_CORAL, alpha=0.8))

    fig.tight_layout(w_pad=3)
    path = os.path.join(FIG_DIR, 's6_subsidy_sources_recipients.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {os.path.basename(path)}')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: POLICY CONNECTION — DISPLACEMENT + REFORM
# ═══════════════════════════════════════════════════════════════════════════════

def figure_3(host, impacts, scenarios, sub):
    """
    Panel A: The displacement channel — the paper's own finding.
             Decompose $4.2B total displacement into domestic vs foreign.
             Shows HOW subsidized DWF harms hosts (the mechanism).
    Panel B: Policy reform scenarios — what subsidy elimination achieves.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={'width_ratios': [1, 1]})

    # ── Panel A: The paper's displacement finding ──
    # Load full displacement data from revenue impact
    rev_off = pd.read_parquet(os.path.join(ROOT, 'prices',
                                            'eez_revenue_impact_offshore.parquet'))
    total_displacement = rev_off['rev_loss_off'].clip(lower=0).sum()

    # Foreign vs domestic from host_costs data
    foreign_disp = host['foreign_displacement_suffered'].sum()
    domestic_disp = total_displacement - foreign_disp

    # The TWO channels side by side
    categories = ['Displacement\n(Section 3+5)', 'Extraction\n(Section 4)']
    total_ext = host['foreign_extraction_suffered'].sum()
    total_harm = host['total_foreign_damage'].sum()

    # Use a clever layout: two bars, different scales indicated
    bar_x = [0, 1]
    vals = [total_displacement / 1e9, total_ext / 1e9]
    colors = [COL_ORANGE, COL_CORAL]

    bars = ax1.bar(bar_x, vals, width=0.55, color=colors,
                   edgecolor='white', linewidth=0.8, alpha=0.85)

    # Subdivision on displacement bar: domestic (gray) vs foreign (orange)
    domestic_h = domestic_disp / 1e9
    foreign_h = foreign_disp / 1e9
    ax1.bar(0, domestic_h, width=0.55, color='#bdc3c7', edgecolor='white',
            linewidth=0.8)
    ax1.bar(0, foreign_h, width=0.55, bottom=domestic_h, color=COL_ORANGE,
            edgecolor='white', linewidth=0.8)

    # Labels on bars
    ax1.text(0, vals[0] + 0.15, f'${vals[0]:.1f}B total', ha='center',
             fontsize=FONT_LABEL, fontweight='bold', color=COL_ORANGE)
    ax1.text(0, domestic_h * 0.5, f'Domestic\n${domestic_h:.1f}B',
             ha='center', fontsize=18, color=COL_DARK, va='center')
    ax1.text(0, domestic_h + foreign_h * 0.5,
             f'Foreign\n${foreign_h:.1f}B',
             ha='center', fontsize=18, color='white', fontweight='bold',
             va='center')

    ax1.text(1, vals[1] + 0.15, f'${vals[1]:.1f}B', ha='center',
             fontsize=FONT_LABEL, fontweight='bold', color=COL_CORAL)

    # Identification labels
    ax1.text(0, -1.8, 'Causally identified\n(DFI panel, t=-2.07*)',
             ha='center', fontsize=18, color=COL_GRAY, style='italic')
    ax1.text(1, -1.8, 'Top-down allocation\n(Pauly x AIS flags)',
             ha='center', fontsize=18, color=COL_GRAY, style='italic')

    # Combined total
    ax1.text(0.5, max(vals) * 0.92,
             f'Combined: ${total_harm/1e9:.1f}B/yr\n'
             f'harm to host countries',
             ha='center', fontsize=FONT_ANNOT, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor=COL_LIGHT,
                       edgecolor='gray', alpha=0.9))

    # Key insight annotation
    ax1.text(0.5, max(vals) * 0.72,
             'Displacement is small but proves the mechanism:\n'
             'dark fishing degrades fisheries, not just takes fish',
             ha='center', fontsize=18, color=COL_GRAY, style='italic')

    ax1.set_xticks(bar_x)
    ax1.set_xticklabels(categories, fontsize=FONT_TICK)
    ax1.set_ylabel('Billions USD / year', fontsize=FONT_LABEL)
    ax1.set_title('(A) Two Channels of Harm',
                  fontsize=FONT_TITLE, fontweight='bold')
    ax1.set_ylim(0, max(vals) * 1.2)

    # ── Panel B: Reform scenarios ──
    # Grouped bars: 3 scenarios x 3 Sala levels
    scenario_keys = [('CHN', 'Chinese fleet\nonly'),
                     ('Top-5', 'Top-5\nsubsidizers'),
                     ('Global', 'All subsidized\nfleets')]
    x = np.arange(len(scenario_keys))
    width = 0.22
    sala_colors = ['#abd9e9', COL_BLUE, COL_CORAL]
    sala_levels = [(0.54, '54%'), (0.65, '65%'), (0.75, '75%')]

    for j, (sala_val, sala_label) in enumerate(sala_levels):
        bars_vals = []
        for skey, _ in scenario_keys:
            row = scenarios[scenarios.scenario.str.contains(skey) &
                            (scenarios.sala_pct == sala_val)]
            val = (row['total_harm_avoided'].values[0] / 1e9
                   if len(row) > 0 else 0)
            bars_vals.append(val)

        b = ax2.bar(x + j * width, bars_vals, width,
                    label=f'Sala {sala_label}', color=sala_colors[j],
                    edgecolor='white', linewidth=0.4)
        for bar, v in zip(b, bars_vals):
            if v > 1:
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.2,
                         f'${v:.1f}B', ha='center', fontsize=18,
                         fontweight='bold')

    ax2.set_xticks(x + width)
    ax2.set_xticklabels([lab for _, lab in scenario_keys], fontsize=FONT_TICK)
    ax2.set_ylabel('Host-country harm avoided ($B/yr)', fontsize=FONT_LABEL)
    ax2.set_title('(B) What Subsidy Reform Achieves',
                  fontsize=FONT_TITLE, fontweight='bold')
    ax2.legend(fontsize=FONT_ANNOT, title='DWF that ceases\n(Sala et al. 2018)',
               title_fontsize=18, loc='upper left')
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.15)

    # Global total annotation
    s2_central = scenarios[scenarios.scenario.str.contains('Global') &
                           (scenarios.sala_pct == 0.65)].iloc[0]
    global_fuel = sub['fuel_subsidies'].sum()
    ax2.text(0.97, 0.95,
             f'Global reform (central):\n'
             f'Save ${global_fuel/1e9:.1f}B subsidies\n'
             f'Avoid ${s2_central["total_harm_avoided"]/1e9:.1f}B harm',
             transform=ax2.transAxes, fontsize=FONT_ANNOT,
             ha='right', va='top', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor=COL_LIGHT,
                       edgecolor='gray', alpha=0.9))

    fig.tight_layout(w_pad=3)
    path = os.path.join(FIG_DIR, 's6_subsidy_reform.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {os.path.basename(path)}')


def figure_4(host, impacts, scenarios, sub):
    """
    Panel A: Welfare waterfall — subsidy savings + DWL vs transfer.
    Panel B: Country net positions — decomposed stacked bars (top winners + losers).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5),
                                    gridspec_kw={'width_ratios': [1, 1.3]})

    sala = 0.65
    global_fuel = sub['fuel_subsidies'].sum()
    total_disp = impacts['displacement_attributed'].sum()

    # ── Panel A: Welfare waterfall ──
    sub_saved = global_fuel / 1e9
    dwl_rec = total_disp * sala / 1e9
    fish_rec = host['total_foreign_damage'].sum() * sala / 1e9
    ext_lost = impacts['extraction_corrected'].sum() * sala / 1e9
    net_welfare = sub_saved + dwl_rec

    labels = ['Subsidies\nsaved', 'DWL\nrecovered',
              'Host fish\nrecovered', 'Fleet catch\nlost',
              'NET GLOBAL\nWELFARE']
    vals = [sub_saved, dwl_rec, fish_rec, -ext_lost, net_welfare]
    colors = [COL_GREEN, COL_GREEN, COL_BLUE, COL_CORAL, COL_DARK]

    bars = ax1.bar(range(5), vals, color=colors, edgecolor='white',
                   linewidth=0.8, width=0.6)

    for i, v in enumerate(vals):
        y_off = 0.25 if v >= 0 else -0.6
        ax1.text(i, v + y_off, f'${abs(v):.1f}B', ha='center',
                 fontsize=FONT_LABEL, fontweight='bold', color=colors[i])

    # Annotation
    ax1.text(0.5, 0.92,
             'Extraction is a transfer: host gains = fleet losses\n'
             'Only subsidies saved + DWL recovered are NET welfare',
             transform=ax1.transAxes, fontsize=18, ha='center',
             va='top', style='italic', color=COL_GRAY,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8f8f8',
                       edgecolor='#cccccc', alpha=0.9))

    ax1.axhline(0, color='black', linewidth=0.5)
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(labels, fontsize=FONT_TICK)
    ax1.set_ylabel('Billions USD / year', fontsize=FONT_LABEL)
    ax1.set_title(f'(A) Global Welfare from Eliminating Fuel Subsidies\n(Sala {sala:.0%})',
                  fontsize=FONT_TITLE, fontweight='bold')

    # ── Panel B: Country net positions ──
    # Load welfare positions
    welfare_path = os.path.join(os.path.dirname(__file__),
                                'fuel_subsidy_welfare_positions.parquet')
    if not os.path.exists(welfare_path):
        ax2.text(0.5, 0.5, 'welfare_positions.parquet not found',
                 transform=ax2.transAxes, ha='center')
    else:
        welfare = pd.read_parquet(welfare_path)

        top_win = welfare.nlargest(8, 'net_position')
        top_lose = welfare.nsmallest(7, 'net_position')
        top_both = pd.concat([top_lose, top_win]).sort_values('net_position')

        NAME_MAP = {
            'CHN': 'China', 'TWN': 'Taiwan', 'KOR': 'S. Korea', 'JPN': 'Japan',
            'GBR': 'UK', 'PHL': 'Philippines', 'IND': 'India', 'PER': 'Peru',
            'MRT': 'Mauritania', 'NOR': 'Norway', 'THA': 'Thailand',
            'ESP': 'Spain', 'IDN': 'Indonesia', 'ECU': 'Ecuador',
            'FRO': 'Faroe Is.', 'PYF': 'Fr. Polynesia', 'RUS': 'Russia',
            'GRL': 'Greenland', 'ISL': 'Iceland', 'IRN': 'Iran',
            'FRA': 'France', 'DNK': 'Denmark', 'MEX': 'Mexico',
        }

        y_pos = np.arange(len(top_both))
        for i, (_, r) in enumerate(top_both.iterrows()):
            # Positive components (green + blue)
            ax2.barh(i, r['subsidy_saved'] / 1e9, height=0.65,
                     color=COL_GREEN, edgecolor='white', linewidth=0.5,
                     label='Subsidy saved (taxpayers)' if i == 0 else '')
            ax2.barh(i, r['fish_recovered'] / 1e9,
                     left=r['subsidy_saved'] / 1e9, height=0.65,
                     color=COL_BLUE, edgecolor='white', linewidth=0.5,
                     label='Fish recovered (host EEZ)' if i == 0 else '')
            # Negative component (red)
            ax2.barh(i, -r['extraction_lost'] / 1e9, height=0.65,
                     color=COL_CORAL, edgecolor='white', linewidth=0.5,
                     label='Extraction lost (fleet operators)' if i == 0 else '')

        # Net position diamonds
        for i, (_, r) in enumerate(top_both.iterrows()):
            net_b = r['net_position'] / 1e9
            color = COL_GREEN if net_b > 0 else COL_CORAL
            ax2.plot(net_b, i, 'D', color=color, markersize=5, zorder=10)
            ha = 'left' if net_b >= 0 else 'right'
            offset = 0.06 if net_b >= 0 else -0.06
            ax2.text(net_b + offset, i, f'${net_b:+.2f}B',
                     va='center', ha=ha, fontsize=18, fontweight='bold',
                     color=color)

        names = [NAME_MAP.get(r['iso3'], r.get('name', r['iso3']))
                 for _, r in top_both.iterrows()]
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(names, fontsize=FONT_TICK)
        ax2.axvline(0, color='black', linewidth=0.8)
        ax2.set_xlabel('Billions USD / year', fontsize=FONT_LABEL)
        ax2.set_title(f'(B) Country Net Position Under Reform (Sala {sala:.0%})',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax2.legend(fontsize=FONT_ANNOT, loc='lower right')

        # Summary box
        n_win = (welfare['net_position'] > 0).sum()
        n_lose = (welfare['net_position'] <= 0).sum()
        ax2.text(0.03, 0.97,
                 f'Winners: {n_win}  |  Losers: {n_lose}\n'
                 f'Global net: ${net_welfare:+.1f}B/yr',
                 transform=ax2.transAxes, fontsize=FONT_ANNOT,
                 ha='left', va='top',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0',
                           edgecolor='gray', alpha=0.8))

    fig.tight_layout(w_pad=3)
    path = os.path.join(FIG_DIR, 's6_subsidy_welfare.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {os.path.basename(path)}')


def main():
    print("Generating publication figures for Section 6.7...")
    host, impacts, scenarios, sub = load()
    figure_1(host, impacts, sub)
    figure_2(host, impacts, sub)
    figure_3(host, impacts, scenarios, sub)
    figure_4(host, impacts, scenarios, sub)
    print("Done.")


if __name__ == '__main__':
    main()
