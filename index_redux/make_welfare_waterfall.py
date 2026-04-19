#!/usr/bin/env python3
"""
make_welfare_waterfall.py — "The Fisherman's Dollar" Figure
============================================================
Single-panel waterfall for Section 5 (Welfare):
  Revenue decomposition at median exposed developing country.

Uses β₃ coefficients from Table 5.1 (directly measured, 58 EEZs):
  Catch:   β₃ = -2.070  (t = -3.18**)
  Price:   β₃ = +0.448  (t = +2.50*)
  Revenue: β₃ = -1.626  (t = -2.47*)

Formula: pct_change = exp(β₃ × DFI) - 1

Usage:
    python3 -m index_redux.make_welfare_waterfall
"""

import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
FINAL_FIG_DIR = os.path.join(ROOT, 'final_draft')

os.makedirs(FIG_DIR, exist_ok=True)

# ── Regression coefficients from Table 5.1 Panel A ──
BETA_CATCH = -2.070
BETA_PRICE = +0.448
BETA_REV = -1.626

# ── Style ──
DPI = 300
COL_GREEN = '#27ae60'
COL_RED = '#c0392b'
COL_TEAL = '#2980b9'
COL_DARK = '#2c3e50'

plt.rcParams.update({
    'font.size': 12,
    'figure.facecolor': '#ffffff',
    'axes.facecolor': '#f8f9fa',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#cccccc',
    'axes.labelcolor': '#1a1a1a',
    'xtick.color': '#555555',
    'ytick.color': '#555555',
    'grid.color': '#dddddd',
    'grid.alpha': 0.5,
})


def per_100(dfi):
    """Compute per-$100 decomposition at a given DFI level."""
    pct_catch = np.exp(BETA_CATCH * dfi) - 1
    pct_price = np.exp(BETA_PRICE * dfi) - 1

    baseline = 1.0
    catch_loss = baseline * pct_catch           # negative
    remaining = baseline + catch_loss           # revenue at old prices, reduced catch
    price_offset = remaining * pct_price        # price gain on reduced catch volume
    net = remaining + price_offset

    return {
        'baseline': baseline,
        'catch_loss': catch_loss,
        'remaining': remaining,
        'price_offset': price_offset,
        'net': net,
        'pct_catch': pct_catch,
        'pct_price': pct_price,
    }


def make_waterfall_figure():
    """Single-panel waterfall: The Fisherman's Dollar."""

    dfi = 0.20  # median among 83 EEZs with positive offshore DFI
    d = per_100(dfi)

    fig, ax = plt.subplots(figsize=(10, 8))

    # ── Bar geometry ──
    # Bar 1: Baseline (0 → 100)
    # Bar 2: Catch loss (hangs from 100 down to remaining)
    # Bar 3: Price offset (sits on remaining, goes up)
    # Bar 4: Net revenue (0 → net)
    bar_x = [0, 1, 2, 3.2]  # slight gap before Net
    bar_bottoms = [0, d['remaining'], d['remaining'], 0]
    bar_heights = [d['baseline'], abs(d['catch_loss']), d['price_offset'], d['net']]
    bar_colors = [COL_GREEN, COL_RED, COL_TEAL, COL_DARK]
    bar_width = 0.62

    bars = ax.bar(bar_x, bar_heights, bottom=bar_bottoms, color=bar_colors,
                  edgecolor='white', linewidth=1.5, width=bar_width, zorder=3)

    # ── Connector lines ──
    ax.plot([bar_x[0] + bar_width/2, bar_x[1] - bar_width/2],
            [d['baseline'], d['baseline']],
            color='#bdc3c7', linewidth=1, linestyle='--', zorder=2)
    ax.plot([bar_x[1] + bar_width/2, bar_x[2] - bar_width/2],
            [d['remaining'], d['remaining']],
            color='#bdc3c7', linewidth=1, linestyle='--', zorder=2)
    ax.plot([bar_x[2] + bar_width/2, bar_x[3] - bar_width/2],
            [d['remaining'] + d['price_offset'], d['remaining'] + d['price_offset']],
            color='#bdc3c7', linewidth=1, linestyle='--', zorder=2)

    # ── Value labels ──
    # Baseline
    ax.text(bar_x[0], d['baseline'] + 0.025, '$1.00', ha='center', fontsize=22,
            fontweight='bold', color=COL_GREEN)

    # Catch loss (inside red bar)
    ax.text(bar_x[1], d['remaining'] + abs(d['catch_loss'])/2,
            f'\u2212${abs(d["catch_loss"]):.2f}',
            ha='center', va='center', fontsize=21, fontweight='bold', color='white')

    # Price offset (above teal bar — bar is too small for interior text)
    price_top = d['remaining'] + d['price_offset']
    ax.text(bar_x[2], price_top + 0.025,
            f'+${d["price_offset"]:.2f}',
            ha='center', va='bottom', fontsize=18, fontweight='bold', color=COL_TEAL)

    # Net revenue
    ax.text(bar_x[3], d['net'] + 0.025, f'${d["net"]:.2f}', ha='center', fontsize=22,
            fontweight='bold', color=COL_DARK)

    # ── Percentage annotations (below/above bars, italic) ──
    ax.text(bar_x[1], d['remaining'] - 0.04,
            f'catch {d["pct_catch"]:+.0%}', ha='center', fontsize=14,
            color=COL_RED, style='italic')
    ax.text(bar_x[2], price_top + 0.09,
            f'price {d["pct_price"]:+.0%}', ha='center', fontsize=14,
            color=COL_TEAL, style='italic')

    # ── Loss bracket on right side ──
    bracket_x = bar_x[3] + bar_width/2 + 0.25
    ax.annotate('', xy=(bracket_x, d['net']), xytext=(bracket_x, d['baseline']),
                arrowprops=dict(arrowstyle='<->', color=COL_RED, lw=2.2,
                                shrinkA=0, shrinkB=0))
    loss_cents = (d['baseline'] - d['net']) * 100
    ax.text(bracket_x + 0.12, (d['baseline'] + d['net']) / 2,
            f'{loss_cents:.0f}\u00a2\nlost',
            ha='left', va='center', fontsize=19, fontweight='bold', color=COL_RED)

    # ── Axes ──
    ax.set_xticks(bar_x)
    ax.set_xticklabels(['Baseline\nrevenue', 'Catch\ndecline', 'Price\noffset',
                         'Net\nrevenue'], fontsize=15)
    ax.set_ylabel('Revenue per $1 baseline (IUU-target species)', fontsize=16)
    ax.set_ylim(0, 1.16)
    ax.set_xlim(-0.55, 4.1)
    ax.tick_params(labelsize=13)

    # ── Title ──
    ax.set_title(f'The Fisherman\'s Dollar: Median Affected EEZ (DFI = {dfi:.2f})',
                 fontsize=17, fontweight='bold', pad=12, loc='left')

    ax.grid(axis='y', linewidth=0.3, zorder=1)

    fig.tight_layout()

    for path in [os.path.join(FIG_DIR, 's5_welfare_waterfall.png'),
                 os.path.join(FINAL_FIG_DIR, 's5_welfare_waterfall.png')]:
        fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
        print(f'Saved: {path}')

    plt.close(fig)


if __name__ == '__main__':
    print('=' * 50)
    print('WELFARE WATERFALL — The Fisherman\'s Dollar')
    print('=' * 50)
    make_waterfall_figure()
    print('Done.')
