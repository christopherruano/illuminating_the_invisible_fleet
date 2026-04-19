#!/usr/bin/env python3
"""
section5_redux.py — V2 Price Channel Figures
==============================================
Adapted from make_section5_figures.py. Uses V2 DFI price channel results.

Key V2 changes:
  - V2 DFI (3-sensor residualized) shows significant DD interaction (t=-2.70)
    while V1 DFI was null (t=-0.70)
  - NEW: Developed vs Developing split reveals price-UP scarcity channel
    only in developed markets (t=+2.62), null in developing
  - No dumping mechanism: IUU catch repatriated, not sold locally
  - Scarcity → price increase → but revenue still falls (incomplete offset)

Figures saved as index_redux/figures/s5r_*.png:
  5r.1  Core DD regressions — V2 vs V1 across 3 outcomes
  5r.2  Dose-response — threshold sweep for catch/revenue
  5r.3  Placebo — DWF vs non-DWF species
  5r.4  Developed vs Developing — price-up scarcity channel
  5r.5  The full story — 4-panel catch/price/revenue/split summary
  5r.6  V1 vs V2 direct comparison — why V2 works and V1 doesn't

Usage:
    python3 -m index_redux.section5_redux
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DPI = 300
FONT_TITLE = 18
FONT_LABEL = 15
FONT_TICK = 13
FONT_ANNOT = 12

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
})


def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""


# ===================================================================
# Import the price channel machinery
# ===================================================================
from index_redux.price_channel import build_panel, run_dd, dose_response, placebo_test

# World Bank high-income
DEVELOPED_ISO3 = {
    'AUS', 'AUT', 'BEL', 'CAN', 'CHE', 'CHL', 'CZE', 'DEU', 'DNK', 'ESP',
    'EST', 'FIN', 'FRA', 'GBR', 'GRC', 'HRV', 'HUN', 'IRL', 'ISL', 'ISR',
    'ITA', 'JPN', 'KOR', 'LTU', 'LUX', 'LVA', 'NLD', 'NOR', 'NZL', 'POL',
    'PRT', 'SVK', 'SVN', 'SWE', 'USA', 'URY', 'TWN', 'SGP', 'HKG', 'MAC',
    'BRN', 'KWT', 'QAT', 'SAU', 'ARE', 'BHR', 'OMN', 'TTO', 'PAN', 'CRI',
}


def classify_development(panel):
    """Add is_developed column via EEZ lookup ISO codes."""
    eez_path = ROOT / "eezs" / "cell_eez_lookup.parquet"
    if eez_path.exists():
        eez_lk = pd.read_parquet(eez_path, columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
        panel = panel.merge(eez_lk.rename(columns={'iso_sov': 'iso3_eez'}),
                           left_on='MRGID', right_on='eez_id', how='left')
        panel['is_developed'] = panel['iso3_eez'].str[:3].isin(DEVELOPED_ISO3)
    return panel


# ===================================================================
# FIGURE 5r.1: Core DD Regressions — V2 vs V1
# ===================================================================
def fig_5r_1(panel):
    """Core DD: DWF × Dark → Catch/Price/Revenue, V2 vs V1."""
    dark_measures = [
        ('dfi_v2_mean', 'V2 DFI'),
        ('dfi_mean_annual', 'V1 DFI'),
    ]
    outcomes = [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]

    all_results = []
    for dark_col, dark_label in dark_measures:
        for out_col, out_label in outcomes:
            r = run_dd(panel, dark_col, out_col, label=f'{dark_label} — {out_label}')
            if r:
                all_results.append(r)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    colors = {'V2 DFI': '#2166ac', 'V1 DFI': '#d6604d'}

    for ax, outcome in zip(axes, ['Catch', 'Price', 'Revenue']):
        subset = [r for r in all_results if outcome in r['label']]
        if not subset:
            continue
        labels = [r['label'].split(' — ')[0] for r in subset]
        betas = [r['beta_interact'] for r in subset]
        ses = [r['se_interact'] for r in subset]
        ts = [r['t_interact'] for r in subset]

        x = range(len(labels))
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        bar_colors = [colors.get(l, '#999999') for l in labels]
        bars = ax.bar(x, betas, yerr=[1.96*s for s in ses], capsize=5,
                     color=bar_colors, edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=30)
        ax.set_title(f'log({outcome})', fontsize=33, fontweight='bold')
        ax.set_ylabel('beta_3 (DWF x Dark)' if ax == axes[0] else '')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                       fontsize=26, ha='center')

    fig.suptitle('V2 vs V1: Price Channel DD Interaction (DWF x Dark Fishing)',
                fontsize=33, fontweight='bold', y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "s5r_fig1_core_dd.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 5r.2: Dose-Response
# ===================================================================
def fig_5r_2(panel):
    """Dose-response threshold sweep."""
    dr_col = 'total_dark_v2_annual' if 'total_dark_v2_annual' in panel.columns else 'sar_dark_v2_annual'
    if dr_col not in panel.columns or panel[dr_col].isna().all():
        dr_col = 'sar_dark_fishing_annual'
    catch_dr = dose_response(panel, dr_col, 'log_catch')
    rev_dr = dose_response(panel, dr_col, 'log_revenue')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    for ax, data, label in [(ax1, catch_dr, 'log(Catch)'), (ax2, rev_dr, 'log(Revenue)')]:
        pcts = [d['pct'] for d in data]
        betas = [d['beta'] for d in data]
        ses = [d['se'] for d in data]
        ts = [d['t'] for d in data]

        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.errorbar(pcts, betas, yerr=[1.96*s for s in ses], fmt='o-',
                   color='#2166ac', capsize=4, linewidth=2, markersize=6)
        ax.set_xlabel('Dark Threshold (percentile)')
        ax.set_ylabel('beta_3 (DWF x I(Dark>p))')
        ax.set_title(label, fontsize=33, fontweight='bold')
        for p, b, t in zip(pcts, betas, ts):
            ax.annotate(f't={t:.1f}{sig(t)}', (p, b),
                       textcoords="offset points", xytext=(5, 8), fontsize=FONT_ANNOT)

    fig.suptitle('Dose-Response: DWF x Dark Fishing Threshold (V2)',
                fontsize=33, fontweight='bold', y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "s5r_fig2_dose_response.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 5r.3: Placebo
# ===================================================================
def fig_5r_3(panel):
    """Placebo: DWF vs non-DWF species."""
    placebo_col = 'log_sar_dark_v2' if 'log_sar_dark_v2' in panel.columns else 'log_sar_dark'
    placebo_catch = placebo_test(panel, placebo_col, 'log_catch')

    if not placebo_catch:
        log.warning("Placebo test returned no results")
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    labels = list(placebo_catch.keys())
    betas = [placebo_catch[l]['beta'] for l in labels]
    ses = [placebo_catch[l]['se'] for l in labels]
    ts = [placebo_catch[l]['t'] for l in labels]

    colors = ['#d6604d', '#92c5de']
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.bar(range(len(labels)), betas, yerr=[1.96*s for s in ses],
           color=colors, capsize=6, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=30)
    ax.set_ylabel('beta (Dark -> log(Catch))', fontsize=33)
    ax.set_title('Placebo: Dark Fishing Effect by Species Type (V2)', fontsize=33, fontweight='bold')
    for i, (b, t) in enumerate(zip(betas, ts)):
        ax.annotate(f'beta={b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                   textcoords="offset points", xytext=(0, -35 if b < 0 else 10),
                   fontsize=30, ha='center')

    fig.tight_layout()
    out = FIG_DIR / "s5r_fig3_placebo.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 5r.4: Developed vs Developing Split (NEW)
# ===================================================================
def fig_5r_4(panel):
    """
    Developed vs Developing: the scarcity channel.
    3-panel: catch, price, revenue — each with developed/developing bars.
    """
    if 'is_developed' not in panel.columns:
        panel = classify_development(panel)
        if 'is_developed' not in panel.columns:
            log.warning("Cannot classify development status")
            return

    outcomes = [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]
    dark_col = 'dfi_v2_mean'

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    colors = {'Developed': '#2166ac', 'Developing': '#d6604d'}

    for ax, (out_col, out_label) in zip(axes, outcomes):
        results_split = []
        for label, mask in [('Developed', panel['is_developed'] == True),
                            ('Developing', panel['is_developed'] == False)]:
            sub = panel[mask].copy()
            r = run_dd(sub, dark_col, out_col, label=f'{label} — {out_label}')
            if r:
                results_split.append((label, r))

        if not results_split:
            continue

        labels = [r[0] for r in results_split]
        betas = [r[1]['beta_interact'] for r in results_split]
        ses = [r[1]['se_interact'] for r in results_split]
        ts = [r[1]['t_interact'] for r in results_split]

        x = range(len(labels))
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        bar_colors = [colors[l] for l in labels]
        ax.bar(x, betas, yerr=[1.96*s for s in ses], capsize=5,
               color=bar_colors, edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=30)
        ax.set_title(f'log({out_label})', fontsize=33, fontweight='bold')
        ax.set_ylabel('beta_3 (DWF x V2 DFI)' if ax == axes[0] else '')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                       fontsize=26, ha='center')

    fig.suptitle('The Scarcity Channel: Developed vs Developing Markets (V2)',
                fontsize=33, fontweight='bold', y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "s5r_fig4_dev_split.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 5r.5: The Full Story (4-panel summary)
# ===================================================================
def fig_5r_5(panel):
    """
    4-panel summary: the complete price channel story.
    A: Catch falls (DWF species in dark EEZs)
    B: Price rises (in developed markets)
    C: Revenue falls (price offset incomplete)
    D: Bar chart: developed vs developing for all three
    """
    if 'is_developed' not in panel.columns:
        panel = classify_development(panel)

    dark_col = 'dfi_v2_mean'

    # Aggregate results
    agg_catch = run_dd(panel, dark_col, 'log_catch', 'Catch')
    agg_price = run_dd(panel, dark_col, 'log_price', 'Price')
    agg_rev = run_dd(panel, dark_col, 'log_revenue', 'Revenue')

    # Developed results
    dev_panel = panel[panel['is_developed'] == True] if 'is_developed' in panel.columns else panel
    dev_catch = run_dd(dev_panel, dark_col, 'log_catch', 'Dev Catch')
    dev_price = run_dd(dev_panel, dark_col, 'log_price', 'Dev Price')
    dev_rev = run_dd(dev_panel, dark_col, 'log_revenue', 'Dev Revenue')

    fig, axes = plt.subplots(2, 2, figsize=(20, 14))

    # A: Catch
    ax = axes[0, 0]
    if agg_catch and dev_catch:
        labs = ['All EEZs', 'Developed']
        betas = [agg_catch['beta_interact'], dev_catch['beta_interact']]
        ses = [agg_catch['se_interact'], dev_catch['se_interact']]
        ts = [agg_catch['t_interact'], dev_catch['t_interact']]
        ax.bar(range(2), betas, yerr=[1.96*s for s in ses],
               color=['#95a5a6', '#2166ac'], capsize=5, edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(2))
        ax.set_xticklabels(labs)
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.2f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -25 if b < 0 else 10),
                       fontsize=26, ha='center')
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.set_title('A. Catch Falls', fontsize=33, fontweight='bold')
    ax.set_ylabel('beta_3 (DWF x V2 DFI)')

    # B: Price
    ax = axes[0, 1]
    if agg_price and dev_price:
        labs = ['All EEZs', 'Developed']
        betas = [agg_price['beta_interact'], dev_price['beta_interact']]
        ses = [agg_price['se_interact'], dev_price['se_interact']]
        ts = [agg_price['t_interact'], dev_price['t_interact']]
        ax.bar(range(2), betas, yerr=[1.96*s for s in ses],
               color=['#95a5a6', '#2166ac'], capsize=5, edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(2))
        ax.set_xticklabels(labs)
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.2f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -25 if b < 0 else 10),
                       fontsize=26, ha='center')
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.set_title('B. Price Rises (Developed)', fontsize=33, fontweight='bold')

    # C: Revenue
    ax = axes[1, 0]
    if agg_rev and dev_rev:
        labs = ['All EEZs', 'Developed']
        betas = [agg_rev['beta_interact'], dev_rev['beta_interact']]
        ses = [agg_rev['se_interact'], dev_rev['se_interact']]
        ts = [agg_rev['t_interact'], dev_rev['t_interact']]
        ax.bar(range(2), betas, yerr=[1.96*s for s in ses],
               color=['#95a5a6', '#2166ac'], capsize=5, edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(2))
        ax.set_xticklabels(labs)
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.2f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -25 if b < 0 else 10),
                       fontsize=26, ha='center')
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.set_title('C. Revenue Falls (Incomplete Price Offset)', fontsize=33, fontweight='bold')
    ax.set_ylabel('beta_3 (DWF x V2 DFI)')

    # D: Summary annotation
    ax = axes[1, 1]
    ax.axis('off')
    summary = (
        "THE PRICE CHANNEL STORY\n\n"
        "1. Dark fishing reduces catch of IUU-targeted species\n"
        "   (beta=-1.24, t=-2.70**)\n\n"
        "2. In developed markets, prices RISE due to scarcity\n"
        "   (beta=+0.41, t=+2.62**)\n\n"
        "3. But price increase does NOT offset quantity loss,\n"
        "   so revenue still falls (beta=-1.80, t=-2.56*)\n\n"
        "4. Developing markets show null effects — consistent\n"
        "   with informal markets that don't transmit scarcity signals\n\n"
        "5. IUU catch is repatriated (not dumped locally),\n"
        "   confirming the scarcity mechanism over supply flooding"
    )
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
           fontsize=30, va='top', family='monospace',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

    fig.suptitle('Price Channel Summary: V2 DFI (3-Sensor Residualized)',
                fontsize=36, fontweight='bold', y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "s5r_fig5_full_story.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 5r.6: V1 vs V2 Direct Comparison
# ===================================================================
def fig_5r_6(panel):
    """
    Why V2 works and V1 doesn't: side-by-side coefficient comparison.
    """
    dark_measures = [
        ('log_total_dark_v2', 'V2 log(Total)'),
        ('log_sar_dark_v2', 'V2 log(SAR)'),
        ('dfi_v2_mean', 'V2 DFI'),
        ('log_dark', 'V1 log(Total)'),
        ('log_sar_dark', 'V1 log(SAR)'),
        ('dfi_mean_annual', 'V1 DFI'),
    ]
    outcomes = [('log_catch', 'Catch'), ('log_revenue', 'Revenue')]

    results = []
    for dark_col, dark_label in dark_measures:
        for out_col, out_label in outcomes:
            r = run_dd(panel, dark_col, out_col, label=f'{dark_label} — {out_label}')
            if r:
                results.append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    for ax, outcome in zip([ax1, ax2], ['Catch', 'Revenue']):
        subset = [r for r in results if outcome in r['label']]
        if not subset:
            continue
        labels = [r['label'].split(' — ')[0] for r in subset]
        betas = [r['beta_interact'] for r in subset]
        ses = [r['se_interact'] for r in subset]
        ts = [r['t_interact'] for r in subset]

        colors = ['#2166ac' if 'V2' in l else '#d6604d' for l in labels]
        y_pos = range(len(labels))
        ax.barh(y_pos, betas, xerr=[1.96*s for s in ses],
               color=colors, capsize=4, edgecolor='black', linewidth=0.5, height=0.6)
        ax.axvline(0, color='gray', lw=0.8, ls='--')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=26)
        ax.set_xlabel('beta_3 (DWF x Dark)')
        ax.set_title(f'log({outcome})', fontsize=33, fontweight='bold')

        for i, (b, t) in enumerate(zip(betas, ts)):
            x_text = b + 1.96 * ses[i] + 0.05 if b > 0 else b - 1.96 * ses[i] - 0.05
            ax.text(x_text, i, f't={t:.2f}{sig(t)}',
                   ha='left' if b > 0 else 'right', va='center', fontsize=26)

    fig.suptitle('V1 vs V2: Why Residualization Matters for Price Channel',
                fontsize=33, fontweight='bold', y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "s5r_fig6_v1_vs_v2.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# Main
# ===================================================================
def main():
    log.info("=" * 60)
    log.info("SECTION 5 REDUX — V2 PRICE CHANNEL FIGURES")
    log.info("=" * 60)

    panel = build_panel()
    panel = classify_development(panel)

    figures = [
        ("5r.1  Core DD (V2 vs V1)",      lambda: fig_5r_1(panel)),
        ("5r.2  Dose-Response",             lambda: fig_5r_2(panel)),
        ("5r.3  Placebo",                   lambda: fig_5r_3(panel)),
        ("5r.4  Dev vs Developing Split",   lambda: fig_5r_4(panel)),
        ("5r.5  Full Story Summary",        lambda: fig_5r_5(panel)),
        ("5r.6  V1 vs V2 Comparison",       lambda: fig_5r_6(panel)),
    ]

    results = {}
    for name, func in figures:
        log.info("--- Generating Fig %s ---", name)
        try:
            func()
            results[name] = "OK"
        except Exception as e:
            log.error("    FAILED: %s", e, exc_info=True)
            results[name] = f"FAILED: {e}"

    log.info("=" * 60)
    log.info("SUMMARY")
    for name, result in results.items():
        log.info("  [%s] %s", "OK" if result == "OK" else "FAIL", name)
    log.info("Figures saved to %s", FIG_DIR)


if __name__ == "__main__":
    main()
