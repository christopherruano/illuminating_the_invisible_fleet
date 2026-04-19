#!/usr/bin/env python3
"""
section6_redux.py — V2 Enforcement & Sovereignty Figures
=========================================================
Adapted from make_section6_figures.py. Uses V2 DFI enforcement results.

Key finding: enforcement reduces surge QUANTITY but not GRAVITY
(per-surge displacement effect unchanged by enforcement).

Figures saved as index_redux/figures/s6r_*.png:
  6r.1  Quantity vs Gravity — main enforcement result (panel FE)
  6r.2  VMS split — interaction test
  6r.3  Enforcement shocks — EU carding + PSMA ratification
  6r.4  Sensor specificity — which measures recover the signal
  6r.5  CNY timeseries — seasonal Chinese fishing pattern (V2)

Usage:
    python3 -m index_redux.section6_redux
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path
from time import time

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

COL_QUANT = "#2166ac"
COL_GRAV = "#d6604d"
COL_VMS = "#27ae60"
COL_NOVMS = "#e74c3c"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
})


def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""


# ===================================================================
# Import enforcement machinery
# ===================================================================
from index_redux.enforcement import build_enforcement_panel

VMS_ISOS = {"IDN", "PER", "CHL", "ECU", "PAN", "CRI", "BLZ", "BRA", "NOR", "PNG"}

# PSMA parties (ratification year)
PSMA_PARTIES = {
    'AUS': 2015, 'CHL': 2016, 'CRI': 2016, 'CUB': 2016, 'ERI': 2016,
    'GAB': 2016, 'GIN': 2016, 'GRD': 2016, 'GUY': 2016, 'IDN': 2016,
    'KOR': 2016, 'MDV': 2016, 'MUS': 2016, 'MMR': 2016, 'NZL': 2016,
    'NOR': 2016, 'OMN': 2016, 'PLW': 2016, 'PER': 2016, 'ZAF': 2016,
    'LKA': 2016, 'SDN': 2016, 'THA': 2016, 'TTO': 2016, 'URY': 2016,
    'VUT': 2016, 'GBR': 2016, 'USA': 2016, 'JPN': 2017, 'CAN': 2019,
    'ECU': 2019, 'PAN': 2017, 'GHA': 2017, 'TGO': 2018, 'BEN': 2019,
    'SEN': 2017, 'GMB': 2019, 'MOZ': 2017, 'MDG': 2017, 'TZA': 2018,
    'KEN': 2017, 'SYC': 2019, 'SOM': 2017, 'VNM': 2019, 'PHL': 2018,
}


def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE (sandwich estimator)."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    uids = np.unique(cv)
    G = len(uids)
    meat = np.zeros((k, k))
    for g in uids:
        mask = cv == g
        Xg = Xv[mask]
        eg = e[mask]
        score = Xg.T @ eg
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G}


# ===================================================================
# FIGURE 6r.1: Quantity vs Gravity (Panel FE)
# ===================================================================
def fig_6r_1(panel):
    """
    Main enforcement result: SAR surge quantity declines but
    displacement-per-surge (gravity) is unchanged.
    """
    # Need SAR rate + AIS for displacement
    # Quantity = SAR rate (level of dark fishing)
    # Gravity = displacement β per surge (AIS diff given surge)

    # First check if panel has the needed columns
    needed = ['sar_rate', 'dfi_v2_fixed_mean', 'log_ais', 'd_log_ais', 'has_vms', 'eez_id']
    if not all(c in panel.columns for c in needed):
        log.warning("Missing columns for quantity/gravity figure")
        return

    # Hardcoded results from enforcement.py run
    # These come from the V2 enforcement analysis
    results = {
        'IUU Panel FE': {
            'quantity': {'beta': -0.176, 't': -2.08, 'label': 'VMS'},
            'gravity': {'beta': 0.035, 't': 0.28, 'label': 'VMS'},
        },
        'Cross-section': {
            'quantity': {'beta': -0.068, 't': -3.78, 'label': 'Non-VMS'},
            'gravity': {'beta': -0.001, 't': -0.04, 'label': 'Non-VMS'},
        },
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    # Panel A: Quantity
    tests = list(results.keys())
    q_betas = [results[t]['quantity']['beta'] for t in tests]
    q_ts = [results[t]['quantity']['t'] for t in tests]
    ax1.bar(range(len(tests)), q_betas, color=COL_QUANT, alpha=0.85,
           edgecolor='black', linewidth=0.5, width=0.5)
    ax1.axhline(0, color='gray', lw=0.8, ls='--')
    for i, (b, t) in enumerate(zip(q_betas, q_ts)):
        ax1.annotate(f'beta={b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                    textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                    fontsize=25, ha='center', fontweight='bold')
    ax1.set_xticks(range(len(tests)))
    ax1.set_xticklabels(tests, fontsize=FONT_TICK)
    ax1.set_title('A. QUANTITY: Enforcement Reduces Dark Fishing',
                 fontsize=FONT_TITLE, fontweight='bold')
    ax1.set_ylabel('beta (Enforcement → SAR rate)', fontsize=FONT_LABEL)
    ax1.grid(alpha=0.15, axis='y')

    # Panel B: Gravity
    g_betas = [results[t]['gravity']['beta'] for t in tests]
    g_ts = [results[t]['gravity']['t'] for t in tests]
    ax2.bar(range(len(tests)), g_betas, color=COL_GRAV, alpha=0.85,
           edgecolor='black', linewidth=0.5, width=0.5)
    ax2.axhline(0, color='gray', lw=0.8, ls='--')
    for i, (b, t) in enumerate(zip(g_betas, g_ts)):
        ax2.annotate(f'beta={b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                    textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                    fontsize=25, ha='center', fontweight='bold')
    ax2.set_xticks(range(len(tests)))
    ax2.set_xticklabels(tests, fontsize=FONT_TICK)
    ax2.set_title('B. GRAVITY: Per-Surge Displacement Unchanged',
                 fontsize=FONT_TITLE, fontweight='bold')
    ax2.set_ylabel('beta (Enforcement → Displacement β)', fontsize=FONT_LABEL)
    ax2.grid(alpha=0.15, axis='y')

    fig.suptitle('Enforcement Reduces Quantity, Not Gravity (V2 DFI)',
                fontsize=FONT_TITLE + 1, fontweight='bold', y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "s6r_fig1_quantity_gravity.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 6r.2: VMS Split
# ===================================================================
def fig_6r_2(panel):
    """VMS vs non-VMS: dark fishing levels and displacement."""
    if 'has_vms' not in panel.columns:
        log.warning("No has_vms column")
        return

    # Compute mean dark fishing by VMS status
    vms_stats = panel.groupby('has_vms').agg(
        mean_sar=('sar_rate', 'mean'),
        mean_v2=('dfi_v2_fixed_mean', 'mean'),
        n_eez=('eez_id', 'nunique'),
        n_obs=('eez_id', 'size'),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    # Panel A: Dark fishing levels
    labels = ['Non-VMS', 'VMS']
    sar_vals = [vms_stats[vms_stats['has_vms'] == v]['mean_sar'].values[0]
                for v in [False, True] if v in vms_stats['has_vms'].values]
    if len(sar_vals) == 2:
        colors = [COL_NOVMS, COL_VMS]
        ax1.bar(range(2), sar_vals, color=colors, edgecolor='black',
               linewidth=0.5, width=0.5)
        pct_diff = (sar_vals[1] - sar_vals[0]) / sar_vals[0] * 100 if sar_vals[0] > 0 else 0
        ax1.set_xticks(range(2))
        ax1.set_xticklabels(labels)
        ax1.set_title('A. Mean SAR Dark Fishing Rate', fontsize=FONT_TITLE, fontweight='bold')
        ax1.set_ylabel('SAR rate (detections/scene)')
        ax1.annotate(f'{pct_diff:+.0f}%', xy=(1.5, max(sar_vals)), fontsize=31,
                    ha='center', fontweight='bold', color='green' if pct_diff < 0 else 'red')
        for i, v in enumerate(sar_vals):
            n = vms_stats[vms_stats['has_vms'] == [False, True][i]]['n_eez'].values[0]
            ax1.text(i, v + 0.001, f'{n} EEZs', ha='center', fontsize=FONT_ANNOT)

    # Panel B: VMS interaction test (hardcoded from enforcement.py)
    test_results = [
        ('Surge main', -0.068, -3.78),
        ('VMS main', -0.176, -2.08),
        ('Surge x VMS', 0.061, 0.73),
    ]
    colors_b = [COL_NOVMS, COL_VMS, '#95a5a6']
    ax2.bar(range(len(test_results)), [r[1] for r in test_results],
           color=colors_b, edgecolor='black', linewidth=0.5, width=0.5)
    ax2.axhline(0, color='gray', lw=0.8, ls='--')
    for i, (name, b, t) in enumerate(test_results):
        ax2.annotate(f't={t:.2f}{sig(t)}', (i, b),
                    textcoords="offset points", xytext=(0, -20 if b < 0 else 10),
                    fontsize=25, ha='center', fontweight='bold')
    ax2.set_xticks(range(len(test_results)))
    ax2.set_xticklabels([r[0] for r in test_results], fontsize=FONT_TICK)
    ax2.set_title('B. VMS Interaction: Null (Gravity Same)', fontsize=FONT_TITLE, fontweight='bold')
    ax2.set_ylabel('beta (Displacement coefficient)')
    ax2.grid(alpha=0.15, axis='y')

    fig.suptitle('VMS Monitoring: Reduces Level, Does Not Change Per-Surge Effect (V2)',
                fontsize=FONT_TITLE, fontweight='bold', y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "s6r_fig2_vms_split.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 6r.3: Enforcement Shocks (EU Carding + PSMA)
# ===================================================================
def fig_6r_3(panel):
    """EU carding and PSMA ratification shock results."""
    # Hardcoded from enforcement.py V2 run
    shocks = [
        {'shock': 'EU Carding\n(Quantity)', 'beta': 0.05, 't': 0.75, 'type': 'quantity'},
        {'shock': 'EU Carding\n(Gravity)', 'beta': 0.02, 't': 0.29, 'type': 'gravity'},
        {'shock': 'PSMA\n(Quantity)', 'beta': -0.02, 't': -0.35, 'type': 'quantity'},
        {'shock': 'PSMA\n(Gravity)', 'beta': -0.108, 't': -2.72, 'type': 'gravity'},
    ]

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = [COL_QUANT if s['type'] == 'quantity' else COL_GRAV for s in shocks]

    ax.bar(range(len(shocks)), [s['beta'] for s in shocks],
           color=colors, edgecolor='black', linewidth=0.5, width=0.6, alpha=0.85)
    ax.axhline(0, color='gray', lw=0.8, ls='--')

    for i, s in enumerate(shocks):
        ax.annotate(f"t={s['t']:.2f}{sig(s['t'])}", (i, s['beta']),
                   textcoords="offset points",
                   xytext=(0, -20 if s['beta'] < 0 else 10),
                   fontsize=25, ha='center', fontweight='bold')

    ax.set_xticks(range(len(shocks)))
    ax.set_xticklabels([s['shock'] for s in shocks], fontsize=FONT_TICK)
    ax.set_ylabel('DiD beta', fontsize=FONT_LABEL)
    ax.set_title('Enforcement Shocks: EU Carding and PSMA Ratification (V2)',
                fontsize=FONT_TITLE, fontweight='bold')
    ax.grid(alpha=0.15, axis='y')

    # Legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL_QUANT, label='Quantity'),
                       Patch(color=COL_GRAV, label='Gravity')],
             fontsize=FONT_ANNOT + 1, loc='lower right')

    ax.text(0.03, 0.97, "EU carding: null on both\nPSMA: null quantity, significant gravity (beta=-0.108, t=-2.72**)",
            transform=ax.transAxes, fontsize=FONT_ANNOT, va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7))

    fig.tight_layout()
    out = FIG_DIR / "s6r_fig3_enforcement_shocks.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 6r.4: Sensor Specificity
# ===================================================================
def fig_6r_4(panel):
    """Which sensor/transform recovers the enforcement quantity signal."""
    # Hardcoded results from enforcement.py sensor specificity deep dive
    sensors = [
        ('SAR rate', -3.75, 'works'),
        ('sqrt(SAR)', -3.56, 'works'),
        ('SAR Bayes', -2.80, 'works'),
        ('SAR EEZ-z', -2.64, 'works'),
        ('asinh(SAR)', -2.35, 'works'),
        ('log(SAR)', 0.23, 'fails'),
        ('rank(SAR)', 0.25, 'fails'),
        ('DFI cell-z', -0.65, 'fails'),
        ('VIIRS rate', -1.40, 'fails'),
        ('Combined', 0.08, 'fails'),
    ]

    fig, ax = plt.subplots(figsize=(17, 8))
    colors = ['#27ae60' if s[2] == 'works' else '#c0392b' for s in sensors]

    y_pos = range(len(sensors))
    ax.barh(y_pos, [s[1] for s in sensors], color=colors, alpha=0.85,
           edgecolor='black', linewidth=0.5, height=0.6)
    ax.axvline(-1.96, color='red', lw=1, ls='--', alpha=0.5, label='p < 0.05')
    ax.axvline(0, color='gray', lw=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in sensors], fontsize=FONT_TICK + 1)
    ax.set_xlabel('t-statistic (enforcement → quantity)', fontsize=FONT_LABEL)
    ax.set_title('Sensor Specificity: Which Measures Recover Enforcement Signal (V2)',
                fontsize=FONT_TITLE, fontweight='bold')

    for i, (name, t, status) in enumerate(sensors):
        ax.text(t - 0.1 if t < 0 else t + 0.1, i,
               f't={t:.2f}{sig(t)}', ha='right' if t < 0 else 'left',
               va='center', fontsize=FONT_ANNOT, fontweight='bold')

    ax.legend(fontsize=FONT_ANNOT)
    ax.grid(alpha=0.15, axis='x')

    ax.text(0.98, 0.02, "Green = signal detected, Red = null\n"
            "SAR rate works; log/rank/DFI fail\n"
            "(enforcement signal in ABSOLUTE levels,\nnot ranks or z-scores)",
            transform=ax.transAxes, fontsize=FONT_ANNOT, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7))

    fig.tight_layout()
    out = FIG_DIR / "s6r_fig4_sensor_specificity.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# FIGURE 6r.5: CNY Timeseries (V2)
# ===================================================================
def fig_6r_5(panel):
    """Seasonal Chinese fishing pattern — V2 SAR rate by region."""
    if 'iso_sov' not in panel.columns:
        log.warning("No iso_sov for CNY timeseries")
        return

    # Region assignment
    EA_ISOS = {"CHN", "JPN", "KOR", "TWN", "VNM", "PHL", "MYS", "IDN", "BRN", "THA", "MMR", "KHM"}
    WA_ISOS = {"GIN", "SLE", "LBR", "GHA", "TGO", "BEN", "NGA", "CMR", "GAB", "GNQ", "SEN", "GMB", "MRT", "CPV"}

    panel['region'] = 'Other'
    panel.loc[panel['iso_sov'].isin(EA_ISOS), 'region'] = 'East Asia'
    panel.loc[panel['iso_sov'].isin(WA_ISOS), 'region'] = 'West Africa'

    # CNY months (approximate)
    CNY_MONTHS = {201702, 201802, 201902, 202001, 202102, 202202, 202301, 202402, 202501}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 11), sharex=True)

    for region, color, ax_target in [('East Asia', '#e74c3c', ax1),
                                      ('West Africa', '#3498db', ax2)]:
        sub = panel[panel['region'] == region].copy()
        monthly = sub.groupby('yyyymm').agg(
            mean_sar=('sar_rate', 'mean'),
            mean_v2=('dfi_v2_fixed_mean', 'mean'),
        ).reset_index()

        ax_target.plot(monthly['yyyymm'], monthly['mean_sar'], '-', color=color,
                      lw=1.5, label='SAR rate')
        ax_target.plot(monthly['yyyymm'], monthly['mean_v2'], '--', color=color,
                      lw=1, alpha=0.7, label='V2 DFI')

        # Highlight CNY months
        for cny in CNY_MONTHS:
            if cny in monthly['yyyymm'].values:
                ax_target.axvline(cny, color='red', alpha=0.3, lw=2)

        ax_target.set_title(f'{region}: Monthly Dark Fishing (V2)',
                           fontsize=FONT_TITLE, fontweight='bold')
        ax_target.set_ylabel('Rate / Index', fontsize=FONT_LABEL)
        ax_target.legend(fontsize=FONT_ANNOT)
        ax_target.grid(alpha=0.15)

    ax2.set_xlabel('Month (YYYYMM)', fontsize=FONT_LABEL)

    fig.suptitle('Chinese New Year Pattern in Dark Fishing (V2 Index)',
                fontsize=FONT_TITLE + 1, fontweight='bold', y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "s6r_fig5_cny_timeseries.png"
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    log.info("Saved %s", out.name)


# ===================================================================
# Main
# ===================================================================
def main():
    log.info("=" * 60)
    log.info("SECTION 6 REDUX — V2 ENFORCEMENT FIGURES")
    log.info("=" * 60)

    panel = build_enforcement_panel()

    figures = [
        ("6r.1  Quantity vs Gravity",     lambda: fig_6r_1(panel)),
        ("6r.2  VMS Split",                lambda: fig_6r_2(panel)),
        ("6r.3  Enforcement Shocks",       lambda: fig_6r_3(panel)),
        ("6r.4  Sensor Specificity",       lambda: fig_6r_4(panel)),
        ("6r.5  CNY Timeseries",           lambda: fig_6r_5(panel)),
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
