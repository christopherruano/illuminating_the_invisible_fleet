#!/usr/bin/env python3
"""
Offshore primary specification — Price channel replication.

Uses strong-sensor + 100km+ DFI V2 panel. At >=100km from shore, vessels
are almost certainly industrial, so the dark-AIS gap has strong face
validity as an IUU measure. Combined with the strong-sensor gate (requiring
SAR or S2, not VIIRS-only), this gives the cleanest identification.

Figures (5 total, saved to index_redux/figures/):
  s5r_fig1_core_dd_offshore.png          — DD: dark measures x outcomes
  s5r_fig2_dose_response_offshore.png    — Threshold sweep p50-p95
  s5r_fig3_placebo_offshore.png          — DWF vs non-DWF species
  s5r_fig4_dev_split_offshore.png        — Developed vs developing
  s5r_fig5_full_story_offshore.png       — 4-panel summary

Each figure annotates the all-cells result for comparison.

Usage:
    python3 analysis/run_offshore_price.py
"""
import pandas as pd
import numpy as np
import os, sys
from time import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, 'index_redux', 'figures')

def pr(*a, **kw): print(*a, **kw, flush=True)


# =====================================================================
# Constants
# =====================================================================

TIER1 = {
    'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA',
    'DEU', 'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD',
    'POL', 'PRT', 'ROU', 'SVK', 'SVN', 'ESP', 'SWE',
    'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN', 'KOR', 'AUS', 'NZL',
}

DEVELOPED_ISO3 = {
    'AUS', 'AUT', 'BEL', 'CAN', 'CHE', 'CHL', 'CZE', 'DEU', 'DNK', 'ESP',
    'EST', 'FIN', 'FRA', 'GBR', 'GRC', 'HRV', 'HUN', 'IRL', 'ISL', 'ISR',
    'ITA', 'JPN', 'KOR', 'LTU', 'LUX', 'LVA', 'NLD', 'NOR', 'NZL', 'POL',
    'PRT', 'SVK', 'SVN', 'SWE', 'USA', 'URY', 'TWN', 'SGP', 'HKG', 'MAC',
    'BRN', 'KWT', 'QAT', 'SAU', 'ARE', 'BHR', 'OMN', 'TTO', 'PAN', 'CRI',
    'ANT', 'ABW', 'BMU', 'CYM', 'VGB', 'GUM', 'PRI', 'NCL', 'PYF', 'GRL',
}


# =====================================================================
# OLS with cluster-robust SE
# =====================================================================

def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE (Cameron-Miller sandwich)."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    try:
        XtX_inv = np.linalg.inv(Xv.T @ Xv)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    uids = np.unique(cv)
    G = len(uids)
    meat = np.zeros((k, k))
    for g in uids:
        m = cv == g
        score = Xv[m].T @ e[m]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    se[se == 0] = np.inf
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n, 'G': G}


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# =====================================================================
# DD regression (FWL with EEZ + Year FE)
# =====================================================================

def run_dd(panel, dark_col, outcome_col, label=''):
    """DD interaction: log(Y) = b1*DWF + b2*Dark + b3*(DWF*Dark) + EEZ_FE + Year_FE."""
    df = panel.dropna(subset=[outcome_col, dark_col, 'is_iuu_target', 'MRGID']).copy()
    if len(df) < 100:
        return None
    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)
    interaction = dwf * dark
    for _ in range(5):
        for eid in np.unique(eez):
            m = eez == eid
            y[m] -= y[m].mean()
            dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean()
            interaction[m] -= interaction[m].mean()
        for yv in np.unique(yr):
            m = yr == yv
            y[m] -= y[m].mean()
            dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean()
            interaction[m] -= interaction[m].mean()
    X = np.column_stack([dwf, dark, interaction])
    r = ols_cluster(y, X, eez)
    if r is None:
        return None
    return {
        'label': label,
        'beta': r['beta'][2], 't': r['t'][2], 'se': r['se'][2],
        'n': r['n'], 'G': r['G'],
    }


def dose_response(panel, dark_cont_col, outcome_col,
                   percentiles=(50, 60, 70, 75, 80, 90, 95)):
    """Threshold sweep: DWF x I(Dark > percentile)."""
    results = []
    df = panel.dropna(subset=[outcome_col, dark_cont_col,
                               'is_iuu_target', 'MRGID']).copy()
    for pct in percentiles:
        threshold = np.nanpercentile(df[dark_cont_col].values, pct)
        dark_binary = (df[dark_cont_col] > threshold).astype(float).values
        dwf = df['is_iuu_target'].astype(float).values.copy()
        y = df[outcome_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        db = dark_binary.copy()
        interaction = dwf * db
        for _ in range(5):
            for eid in np.unique(eez):
                m = eez == eid
                y[m] -= y[m].mean()
                dwf[m] -= dwf[m].mean()
                db[m] -= db[m].mean()
                interaction[m] -= interaction[m].mean()
            for yv in np.unique(yr):
                m = yr == yv
                y[m] -= y[m].mean()
                dwf[m] -= dwf[m].mean()
                db[m] -= db[m].mean()
                interaction[m] -= interaction[m].mean()
        X = np.column_stack([dwf, db, interaction])
        r = ols_cluster(y, X, eez)
        if r:
            results.append({'pct': pct, 'beta': r['beta'][2], 't': r['t'][2],
                            'se': r['se'][2], 'n': r['n']})
    return results


def placebo_test(panel, dark_col, outcome_col):
    """DWF vs non-DWF species within DWF EEZs."""
    dwf_eezs = panel.loc[panel['is_iuu_target'] == True, 'MRGID'].unique()
    sub = panel[panel['MRGID'].isin(dwf_eezs)].copy()
    results = {}
    for label, mask in [('DWF species', sub['is_iuu_target'] == True),
                        ('Non-DWF species', sub['is_iuu_target'] == False)]:
        df = sub[mask].dropna(subset=[outcome_col, dark_col, 'MRGID']).copy()
        if len(df) < 50:
            continue
        y = df[outcome_col].values.astype(float).copy()
        dark = df[dark_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        for _ in range(5):
            for eid in np.unique(eez):
                m = eez == eid
                y[m] -= y[m].mean()
                dark[m] -= dark[m].mean()
            for yv in np.unique(yr):
                m = yr == yv
                y[m] -= y[m].mean()
                dark[m] -= dark[m].mean()
        X = dark.reshape(-1, 1)
        r = ols_cluster(y, X, eez)
        if r:
            results[label] = {'beta': r['beta'][0], 't': r['t'][0],
                              'se': r['se'][0], 'n': r['n'], 'G': r['G']}
    return results


# =====================================================================
# Panel builders
# =====================================================================

def build_v2_annual(panel_path, dd_path, label='offshore'):
    """Load EEZ-month panel, merge dark counts, aggregate to annual 2017-2019."""
    v2 = pd.read_parquet(panel_path)
    v2 = v2[v2['year'].isin([2017, 2018, 2019])].copy()
    pr(f"  {label} monthly (2017-19): {v2.shape}")

    dd = pd.read_parquet(dd_path)
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    dd = dd[dd['year'].isin([2017, 2018, 2019])].copy()

    v2_dd = v2.merge(
        dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing',
            'total_dark_detections']],
        on=['eez_id', 'yyyymm'], how='left',
    )

    # Column name compatibility
    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in v2_dd.columns
               else 'dfi_v2_mean')
    sar_col = ('sar_rate_raw_mean' if 'sar_rate_raw_mean' in v2_dd.columns
               else 'sar_rate_mean')

    annual = v2_dd.groupby(['eez_id', 'year']).agg(
        dfi_v2_mean=(dfi_col, 'mean'),
        sar_rate_v2_mean=(sar_col, 'mean'),
        sar_dark_v2_annual=('sar_detect_dark_fishing', 'sum'),
        total_dark_v2_annual=('total_dark_detections', 'sum'),
        n_cells_v2=('n_cells', 'mean'),
    ).reset_index()

    annual['log_v2'] = np.log1p(annual['dfi_v2_mean'].clip(lower=0))
    annual['log_sar_dark_v2'] = np.log1p(annual['sar_dark_v2_annual'])
    annual['log_total_dark_v2'] = np.log1p(annual['total_dark_v2_annual'])

    pr(f"  {label} annual: {annual.shape}, {annual['eez_id'].nunique()} EEZs")
    return annual


def build_price_panel(panel_path, dd_path, label='offshore'):
    """Build SAU species panel merged with V2 annual dark measures."""
    sau = pd.read_parquet(os.path.join(ROOT, 'prices',
                                        'sau_dfi_species_panel.parquet'))
    v2_ann = build_v2_annual(panel_path, dd_path, label=label)

    panel = sau.merge(v2_ann, left_on=['MRGID', 'year'],
                      right_on=['eez_id', 'year'],
                      how='left', suffixes=('_sau', '_v2'))

    # ISO3 for Tier 1 / development classification
    eez_lk = pd.read_parquet(
        os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
        columns=['eez_id', 'iso_sov'],
    ).drop_duplicates('eez_id')
    panel = panel.merge(
        eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
        left_on='MRGID', right_on='eez_lk', how='left',
    )
    panel['is_tier1'] = panel['iso3'].str[:3].isin(TIER1)
    panel['is_developed'] = panel['iso3'].str[:3].isin(DEVELOPED_ISO3)

    pr(f"  Panel: {panel.shape}, {panel['MRGID'].nunique()} EEZs, "
       f"DWF obs: {panel['is_iuu_target'].sum()}, "
       f"V2 matched: {panel['dfi_v2_mean'].notna().sum()}")
    return panel


# =====================================================================
# Figures
# =====================================================================

def make_fig1_core_dd(results_off, results_all, save_path):
    """Core DD: dark measures x outcomes, offshore vs all-cells annotation."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    outcome_labels = ['Catch', 'Price', 'Revenue']
    colors = ['#2166ac', '#d6604d', '#4daf4a']

    for ax, outcome in zip(axes, outcome_labels):
        subset = [r for r in results_off if outcome in r['label']]
        if not subset:
            continue
        labels = [r['label'].split(' — ')[0] for r in subset]
        betas = [r['beta'] for r in subset]
        ses = [r['se'] for r in subset]
        ts = [r['t'] for r in subset]

        x = range(len(labels))
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.bar(x, betas, yerr=[1.96 * s for s in ses], capsize=5,
               color=colors[:len(labels)], edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=19, rotation=20, ha='right')
        ax.set_title(f'log({outcome})', fontsize=20, fontweight='bold')
        ax.set_ylabel(r'$\beta_3$ (DWF $\times$ Dark)' if ax == axes[0] else '')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                        textcoords="offset points",
                        xytext=(0, -30 if b < 0 else 10),
                        fontsize=19, ha='center')

        # All-cells comparison annotation
        all_sub = [r for r in results_all if outcome in r['label']]
        if all_sub:
            best_all = all_sub[0]
            ax.text(0.97, 0.03,
                    f"All-cells: t={best_all['t']:+.2f}{sig(best_all['t'])}",
                    transform=ax.transAxes, fontsize=19, ha='right', va='bottom',
                    color='gray', style='italic')

    fig.suptitle('Price Channel: Offshore (100km+) Strong-Sensor DFI',
                 fontsize=20, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig2_dose_response(catch_dr, price_dr, rev_dr, save_path):
    """Dose-response: threshold sweep (Tier 1)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, data, label in [(axes[0], catch_dr, 'log(Catch)'),
                             (axes[1], price_dr, 'log(Price)'),
                             (axes[2], rev_dr, 'log(Revenue)')]:
        if not data:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)
            ax.set_title(label)
            continue
        pcts = [d['pct'] for d in data]
        betas = [d['beta'] for d in data]
        ses = [d['se'] for d in data]
        ts = [d['t'] for d in data]

        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.errorbar(pcts, betas, yerr=[1.96 * s for s in ses], fmt='o-',
                    color='#2166ac', capsize=4, linewidth=2, markersize=6)
        ax.set_xlabel('Dark threshold (percentile)')
        ax.set_ylabel(r'$\beta_3$ (DWF $\times$ I(Dark>p))')
        ax.set_title(label, fontsize=20, fontweight='bold')
        for p, b, t in zip(pcts, betas, ts):
            ax.annotate(f't={t:.1f}{sig(t)}', (p, b),
                        textcoords="offset points", xytext=(5, 8), fontsize=19)

    fig.suptitle('Dose-Response: Offshore (100km+) Tier 1',
                 fontsize=20, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig3_placebo(placebo_results, save_path):
    """Placebo: DWF vs non-DWF species."""
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(placebo_results.keys())
    betas = [placebo_results[l]['beta'] for l in labels]
    ses = [placebo_results[l]['se'] for l in labels]
    ts = [placebo_results[l]['t'] for l in labels]

    colors = ['#d6604d', '#92c5de']
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.bar(range(len(labels)), betas, yerr=[1.96 * s for s in ses],
           color=colors, capsize=6, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=19)
    ax.set_ylabel(r'$\beta$ (Dark $\to$ log(Catch))', fontsize=20)
    ax.set_title('Placebo: DWF vs Non-DWF Species — Offshore (100km+)',
                 fontsize=20, fontweight='bold')
    for i, (b, t) in enumerate(zip(betas, ts)):
        ax.annotate(f'{b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                    textcoords="offset points",
                    xytext=(0, -35 if b < 0 else 10),
                    fontsize=19, ha='center')

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig4_dev_split(dev_results, save_path):
    """Developed vs Developing: 3 outcomes side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    outcome_labels = ['Catch', 'Price', 'Revenue']
    colors_dev = {'Developed': '#2166ac', 'Developing': '#d6604d'}

    for ax, outcome in zip(axes, outcome_labels):
        subset = [r for r in dev_results if outcome in r['label']]
        if not subset:
            continue
        labels = [r['label'].split(' — ')[0] for r in subset]
        betas = [r['beta'] for r in subset]
        ses = [r['se'] for r in subset]
        ts = [r['t'] for r in subset]

        x = range(len(labels))
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        bar_colors = [colors_dev.get(l, '#999999') for l in labels]
        ax.bar(x, betas, yerr=[1.96 * s for s in ses], capsize=5,
               color=bar_colors, edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=19)
        ax.set_title(f'log({outcome})', fontsize=20, fontweight='bold')
        ax.set_ylabel(r'$\beta_3$ (DWF $\times$ Dark)' if ax == axes[0] else '')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                        textcoords="offset points",
                        xytext=(0, -30 if b < 0 else 10),
                        fontsize=19, ha='center')

    fig.suptitle('Price Channel by Development Level — Offshore (100km+)',
                 fontsize=20, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig5_full_story(tier1_results, dev_results, save_path):
    """4-panel summary: catch, price, revenue, dev split."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    # Panels A-C: Tier 1 catch, price, revenue
    for idx, (out_label, color) in enumerate([('Catch', '#2166ac'),
                                               ('Price', '#d6604d'),
                                               ('Revenue', '#4daf4a')]):
        ax = axes[idx]
        r = tier1_results.get(out_label)
        if r is None:
            ax.text(0.5, 0.5, f'No {out_label} result', transform=ax.transAxes,
                    ha='center', va='center')
            ax.set_title(f'{chr(65 + idx)}. log({out_label})')
            continue
        ax.bar([0], [r['beta']], yerr=[1.96 * r['se']], capsize=8,
               color=color, edgecolor='black', linewidth=0.5, width=0.4)
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.annotate(f"b3={r['beta']:.3f}\nt={r['t']:.2f}{sig(r['t'])}\n"
                    f"n={r['n']:,}",
                    (0, r['beta']),
                    textcoords="offset points",
                    xytext=(40, 0 if r['beta'] < 0 else 10),
                    fontsize=19, ha='left')
        ax.set_xticks([0])
        ax.set_xticklabels(['Tier 1\nOffshore DFI V2'], fontsize=19)
        ax.set_title(f'{chr(65 + idx)}. log({out_label})',
                     fontsize=20, fontweight='bold')
        ax.set_ylabel(r'$\beta_3$ (DWF $\times$ Dark)')

    # Panel D: Developed vs Developing summary
    ax = axes[3]
    dev_catch = [r for r in dev_results if 'Catch' in r['label']]
    if dev_catch:
        labels = [r['label'].split(' — ')[0] for r in dev_catch]
        betas = [r['beta'] for r in dev_catch]
        ses = [r['se'] for r in dev_catch]
        ts = [r['t'] for r in dev_catch]
        colors = ['#2166ac', '#d6604d']
        ax.bar(range(len(labels)), betas, yerr=[1.96 * s for s in ses],
               color=colors[:len(labels)], capsize=5, edgecolor='black',
               linewidth=0.5, width=0.4)
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=19)
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f't={t:.2f}{sig(t)}', (i, b),
                        textcoords="offset points",
                        xytext=(0, -20 if b < 0 else 10),
                        fontsize=19, ha='center', fontweight='bold')
    ax.set_title('D. Catch: Developed vs Developing', fontsize=20,
                 fontweight='bold')
    ax.set_ylabel(r'$\beta_3$')

    fig.suptitle('Price Channel Summary — Offshore (100km+) Strong-Sensor DFI',
                 fontsize=23, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# =====================================================================
# Main
# =====================================================================

def main():
    t_start = time()
    os.makedirs(FIG_DIR, exist_ok=True)

    offshore_path = os.path.join(ROOT, 'dfi_v2_strong_offshore_eez_month.parquet')
    strong_path = os.path.join(ROOT, 'dfi_v2_strong_eez_month.parquet')
    dd_path = os.path.join(ROOT, 'dark_detections_eez_month.parquet')

    for p, name in [(offshore_path, 'offshore'), (strong_path, 'strong-allcells'),
                    (dd_path, 'dark-detections')]:
        if not os.path.exists(p):
            pr(f"ERROR: missing {name} file: {p}")
            return

    pr("=" * 70)
    pr("OFFSHORE PRICE CHANNEL — Strong-Sensor + 100km+")
    pr("=" * 70)

    # Build panels
    pr("\nBuilding offshore panel...")
    panel_off = build_price_panel(offshore_path, dd_path, 'offshore')

    pr("\nBuilding all-cells strong panel (for comparison annotations)...")
    panel_all = build_price_panel(strong_path, dd_path, 'all-cells')

    outcomes = [('log_catch', 'Catch'), ('log_price', 'Price'),
                ('log_revenue', 'Revenue')]
    dark_measures = [
        ('dfi_v2_mean', 'DFI V2'),
        ('log_total_dark_v2', 'log(TotalDark)'),
        ('log_sar_dark_v2', 'log(SAR)'),
    ]

    # === 1. CORE DD: Full sample ===
    pr("\n--- 1. Core DD: Full Sample ---")
    pr(f"{'Panel':<12} {'Measure':<16} {'Outcome':<8} {'b3':>10} {'t':>8}    {'n':>8} {'G':>5}")
    pr("-" * 68)

    results_off_full = []
    results_all_full = []
    for pname, pnl, accum in [('Offshore', panel_off, results_off_full),
                               ('All-cells', panel_all, results_all_full)]:
        for dark_col, dl in dark_measures:
            for out_col, ol in outcomes:
                r = run_dd(pnl, dark_col, out_col, label=f'{dl} — {ol}')
                if r:
                    accum.append(r)
                    pr(f"{pname:<12} {dl:<16} {ol:<8} "
                       f"{r['beta']:>+10.4f} {r['t']:>+8.2f}{sig(r['t']):<3} "
                       f"{r['n']:>8,} {r['G']:>5}")
                else:
                    pr(f"{pname:<12} {dl:<16} {ol:<8} {'FAILED':>10}")

    # === 2. TIER 1 DD ===
    pr("\n--- 2. Tier 1 DD ---")
    t1_off = panel_off[panel_off['is_tier1']].copy()
    t1_all = panel_all[panel_all['is_tier1']].copy()
    pr(f"  Offshore Tier 1: {t1_off['MRGID'].nunique()} EEZs")
    pr(f"  All-cells Tier 1: {t1_all['MRGID'].nunique()} EEZs")

    tier1_results_off = {}
    tier1_results_all = {}
    results_off_tier1 = []
    results_all_tier1 = []

    for pname, pnl, accum, store in [
        ('Offshore', t1_off, results_off_tier1, tier1_results_off),
        ('All-cells', t1_all, results_all_tier1, tier1_results_all),
    ]:
        for dark_col, dl in dark_measures:
            for out_col, ol in outcomes:
                r = run_dd(pnl, dark_col, out_col, label=f'{dl} — {ol}')
                if r:
                    accum.append(r)
                    if dl == 'DFI V2':
                        store[ol] = r
                    pr(f"  {pname} {dl:<16} {ol:<8} "
                       f"b3={r['beta']:+.4f} t={r['t']:+.2f}{sig(r['t'])} "
                       f"n={r['n']:,} G={r['G']}")

    # === 3. DOSE RESPONSE (Tier 1, offshore) ===
    pr("\n--- 3. Dose Response (Tier 1, Offshore) ---")
    dr_col = 'total_dark_v2_annual'
    if dr_col not in t1_off.columns or t1_off[dr_col].isna().all():
        dr_col = 'sar_dark_v2_annual'
    pr(f"  Dark measure: {dr_col}")

    catch_dr = dose_response(t1_off, dr_col, 'log_catch')
    price_dr = dose_response(t1_off, dr_col, 'log_price')
    rev_dr = dose_response(t1_off, dr_col, 'log_revenue')

    pr(f"\n{'Pct':>5} {'Catch b3':>12} {'t':>8}    "
       f"{'Price b3':>12} {'t':>8}    {'Rev b3':>12} {'t':>8}")
    pr("-" * 78)
    for c, p, r in zip(catch_dr, price_dr, rev_dr):
        pr(f"p{c['pct']:<4} {c['beta']:>+12.4f} {c['t']:>+8.2f}{sig(c['t']):<3} "
           f"{p['beta']:>+12.4f} {p['t']:>+8.2f}{sig(p['t']):<3} "
           f"{r['beta']:>+12.4f} {r['t']:>+8.2f}{sig(r['t'])}")

    # === 4. PLACEBO ===
    pr("\n--- 4. Placebo (Offshore) ---")
    placebo = placebo_test(panel_off, 'dfi_v2_mean', 'log_catch')
    for label, r in placebo.items():
        pr(f"  {label}: b={r['beta']:+.4f} t={r['t']:+.2f}{sig(r['t'])} "
           f"n={r['n']:,} G={r['G']}")

    # === 5. DEVELOPED vs DEVELOPING ===
    pr("\n--- 5. Developed vs Developing (Offshore) ---")
    dev_results = []
    for dev_label, dev_mask in [('Developed', panel_off['is_developed']),
                                ('Developing', ~panel_off['is_developed'])]:
        sub = panel_off[dev_mask].copy()
        n_eez = sub['MRGID'].nunique()
        n_dwf = sub.loc[sub['is_iuu_target'] == True, 'MRGID'].nunique()
        pr(f"  {dev_label}: {n_eez} EEZs, {n_dwf} with DWF exposure")
        for out_col, ol in outcomes:
            r = run_dd(sub, 'dfi_v2_mean', out_col, label=f'{dev_label} — {ol}')
            if r:
                dev_results.append(r)
                pr(f"    {ol:<8} b3={r['beta']:+.4f} t={r['t']:+.2f}"
                   f"{sig(r['t'])} n={r['n']:,} G={r['G']}")

    # === FIGURES ===
    pr("\n--- Generating figures ---")

    # Fig 1: Core DD (use Tier 1 results as the primary display)
    make_fig1_core_dd(results_off_tier1, results_all_tier1,
                      os.path.join(FIG_DIR, 's5r_fig1_core_dd_offshore.png'))

    # Fig 2: Dose response
    make_fig2_dose_response(catch_dr, price_dr, rev_dr,
                            os.path.join(FIG_DIR, 's5r_fig2_dose_response_offshore.png'))

    # Fig 3: Placebo
    if placebo:
        make_fig3_placebo(placebo,
                          os.path.join(FIG_DIR, 's5r_fig3_placebo_offshore.png'))

    # Fig 4: Dev split
    if dev_results:
        make_fig4_dev_split(dev_results,
                            os.path.join(FIG_DIR, 's5r_fig4_dev_split_offshore.png'))

    # Fig 5: Full story summary
    make_fig5_full_story(tier1_results_off, dev_results,
                         os.path.join(FIG_DIR, 's5r_fig5_full_story_offshore.png'))

    # === SUMMARY ===
    pr("\n" + "=" * 70)
    pr("OFFSHORE PRICE CHANNEL SUMMARY")
    pr("=" * 70)
    pr("\nTier 1 DFI V2 (offshore vs all-cells):")
    for ol in ['Catch', 'Price', 'Revenue']:
        r_off = tier1_results_off.get(ol)
        r_all = tier1_results_all.get(ol)
        if r_off:
            all_str = f"  [all-cells: t={r_all['t']:+.2f}]" if r_all else ""
            pr(f"  {ol:<8} b3={r_off['beta']:+.4f} t={r_off['t']:+.2f}"
               f"{sig(r_off['t'])} n={r_off['n']:,} G={r_off['G']}{all_str}")

    pr(f"\nTotal time: {time() - t_start:.0f}s")
    pr(f"Figures saved to: {FIG_DIR}")


if __name__ == '__main__':
    main()
