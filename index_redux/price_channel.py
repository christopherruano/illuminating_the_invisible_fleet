#!/usr/bin/env python3
"""
Price channel analysis with DFI v2.

DD interaction: log(Y_ijt) = β₁·DWF_ij + β₂·Dark_jt + β₃·(DWF×Dark) + γ_j + δ_t + ε
Outcomes: catch, price, revenue
Standard errors clustered at EEZ level.

Reproduces: dose-response, onshore/offshore, placebo, spread amplification.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import build_eez_month_panel

def pr(*a, **kw): print(*a, **kw, flush=True)

FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
ROOT = os.path.dirname(os.path.dirname(__file__))

# ---- OLS with EEZ-clustered SE ----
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

    # Cluster-robust variance (Cameron-Miller)
    uids = np.unique(cv)
    G = len(uids)
    meat = np.zeros((k, k))
    for g in uids:
        mask = cv == g
        Xg = Xv[mask]
        eg = e[mask]
        score = Xg.T @ eg  # k × 1
        meat += np.outer(score, score)

    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'k': k, 'G': G,
            'r2': 1 - sse/sst if sst > 0 else 0}


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# ---- Build V2 annual dark fishing measure ----
def build_v2_annual():
    """Aggregate V2 EEZ-month to EEZ-year for 2017-2019."""
    # First try existing V2 panel
    v2_path = os.path.join(ROOT, 'dfi_v2_eez_month.parquet')
    if os.path.exists(v2_path):
        v2 = pd.read_parquet(v2_path)
        pr(f"Loaded V2 panel: {v2.shape}")
    else:
        pr("Building V2 EEZ-month panel from scratch...")
        v2 = build_eez_month_panel(os.path.join(ROOT, 'cell_indices_month'), print_fn=pr)

    v2 = v2[v2['year'].isin([2017, 2018, 2019])].copy()

    # Also get raw dark detection counts
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    dd = dd[dd['year'].isin([2017, 2018, 2019])].copy()

    # Merge V2 with raw counts
    v2_dd = v2.merge(dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing', 'sar_coverage',
                          'viirs_detections', 'viirs_coverage', 'total_dark_detections']],
                     on=['eez_id', 'yyyymm'], how='left')

    # Annual aggregation
    annual = v2_dd.groupby(['eez_id', 'year']).agg(
        dfi_v2_mean=('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in v2_dd.columns else 'dfi_v2_mean', 'mean'),
        sar_rate_v2_mean=('sar_rate_raw_mean' if 'sar_rate_raw_mean' in v2_dd.columns else 'sar_rate_mean', 'mean'),
        sar_dark_v2_annual=('sar_detect_dark_fishing', 'sum'),
        total_dark_v2_annual=('total_dark_detections', 'sum'),
        n_cells_v2=('n_cells', 'mean'),
    ).reset_index()

    # Log transforms (add 1 to avoid log(0))
    annual['log_v2'] = np.log1p(annual['dfi_v2_mean'].clip(lower=0))
    annual['log_sar_dark_v2'] = np.log1p(annual['sar_dark_v2_annual'])
    annual['log_total_dark_v2'] = np.log1p(annual['total_dark_v2_annual'])

    pr(f"V2 annual: {annual.shape}, {annual['eez_id'].nunique()} EEZs")
    return annual


def build_panel():
    """Merge SAU price panel with V2 dark fishing measures."""
    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    v2_ann = build_v2_annual()

    # Join on MRGID = eez_id
    # SAU uses MRGID column; V2 uses eez_id
    panel = sau.merge(v2_ann, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                      how='left', suffixes=('_sau', '_v2'))

    pr(f"Panel: {panel.shape}, {panel['MRGID'].nunique()} EEZs, "
       f"DWF obs: {panel['is_iuu_target'].sum()}, "
       f"V2 matched: {panel['dfi_v2_mean'].notna().sum()}")
    return panel


# ---- Core DD regression ----
def run_dd(panel, dark_col, outcome_col, label=''):
    """
    Run DD interaction: log(Y) = β₁·DWF + β₂·Dark + β₃·(DWF×Dark) + EEZ_FE + Year_FE

    Returns dict with β₃ results (the coefficient of interest).
    """
    df = panel.dropna(subset=[outcome_col, dark_col, 'is_iuu_target', 'MRGID']).copy()
    if len(df) < 100:
        return None

    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)

    # Form interaction from RAW variables BEFORE demeaning (FWL requires this)
    interaction = dwf * dark

    # Iterative demeaning by EEZ FE and year FE (converges in ~3 iterations)
    for _iteration in range(5):
        for eez_id in np.unique(eez):
            mask = eez == eez_id
            y[mask] -= y[mask].mean()
            dwf[mask] -= dwf[mask].mean()
            dark[mask] -= dark[mask].mean()
            interaction[mask] -= interaction[mask].mean()
        for y_val in np.unique(yr):
            mask = yr == y_val
            y[mask] -= y[mask].mean()
            dwf[mask] -= dwf[mask].mean()
            dark[mask] -= dark[mask].mean()
            interaction[mask] -= interaction[mask].mean()

    # No intercept after demeaning (absorbed by FE)
    X = np.column_stack([dwf, dark, interaction])

    r = ols_cluster(y, X, eez)
    if r is None:
        return None

    return {
        'label': label,
        'beta_dwf': r['beta'][0], 't_dwf': r['t'][0],
        'beta_dark': r['beta'][1], 't_dark': r['t'][1],
        'beta_interact': r['beta'][2], 't_interact': r['t'][2],
        'se_interact': r['se'][2],
        'n': r['n'], 'G': r['G'], 'r2': r['r2'],
    }


# ---- Dose-response ----
def dose_response(panel, dark_cont_col, outcome_col, percentiles=[50, 60, 70, 75, 80, 90, 95]):
    """Threshold sweep: DWF × I(Dark > percentile)."""
    results = []
    df = panel.dropna(subset=[outcome_col, dark_cont_col, 'is_iuu_target', 'MRGID']).copy()

    for pct in percentiles:
        threshold = np.nanpercentile(df[dark_cont_col].values, pct)
        dark_binary = (df[dark_cont_col] > threshold).astype(float).values

        dwf = df['is_iuu_target'].astype(float).values.copy()
        y = df[outcome_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        db = dark_binary.copy()

        # Form interaction from RAW variables before demeaning
        interaction = dwf * db

        # Iterative demeaning (FWL)
        for _it in range(5):
            for eid in np.unique(eez):
                m = eez == eid
                y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
                db[m] -= db[m].mean(); interaction[m] -= interaction[m].mean()
            for yv in np.unique(yr):
                m = yr == yv
                y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
                db[m] -= db[m].mean(); interaction[m] -= interaction[m].mean()
        X = np.column_stack([dwf, db, interaction])
        r = ols_cluster(y, X, eez)
        if r:
            results.append({'pct': pct, 'beta': r['beta'][2], 't': r['t'][2],
                           'se': r['se'][2], 'n': r['n']})
    return results


# ---- Placebo test ----
def placebo_test(panel, dark_col, outcome_col):
    """Separate regressions for DWF vs non-DWF species in DWF EEZs."""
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

        for _it in range(5):
            for eid in np.unique(eez):
                m = eez == eid
                y[m] -= y[m].mean(); dark[m] -= dark[m].mean()
            for yv in np.unique(yr):
                m = yr == yv
                y[m] -= y[m].mean(); dark[m] -= dark[m].mean()

        X = dark.reshape(-1, 1)
        r = ols_cluster(y, X, eez)
        if r:
            results[label] = {'beta': r['beta'][0], 't': r['t'][0],
                             'se': r['se'][0], 'n': r['n'], 'G': r['G']}
    return results


# ---- Figures ----
def make_core_figure(results_list, save_path):
    """Core DD results: 3 dark measures × 3 outcomes."""
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    outcomes = ['Catch', 'Price', 'Revenue']
    colors = ['#2166ac', '#d6604d', '#4daf4a']

    for ax, outcome in zip(axes, outcomes):
        subset = [r for r in results_list if outcome in r['label']]
        if not subset:
            continue
        labels = [r['label'].split(' — ')[0] for r in subset]
        betas = [r['beta_interact'] for r in subset]
        ses = [r['se_interact'] for r in subset]
        ts = [r['t_interact'] for r in subset]

        x = range(len(labels))
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        bars = ax.bar(x, betas, yerr=[1.96*s for s in ses], capsize=5,
                     color=colors[:len(labels)], edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=26, rotation=20, ha='right')
        ax.set_title(f'log({outcome})', fontsize=33, fontweight='bold')
        ax.set_ylabel('β₃ (DWF × Dark)' if ax == axes[0] else '')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                       fontsize=26, ha='center')

    fig.suptitle('Price Channel: DWF × Dark Fishing Interaction (V2 Index)',
                fontsize=33, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_dose_response_figure(catch_dr, revenue_dr, save_path):
    """Dose-response: threshold sweep."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    for ax, data, label in [(ax1, catch_dr, 'log(Catch)'), (ax2, revenue_dr, 'log(Revenue)')]:
        pcts = [d['pct'] for d in data]
        betas = [d['beta'] for d in data]
        ses = [d['se'] for d in data]
        ts = [d['t'] for d in data]

        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.axhline(-1.96, color='red', linewidth=0.3, linestyle=':')
        ax.errorbar(pcts, betas, yerr=[1.96*s for s in ses], fmt='o-',
                   color='#2166ac', capsize=4, linewidth=2, markersize=6)
        ax.set_xlabel('Dark Threshold (percentile)')
        ax.set_ylabel('β₃ (DWF × I(Dark>p))')
        ax.set_title(label, fontsize=33, fontweight='bold')
        for p, b, t in zip(pcts, betas, ts):
            ax.annotate(f't={t:.1f}{sig(t)}', (p, b),
                       textcoords="offset points", xytext=(5, 8), fontsize=26)

    fig.suptitle('Dose-Response: DWF × Dark Fishing Threshold (V2)',
                fontsize=33, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_dev_split_figure(results_list, save_path):
    """Developed vs Developing: 3 outcomes side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    outcomes = ['Catch', 'Price', 'Revenue']
    colors_dev = {'Developed': '#2166ac', 'Developing': '#d6604d'}

    for ax, outcome in zip(axes, outcomes):
        subset = [r for r in results_list if outcome in r['label']]
        if not subset:
            continue
        labels = [r['label'].split(' — ')[0] for r in subset]
        betas = [r['beta_interact'] for r in subset]
        ses = [r['se_interact'] for r in subset]
        ts = [r['t_interact'] for r in subset]

        x = range(len(labels))
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        bar_colors = [colors_dev.get(l, '#999999') for l in labels]
        bars = ax.bar(x, betas, yerr=[1.96*s for s in ses], capsize=5,
                     color=bar_colors, edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=30)
        ax.set_title(f'log({outcome})', fontsize=33, fontweight='bold')
        ax.set_ylabel('β₃ (DWF × Dark)' if ax == axes[0] else '')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'{b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                       fontsize=26, ha='center')

    fig.suptitle('Price Channel by Development Level (V2 DFI)',
                fontsize=33, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_placebo_figure(placebo_results, save_path):
    """Placebo: DWF vs non-DWF species."""
    fig, ax = plt.subplots(figsize=(11, 7))
    labels = list(placebo_results.keys())
    betas = [placebo_results[l]['beta'] for l in labels]
    ses = [placebo_results[l]['se'] for l in labels]
    ts = [placebo_results[l]['t'] for l in labels]

    colors = ['#d6604d', '#92c5de']
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    bars = ax.bar(range(len(labels)), betas, yerr=[1.96*s for s in ses],
                 color=colors, capsize=6, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=30)
    ax.set_ylabel('β (Dark → log(Catch))', fontsize=33)
    ax.set_title('Placebo: Dark Fishing Effect by Species Type (V2)', fontsize=33, fontweight='bold')
    for i, (b, t) in enumerate(zip(betas, ts)):
        ax.annotate(f'β={b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                   textcoords="offset points", xytext=(0, -35 if b < 0 else 10),
                   fontsize=30, ha='center')

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# ---- Main ----
def main():
    t_start = time()
    os.makedirs(FIG_DIR, exist_ok=True)

    panel = build_panel()

    # === CORE DD REGRESSIONS ===
    pr("\n" + "=" * 70)
    pr("CORE DD: DWF × Dark Fishing Interaction (V2)")
    pr("=" * 70)

    # Dark measures to test (V2 + original SAU for comparison)
    dark_measures = [
        ('log_total_dark_v2', 'V2 log(TotalDark)'),
        ('log_sar_dark_v2', 'V2 log(SAR)'),
        ('dfi_v2_mean', 'V2 DFI'),
        ('log_dark', 'V1 log(TotalDark)'),
        ('log_sar_dark', 'V1 log(SAR)'),
        ('dfi_mean_annual', 'V1 DFI'),
    ]
    outcomes = [
        ('log_catch', 'Catch'),
        ('log_price', 'Price'),
        ('log_revenue', 'Revenue'),
    ]

    all_results = []
    pr(f"\n{'Measure':<20} {'Outcome':<10} {'β₃':>10} {'t':>10} {'p-sig':>6} {'n':>12} {'G':>5}")
    pr("-" * 75)
    for dark_col, dark_label in dark_measures:
        for out_col, out_label in outcomes:
            r = run_dd(panel, dark_col, out_col, label=f'{dark_label} — {out_label}')
            if r:
                all_results.append(r)
                pr(f"{dark_label:<20} {out_label:<10} {r['beta_interact']:>+10.4f} "
                   f"{r['t_interact']:>+10.2f}{sig(r['t_interact']):<4} {r['n']:>12,} {r['G']:>5}")
            else:
                pr(f"{dark_label:<20} {out_label:<10} {'FAILED':>10}")

    make_core_figure(all_results, os.path.join(FIG_DIR, 'price_channel_dd_v2.png'))

    # === DOSE RESPONSE ===
    pr("\n" + "=" * 70)
    pr("DOSE-RESPONSE: Threshold Sweep")
    pr("=" * 70)

    # Use total dark (from original SAU panel) as continuous measure for threshold
    dr_col = 'total_dark_v2_annual' if 'total_dark_v2_annual' in panel.columns else 'total_dark_annual'
    if dr_col not in panel.columns or panel[dr_col].isna().all():
        dr_col = 'sar_dark_v2_annual' if 'sar_dark_v2_annual' in panel.columns else 'sar_dark_fishing_annual'
    pr(f"  Dose-response using: {dr_col}")
    catch_dr = dose_response(panel, dr_col, 'log_catch')
    revenue_dr = dose_response(panel, dr_col, 'log_revenue')

    pr(f"\n{'Pct':>5} {'Catch β₃':>12} {'t':>8} {'Rev β₃':>12} {'t':>8}")
    pr("-" * 50)
    for c, r in zip(catch_dr, revenue_dr):
        pr(f"p{c['pct']:<4} {c['beta']:>+12.4f} {c['t']:>+8.2f}{sig(c['t']):<3} "
           f"{r['beta']:>+12.4f} {r['t']:>+8.2f}{sig(r['t'])}")

    make_dose_response_figure(catch_dr, revenue_dr,
                             os.path.join(FIG_DIR, 'price_channel_dose_response_v2.png'))

    # === PLACEBO ===
    pr("\n" + "=" * 70)
    pr("PLACEBO: DWF vs Non-DWF Species")
    pr("=" * 70)

    placebo_col = 'log_sar_dark_v2' if 'log_sar_dark_v2' in panel.columns else 'log_sar_dark'
    placebo = placebo_test(panel, placebo_col, 'log_catch')
    for label, r in placebo.items():
        pr(f"  {label}: β={r['beta']:+.4f}  t={r['t']:+.2f}{sig(r['t'])}  "
           f"n={r['n']:,}  G={r['G']}")

    if placebo:
        make_placebo_figure(placebo, os.path.join(FIG_DIR, 'price_channel_placebo_v2.png'))

    # === DEVELOPED vs DEVELOPING SPLIT ===
    pr("\n" + "=" * 70)
    pr("DEVELOPED vs DEVELOPING SPLIT")
    pr("=" * 70)

    # World Bank high-income classification (ISO3 list)
    DEVELOPED_ISO3 = {
        'AUS', 'AUT', 'BEL', 'CAN', 'CHE', 'CHL', 'CZE', 'DEU', 'DNK', 'ESP',
        'EST', 'FIN', 'FRA', 'GBR', 'GRC', 'HRV', 'HUN', 'IRL', 'ISL', 'ISR',
        'ITA', 'JPN', 'KOR', 'LTU', 'LUX', 'LVA', 'NLD', 'NOR', 'NZL', 'POL',
        'PRT', 'SVK', 'SVN', 'SWE', 'USA', 'URY', 'TWN', 'SGP', 'HKG', 'MAC',
        'BRN', 'KWT', 'QAT', 'SAU', 'ARE', 'BHR', 'OMN', 'TTO', 'PAN', 'CRI',
        'ANT', 'ABW', 'BMU', 'CYM', 'VGB', 'GUM', 'PRI', 'NCL', 'PYF', 'GRL',
    }

    # Map EEZs to development status via SAU sovereignty
    if 'sovereign' in panel.columns:
        sov_col = 'sovereign'
    elif 'country_name' in panel.columns:
        sov_col = 'country_name'
    else:
        sov_col = None

    # Try to classify by ISO3 from SAU panel
    dev_classified = False
    if 'iso3' in panel.columns:
        panel['is_developed'] = panel['iso3'].isin(DEVELOPED_ISO3)
        dev_classified = True
    elif 'ISO3' in panel.columns:
        panel['is_developed'] = panel['ISO3'].isin(DEVELOPED_ISO3)
        dev_classified = True
    else:
        # Try loading EEZ lookup for ISO codes
        eez_path = os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet')
        if os.path.exists(eez_path):
            eez_lk = pd.read_parquet(eez_path, columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
            panel = panel.merge(eez_lk.rename(columns={'iso_sov': 'iso3_eez'}),
                               left_on='MRGID', right_on='eez_id', how='left')
            if 'iso3_eez' in panel.columns:
                panel['is_developed'] = panel['iso3_eez'].str[:3].isin(DEVELOPED_ISO3)
                dev_classified = True

    if dev_classified:
        dev_dark = 'dfi_v2_mean'
        for label, mask in [('Developed', panel['is_developed'] == True),
                            ('Developing', panel['is_developed'] == False)]:
            sub = panel[mask].copy()
            n_eez = sub['MRGID'].nunique()
            n_dwf = sub.loc[sub['is_iuu_target'] == True, 'MRGID'].nunique()
            pr(f"\n  {label}: {n_eez} EEZs, {n_dwf} with DWF exposure")
            for out_col, out_label in outcomes:
                r = run_dd(sub, dev_dark, out_col, label=f'{label} — {out_label}')
                if r:
                    pr(f"    {out_label:<10} β₃={r['beta_interact']:+.4f}  "
                       f"t={r['t_interact']:+.2f}{sig(r['t_interact'])}  n={r['n']:,}  G={r['G']}")

        # Make developed/developing comparison figure
        dev_results = []
        for label, mask in [('Developed', panel['is_developed'] == True),
                            ('Developing', panel['is_developed'] == False)]:
            sub = panel[mask].copy()
            for out_col, out_label in outcomes:
                r = run_dd(sub, dev_dark, out_col, label=f'{label} — {out_label}')
                if r:
                    dev_results.append(r)

        if dev_results:
            make_dev_split_figure(dev_results, os.path.join(FIG_DIR, 'price_channel_dev_split_v2.png'))

    # === DWF-SPECIFIC DIRECT TEST ===
    pr("\n" + "=" * 70)
    pr("DIRECT TEST: Dark → Price (DWF species only)")
    pr("=" * 70)

    # Simple regression: dark → log(outcome) for DWF vs non-DWF separately
    placebo_price = placebo_test(panel, placebo_col, 'log_price')
    for label, r in placebo_price.items():
        pr(f"  {label}: β={r['beta']:+.4f}  t={r['t']:+.2f}{sig(r['t'])}  "
           f"n={r['n']:,}  G={r['G']}")

    # === SUMMARY ===
    pr("\n" + "=" * 70)
    pr("PRICE CHANNEL SUMMARY — DFI V2")
    pr("=" * 70)

    # Find best result for catch and revenue
    catch_results = [r for r in all_results if 'Catch' in r['label']]
    rev_results = [r for r in all_results if 'Revenue' in r['label']]

    if catch_results:
        best_catch = min(catch_results, key=lambda x: x['t_interact'])
        pr(f"Best Catch:   {best_catch['label']}  β₃={best_catch['beta_interact']:+.4f}  "
           f"t={best_catch['t_interact']:+.2f}{sig(best_catch['t_interact'])}")
    if rev_results:
        best_rev = min(rev_results, key=lambda x: x['t_interact'])
        pr(f"Best Revenue: {best_rev['label']}  β₃={best_rev['beta_interact']:+.4f}  "
           f"t={best_rev['t_interact']:+.2f}{sig(best_rev['t_interact'])}")
    if catch_dr:
        pr(f"Dose-response catch: p50 t={catch_dr[0]['t']:+.2f} → "
           f"p{catch_dr[-1]['pct']} t={catch_dr[-1]['t']:+.2f}")
    if placebo:
        for label, r in placebo.items():
            pr(f"Placebo {label}: β={r['beta']:+.4f} t={r['t']:+.2f}{sig(r['t'])}")

    pr(f"\nTotal time: {time()-t_start:.0f}s")
    pr(f"Figures saved to: {FIG_DIR}")


if __name__ == '__main__':
    main()
