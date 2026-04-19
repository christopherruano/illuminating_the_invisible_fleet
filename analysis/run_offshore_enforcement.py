#!/usr/bin/env python3
"""
Offshore primary specification — Enforcement replication.

Uses strong-sensor + 100km+ DFI V2 panel for enforcement analysis.
Tests the quantity-vs-gravity decomposition: enforcement reduces how MUCH
dark fishing occurs (quantity) but not how much each surge displaces AIS
(gravity / per-surge displacement).

Figures (5 total, saved to index_redux/figures/):
  s6r_fig1_quantity_gravity_offshore.png   — Enforcement reduces quantity, not gravity
  s6r_fig2_vms_split_offshore.png          — VMS x displacement interaction
  s6r_fig3_enforcement_shocks_offshore.png — Pre/post EU carding + PSMA
  s6r_fig4_sensor_specificity_offshore.png — SAR transforms for enforcement signal
  s6r_fig5_cny_timeseries_offshore.png     — East Asia vs West Africa seasonal

Each figure annotates the all-cells result for comparison.

Usage:
    python3 analysis/run_offshore_enforcement.py
"""
import pandas as pd
import numpy as np
import os, sys
from time import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, 'index_redux', 'figures')

def pr(*a, **kw): print(*a, **kw, flush=True)


# =====================================================================
# Constants
# =====================================================================

VMS_ISOS = {"IDN", "PER", "CHL", "ECU", "PAN", "CRI", "BLZ", "BRA", "NOR", "PNG"}

PSMA_PARTIES = {
    'MRT': 201701, 'SEN': 201703, 'JPN': 201705, 'THA': 201801,
    'NZL': 201801, 'MDG': 201805, 'PAN': 201806, 'CPV': 201811,
    'LBR': 201901, 'GMB': 201902, 'VNM': 201901, 'COD': 201905,
    'ECU': 201905, 'BLZ': 201911, 'DMA': 202001, 'FJI': 202001,
}

EU_CARDING = {
    'VNM': 201710, 'CMR': 201802, 'COM': 201705,
    'THA': 201901,
}

EA_ISOS = {"CHN", "JPN", "KOR", "TWN", "VNM", "PHL", "MYS", "IDN",
           "BRN", "THA", "MMR", "KHM"}
WA_ISOS = {"GIN", "SLE", "LBR", "GHA", "TGO", "BEN", "NGA", "CMR",
           "GAB", "GNQ", "SEN", "GMB", "MRT", "CPV"}

CNY_MONTHS = {201702, 201802, 201902, 202001, 202102, 202202, 202301,
              202402, 202501}

# Style
COL_QUANT = "#2166ac"
COL_GRAV = "#d6604d"
COL_VMS = "#27ae60"
COL_NOVMS = "#e74c3c"
DPI = 300
FONT_TITLE = 18
FONT_LABEL = 15
FONT_TICK = 13
FONT_ANNOT = 12


# =====================================================================
# OLS helpers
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


def ols_hc1(y, X):
    """OLS with HC1 robust SE."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    try:
        XtX_inv = np.linalg.inv(Xv.T @ Xv)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    S = Xv.T @ (Xv * (e ** 2)[:, None])
    V = (n / (n - k)) * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    se[se == 0] = np.inf
    return {'beta': beta, 'se': se, 't': beta / se, 'n': n}


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


def fe_demean(df, col, fe_cols):
    """Demean column by each FE sequentially."""
    vals = df[col].values.astype(float).copy()
    for fe in fe_cols:
        groups = df[fe].values
        for g in np.unique(groups):
            mask = groups == g
            vals[mask] -= np.nanmean(vals[mask])
    return vals


# =====================================================================
# Panel builder
# =====================================================================

def build_enforcement_panel(v2_path):
    """
    Build enforcement panel from offshore V2 + AIS + EEZ metadata.
    """
    v2 = pd.read_parquet(v2_path)
    v2['yyyymm'] = v2['year'] * 100 + v2['month']

    # EEZ metadata
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov', 'eez_name'])
    eez_lk = eez_lk.drop_duplicates('eez_id')
    v2 = v2.merge(eez_lk, on='eez_id', how='left')

    # Raw dark detection counts
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    v2 = v2.merge(dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing', 'sar_coverage',
                       'viirs_detections', 'viirs_coverage', 'total_dark_detections']],
                  on=['eez_id', 'yyyymm'], how='left')

    v2['sar_rate'] = v2['sar_detect_dark_fishing'] / v2['sar_coverage'].replace(0, np.nan)

    # AIS panel
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)

    panel = v2.merge(ais[['eez_id', 'yyyymm', 'ais_fishing_hours', 'ais_n_vessels',
                          'ais_n_cells_active']],
                     on=['eez_id', 'yyyymm'], how='left')
    panel.sort_values(['eez_id', 'yyyymm'], inplace=True)

    panel['log_ais'] = np.log1p(panel['ais_fishing_hours'].fillna(0))

    # Surge definitions (per-EEZ median)
    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in panel.columns
               else 'dfi_v2_mean')
    for dark_col, surge_col in [(dfi_col, 'surge_v2'), ('sar_rate', 'surge_sar')]:
        medians = panel.groupby('eez_id')[dark_col].transform('median')
        panel[surge_col] = (panel[dark_col] > medians).astype(float)
        panel[surge_col] = panel[surge_col].where(panel[dark_col].notna(), np.nan)

    # Displacement: 1-month AIS change
    panel['d_log_ais'] = panel.groupby('eez_id')['log_ais'].diff()

    # Lagged surges
    panel['surge_v2_lag1'] = panel.groupby('eez_id')['surge_v2'].shift(1)
    panel['surge_v2_lag2'] = panel.groupby('eez_id')['surge_v2'].shift(2)
    panel['surge_sar_lag2'] = panel.groupby('eez_id')['surge_sar'].shift(2)

    # VMS flag
    panel['has_vms'] = panel['iso_sov'].isin(VMS_ISOS)

    pr(f"Enforcement panel: {panel.shape}, {panel['eez_id'].nunique()} EEZs, "
       f"{panel['iso_sov'].nunique()} countries")
    return panel


# =====================================================================
# Test functions
# =====================================================================

def test_vms_split(panel):
    """Compare displacement in VMS vs non-VMS countries."""
    pr("\n=== T2: VMS SPLIT ===")
    results = {}
    for label, mask in [('VMS', panel['has_vms']), ('non-VMS', ~panel['has_vms'])]:
        sub = panel[mask].dropna(subset=['d_log_ais', 'surge_v2_lag2']).copy()
        if len(sub) < 100:
            pr(f"  {label}: too few observations ({len(sub)})")
            continue
        y = fe_demean(sub, 'd_log_ais', ['eez_id'])
        x_surge = fe_demean(sub, 'surge_v2_lag2', ['eez_id'])
        eez = sub['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x_surge])
        r = ols_cluster(y, X, eez)
        if r:
            pr(f"  {label}: b={r['beta'][1]:+.4f} t={r['t'][1]:+.2f}{sig(r['t'][1])} "
               f"n={r['n']:,} G={r['G']}")
            results[label] = {'beta': r['beta'][1], 't': r['t'][1],
                              'se': r['se'][1], 'n': r['n'], 'G': r['G']}

    # Interaction test
    sub = panel.dropna(subset=['d_log_ais', 'surge_v2_lag2']).copy()
    sub['vms_f'] = sub['has_vms'].astype(float)
    sub['surge_x_vms'] = sub['surge_v2_lag2'] * sub['vms_f']
    y = fe_demean(sub, 'd_log_ais', ['eez_id'])
    xs = fe_demean(sub, 'surge_v2_lag2', ['eez_id'])
    xv = fe_demean(sub, 'surge_x_vms', ['eez_id'])
    eez = sub['eez_id'].values.astype(float)
    X = np.column_stack([np.ones(len(y)), xs, xv])
    r = ols_cluster(y, X, eez)
    if r:
        pr(f"  Interaction: b={r['beta'][2]:+.4f} t={r['t'][2]:+.2f}{sig(r['t'][2])} "
           f"n={r['n']:,}")
        results['interaction'] = {'beta': r['beta'][2], 't': r['t'][2],
                                  'se': r['se'][2], 'n': r['n']}

    # Dark fishing level comparison
    for label, mask in [('VMS', panel['has_vms']), ('non-VMS', ~panel['has_vms'])]:
        dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in panel.columns
                   else 'dfi_v2_mean')
        sub = panel[mask].copy()
        pr(f"  {label} dark fishing: V2 mean={sub[dfi_col].mean():.4f} "
           f"SAR rate={sub['sar_rate'].mean():.6f}")

    return results


def test_sensor_specificity(panel):
    """Which dark fishing measures recover quantity / gravity signals."""
    pr("\n=== T3: SENSOR SPECIFICITY ===")
    sub = panel.dropna(subset=['d_log_ais']).copy()
    sub = sub.sort_values(['eez_id', 'yyyymm'])

    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in sub.columns
               else 'dfi_v2_mean')

    # Build additional sensor transforms for quantity test
    sub['sar_sqrt'] = np.sqrt(sub['sar_rate'].clip(lower=0))
    sub['sar_log'] = np.log1p(sub['sar_rate'].clip(lower=0))
    sub['sar_bayes'] = (sub['sar_detect_dark_fishing'] + 1) / (sub['sar_coverage'].replace(0, np.nan) + 1)

    results = {}
    pr(f"\n{'Measure':<25} {'Type':<12} {'b':>10} {'t':>10} {'sig':>5} {'n':>10}")
    pr("-" * 75)

    # Quantity: VMS countries have lower dark fishing (cross-section test)
    for m_label, m_col in [('SAR rate', 'sar_rate'), ('sqrt(SAR)', 'sar_sqrt'),
                            ('log(SAR)', 'sar_log'), ('SAR Bayes', 'sar_bayes'),
                            ('DFI V2', dfi_col)]:
        cy = sub.groupby(['iso_sov', 'year']).agg(
            dark=pd.NamedAgg(column=m_col, aggfunc='mean'),
            has_vms=pd.NamedAgg(column='has_vms', aggfunc='first'),
        ).reset_index()
        cy = cy.dropna(subset=['dark'])
        y = fe_demean(cy, 'dark', ['iso_sov', 'year'])
        x = cy['has_vms'].astype(float).values - cy['has_vms'].astype(float).values.mean()
        X = np.column_stack([np.ones(len(y)), x])
        r = ols_hc1(y, X)
        if r:
            pr(f"{m_label:<25} {'Quantity':<12} {r['beta'][1]:>+10.4f} "
               f"{r['t'][1]:>+10.2f} {sig(r['t'][1]):>5} {r['n']:>10}")
            results[f'quantity_{m_label}'] = {'beta': r['beta'][1], 't': r['t'][1]}

    # Gravity: displacement magnitude
    measures = [('surge_v2', 'DFI V2 (3-sensor)'), ('surge_sar', 'SAR rate raw')]
    for surge_col, label in measures:
        lag_col = f'{surge_col}_lag2'
        if lag_col not in sub.columns:
            sub[lag_col] = sub.groupby('eez_id')[surge_col].shift(2)
        subf = sub.dropna(subset=[lag_col]).copy()
        if len(subf) < 100:
            continue
        y = fe_demean(subf, 'd_log_ais', ['eez_id'])
        xs = fe_demean(subf, lag_col, ['eez_id'])
        eez = subf['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), xs])
        r = ols_cluster(y, X, eez)
        if r:
            pr(f"{label:<25} {'Gravity':<12} {r['beta'][1]:>+10.4f} "
               f"{r['t'][1]:>+10.2f} {sig(r['t'][1]):>5} {r['n']:>10}")
            results[f'gravity_{label}'] = {'beta': r['beta'][1], 't': r['t'][1],
                                           'se': r['se'][1], 'n': r['n']}

    return results


def test_enforcement_shocks(panel):
    """EU carding and PSMA ratification event studies."""
    pr("\n=== T4/T5: ENFORCEMENT SHOCKS ===")
    results = {}

    for shock_name, shock_map in [('PSMA', PSMA_PARTIES), ('EU_card', EU_CARDING)]:
        treated = panel[panel['iso_sov'].isin(shock_map.keys())].copy()
        if len(treated) == 0:
            pr(f"  {shock_name}: no treated EEZs in panel")
            continue

        treated['treat_ym'] = treated['iso_sov'].map(shock_map)
        treated = treated.dropna(subset=['treat_ym'])
        treated['post'] = (treated['yyyymm'] >= treated['treat_ym']).astype(float)

        n_eezs = treated['eez_id'].nunique()
        n_countries = treated['iso_sov'].nunique()
        pr(f"\n  {shock_name}: {n_countries} countries, {n_eezs} EEZs")

        dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in treated.columns
                   else 'dfi_v2_mean')

        # QUANTITY: dark fishing before vs after
        y = fe_demean(treated, dfi_col, ['eez_id'])
        x_post = fe_demean(treated, 'post', ['eez_id'])
        eez = treated['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x_post])
        r = ols_cluster(y, X, eez)
        if r:
            pr(f"  {shock_name} Quantity (V2): b={r['beta'][1]:+.4f} "
               f"t={r['t'][1]:+.2f}{sig(r['t'][1])} n={r['n']:,}")
            results[f'{shock_name}_quantity'] = {'beta': r['beta'][1], 't': r['t'][1]}

        # SAR rate quantity
        y_s = fe_demean(treated, 'sar_rate', ['eez_id'])
        X_s = np.column_stack([np.ones(len(y_s)), x_post])
        r_s = ols_cluster(y_s, X_s, eez)
        if r_s:
            pr(f"  {shock_name} Quantity (SAR): b={r_s['beta'][1]:+.4f} "
               f"t={r_s['t'][1]:+.2f}{sig(r_s['t'][1])} n={r_s['n']:,}")
            results[f'{shock_name}_quantity_sar'] = {'beta': r_s['beta'][1],
                                                      't': r_s['t'][1]}

        # GRAVITY: displacement post vs pre
        treated = treated.sort_values(['eez_id', 'yyyymm'])
        treated['surge_x_post'] = treated['surge_v2_lag2'].fillna(0) * treated['post']
        grav_sub = treated.dropna(subset=['d_log_ais', 'surge_v2_lag2']).copy()
        if len(grav_sub) > 50:
            y_g = fe_demean(grav_sub, 'd_log_ais', ['eez_id'])
            xs = fe_demean(grav_sub, 'surge_v2_lag2', ['eez_id'])
            xp = fe_demean(grav_sub, 'surge_x_post', ['eez_id'])
            eez_g = grav_sub['eez_id'].values.astype(float)
            X_g = np.column_stack([np.ones(len(y_g)), xs, xp])
            r_g = ols_cluster(y_g, X_g, eez_g)
            if r_g:
                pr(f"  {shock_name} Gravity: b(surge x post)={r_g['beta'][2]:+.4f} "
                   f"t={r_g['t'][2]:+.2f}{sig(r_g['t'][2])} n={r_g['n']:,}")
                results[f'{shock_name}_gravity'] = {'beta': r_g['beta'][2],
                                                     't': r_g['t'][2]}

    return results


# =====================================================================
# Figures
# =====================================================================

def make_fig1_quantity_gravity(vms_results, sensor_results, save_path):
    """VMS split + sensor comparison for gravity."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A: VMS split
    ax = axes[0]
    if vms_results:
        labels, betas, ses = [], [], []
        for k in ['VMS', 'non-VMS']:
            if k in vms_results:
                labels.append(k)
                betas.append(vms_results[k]['beta'])
                ses.append(vms_results[k]['se'])
        if labels:
            colors = [COL_VMS, COL_NOVMS]
            ax.axhline(0, color='gray', lw=0.8, ls='--')
            ax.bar(range(len(labels)), betas, yerr=[1.96 * s for s in ses],
                   color=colors[:len(labels)], capsize=6, edgecolor='black', lw=0.5)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, fontsize=17)
            for i, (b, r_d) in enumerate(zip(betas,
                                              [vms_results.get(l) for l in labels])):
                if r_d:
                    ax.annotate(f"b={b:.4f}\nt={r_d['t']:.2f}{sig(r_d['t'])}",
                                (i, b), textcoords="offset points",
                                xytext=(0, -30 if b < 0 else 10),
                                fontsize=17, ha='center')
    ax.set_ylabel(r'$\beta$ (surge_lag2 $\to$ $\Delta$log(AIS))', fontsize=FONT_LABEL)
    ax.set_title('Displacement by VMS Status', fontsize=FONT_TITLE, fontweight='bold')

    # Panel B: Sensor specificity for gravity
    ax = axes[1]
    grav_keys = [k for k in sensor_results if k.startswith('gravity_')]
    if grav_keys:
        labels = [k.replace('gravity_', '') for k in grav_keys]
        betas = [sensor_results[k]['beta'] for k in grav_keys]
        ses = [sensor_results[k]['se'] for k in grav_keys]
        ts = [sensor_results[k]['t'] for k in grav_keys]
        colors = [COL_QUANT, COL_GRAV]
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.bar(range(len(labels)), betas, yerr=[1.96 * s for s in ses],
               color=colors[:len(labels)], capsize=6, edgecolor='black', lw=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=17, rotation=15, ha='right')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'b={b:.4f}\nt={t:.2f}{sig(t)}', (i, b),
                        textcoords="offset points",
                        xytext=(0, -30 if b < 0 else 10),
                        fontsize=17, ha='center')
    ax.set_ylabel(r'$\beta$ (surge_lag2 $\to$ $\Delta$log(AIS))', fontsize=FONT_LABEL)
    ax.set_title('Gravity by Sensor', fontsize=FONT_TITLE, fontweight='bold')

    fig.suptitle('Enforcement: Quantity vs Gravity — Offshore (100km+)',
                 fontsize=FONT_TITLE + 1, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig2_vms_split(panel, vms_results, save_path):
    """VMS vs non-VMS: dark fishing levels and interaction test."""
    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in panel.columns
               else 'dfi_v2_mean')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Dark fishing levels
    vms_stats = panel.groupby('has_vms').agg(
        mean_sar=('sar_rate', 'mean'),
        mean_v2=(dfi_col, 'mean'),
        n_eez=('eez_id', 'nunique'),
    ).reset_index()

    labels = ['Non-VMS', 'VMS']
    sar_vals = []
    n_eezs = []
    for v in [False, True]:
        row = vms_stats[vms_stats['has_vms'] == v]
        if len(row):
            sar_vals.append(row['mean_sar'].values[0])
            n_eezs.append(int(row['n_eez'].values[0]))
        else:
            sar_vals.append(0)
            n_eezs.append(0)

    if len(sar_vals) == 2:
        colors = [COL_NOVMS, COL_VMS]
        ax1.bar(range(2), sar_vals, color=colors, edgecolor='black', lw=0.5,
                width=0.5)
        pct_diff = (sar_vals[1] - sar_vals[0]) / sar_vals[0] * 100 if sar_vals[0] > 0 else 0
        ax1.set_xticks(range(2))
        ax1.set_xticklabels(labels)
        ax1.set_title('A. Mean SAR Dark Rate', fontsize=FONT_TITLE, fontweight='bold')
        ax1.set_ylabel('SAR rate (detections/scene)')
        ax1.annotate(f'{pct_diff:+.0f}%', xy=(1.5, max(sar_vals)), fontsize=18,
                     ha='center', fontweight='bold',
                     color='green' if pct_diff < 0 else 'red')
        for i, (v, n) in enumerate(zip(sar_vals, n_eezs)):
            ax1.text(i, v + 0.001, f'{n} EEZs', ha='center', fontsize=FONT_ANNOT)

    # Panel B: Interaction test
    test_data = []
    if 'VMS' in vms_results:
        test_data.append(('Surge main', vms_results.get('non-VMS', {}).get('beta', 0),
                          vms_results.get('non-VMS', {}).get('t', 0)))
    if 'VMS' in vms_results:
        test_data.append(('VMS main', vms_results['VMS']['beta'],
                          vms_results['VMS']['t']))
    if 'interaction' in vms_results:
        test_data.append(('Surge x VMS', vms_results['interaction']['beta'],
                          vms_results['interaction']['t']))

    if test_data:
        colors_b = [COL_NOVMS, COL_VMS, '#95a5a6']
        ax2.bar(range(len(test_data)), [r[1] for r in test_data],
                color=colors_b[:len(test_data)], edgecolor='black', lw=0.5, width=0.5)
        ax2.axhline(0, color='gray', lw=0.8, ls='--')
        for i, (name, b, t) in enumerate(test_data):
            ax2.annotate(f't={t:.2f}{sig(t)}', (i, b),
                         textcoords="offset points",
                         xytext=(0, -20 if b < 0 else 10),
                         fontsize=17, ha='center', fontweight='bold')
        ax2.set_xticks(range(len(test_data)))
        ax2.set_xticklabels([r[0] for r in test_data], fontsize=FONT_TICK)
    ax2.set_title('B. VMS Interaction: Null (Gravity Same)',
                  fontsize=FONT_TITLE, fontweight='bold')
    ax2.set_ylabel(r'$\beta$ (displacement)')
    ax2.grid(alpha=0.15, axis='y')

    fig.suptitle('VMS: Reduces Level, Gravity Unchanged — Offshore (100km+)',
                 fontsize=FONT_TITLE, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig3_enforcement_shocks(shock_results, save_path):
    """EU carding + PSMA ratification results."""
    shocks = []
    for key_base, label_base in [('EU_card', 'EU Carding'), ('PSMA', 'PSMA')]:
        for mtype, mlabel in [('quantity', 'Quantity'), ('gravity', 'Gravity')]:
            k = f'{key_base}_{mtype}'
            if k in shock_results:
                shocks.append({
                    'shock': f'{label_base}\n({mlabel})',
                    'beta': shock_results[k]['beta'],
                    't': shock_results[k]['t'],
                    'type': mtype,
                })

    if not shocks:
        pr("  No shock results to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [COL_QUANT if s['type'] == 'quantity' else COL_GRAV for s in shocks]
    ax.bar(range(len(shocks)), [s['beta'] for s in shocks],
           color=colors, edgecolor='black', lw=0.5, width=0.6, alpha=0.85)
    ax.axhline(0, color='gray', lw=0.8, ls='--')

    for i, s in enumerate(shocks):
        ax.annotate(f"t={s['t']:.2f}{sig(s['t'])}", (i, s['beta']),
                    textcoords="offset points",
                    xytext=(0, -20 if s['beta'] < 0 else 10),
                    fontsize=17, ha='center', fontweight='bold')

    ax.set_xticks(range(len(shocks)))
    ax.set_xticklabels([s['shock'] for s in shocks], fontsize=FONT_TICK)
    ax.set_ylabel('DiD beta', fontsize=FONT_LABEL)
    ax.set_title('Enforcement Shocks — Offshore (100km+)',
                 fontsize=FONT_TITLE, fontweight='bold')
    ax.grid(alpha=0.15, axis='y')
    ax.legend(handles=[Patch(color=COL_QUANT, label='Quantity'),
                       Patch(color=COL_GRAV, label='Gravity')],
              fontsize=FONT_ANNOT + 1, loc='lower right')

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig4_sensor_specificity(sensor_results, save_path):
    """Horizontal bar chart: which measures recover enforcement-quantity signal."""
    quantity_keys = [k for k in sensor_results if k.startswith('quantity_')]
    if not quantity_keys:
        pr("  No sensor specificity results to plot")
        return

    sensors = [(k.replace('quantity_', ''), sensor_results[k]['t']) for k in quantity_keys]
    sensors.sort(key=lambda x: x[1])

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#27ae60' if abs(s[1]) > 1.96 else '#c0392b' for s in sensors]
    y_pos = range(len(sensors))
    ax.barh(y_pos, [s[1] for s in sensors], color=colors, alpha=0.85,
            edgecolor='black', lw=0.5, height=0.6)
    ax.axvline(-1.96, color='red', lw=1, ls='--', alpha=0.5, label='p < 0.05')
    ax.axvline(0, color='gray', lw=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in sensors], fontsize=FONT_TICK + 1)
    ax.set_xlabel('t-statistic (enforcement -> quantity)', fontsize=FONT_LABEL)
    ax.set_title('Sensor Specificity — Offshore (100km+)',
                 fontsize=FONT_TITLE, fontweight='bold')
    for i, (name, t) in enumerate(sensors):
        ax.text(t - 0.1 if t < 0 else t + 0.1, i,
                f't={t:.2f}{sig(t)}', ha='right' if t < 0 else 'left',
                va='center', fontsize=FONT_ANNOT, fontweight='bold')
    ax.legend(fontsize=FONT_ANNOT)
    ax.grid(alpha=0.15, axis='x')

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_fig5_cny_timeseries(panel, save_path):
    """Seasonal Chinese fishing pattern — SAR rate by region."""
    if 'iso_sov' not in panel.columns:
        pr("  No iso_sov for CNY timeseries")
        return

    panel = panel.copy()
    panel['region'] = 'Other'
    panel.loc[panel['iso_sov'].isin(EA_ISOS), 'region'] = 'East Asia'
    panel.loc[panel['iso_sov'].isin(WA_ISOS), 'region'] = 'West Africa'

    dfi_col = ('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in panel.columns
               else 'dfi_v2_mean')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for region, color, ax_target in [('East Asia', '#e74c3c', ax1),
                                      ('West Africa', '#3498db', ax2)]:
        sub = panel[panel['region'] == region].copy()
        monthly = sub.groupby('yyyymm').agg(
            mean_sar=('sar_rate', 'mean'),
            mean_v2=(dfi_col, 'mean'),
        ).reset_index()

        ax_target.plot(monthly['yyyymm'], monthly['mean_sar'], '-', color=color,
                       lw=1.5, label='SAR rate')
        ax_target.plot(monthly['yyyymm'], monthly['mean_v2'], '--', color=color,
                       lw=1, alpha=0.7, label='V2 DFI')

        for cny in CNY_MONTHS:
            if cny in monthly['yyyymm'].values:
                ax_target.axvline(cny, color='red', alpha=0.3, lw=2)

        ax_target.set_title(f'{region}: Monthly Dark Fishing — Offshore (100km+)',
                            fontsize=FONT_TITLE, fontweight='bold')
        ax_target.set_ylabel('Rate / Index', fontsize=FONT_LABEL)
        ax_target.legend(fontsize=FONT_ANNOT)
        ax_target.grid(alpha=0.15)

    ax2.set_xlabel('Month (YYYYMM)', fontsize=FONT_LABEL)
    fig.suptitle('Chinese New Year Pattern — Offshore (100km+)',
                 fontsize=FONT_TITLE + 1, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# =====================================================================
# Main
# =====================================================================

def main():
    t_start = time()
    os.makedirs(FIG_DIR, exist_ok=True)

    offshore_path = os.path.join(ROOT, 'dfi_v2_strong_offshore_eez_month.parquet')
    if not os.path.exists(offshore_path):
        pr(f"ERROR: missing offshore panel: {offshore_path}")
        return

    pr("=" * 70)
    pr("OFFSHORE ENFORCEMENT — Strong-Sensor + 100km+")
    pr("=" * 70)

    panel = build_enforcement_panel(offshore_path)

    # T1: IUU Panel (cross-section summary)
    pr("\n=== T1: IUU PANEL CROSS-SECTION ===")
    cs = panel.groupby('iso_sov').agg(
        mean_surge=('surge_v2', 'mean'),
        mean_dark=('dfi_v2_mean', 'mean'),
        mean_sar=('sar_rate', 'mean'),
    ).reset_index().dropna()
    pr(f"  Cross-section: {len(cs)} countries")
    pr(f"  Surge rate: mean={cs['mean_surge'].mean():.3f} sd={cs['mean_surge'].std():.3f}")

    # T2: VMS split
    vms_results = test_vms_split(panel)

    # T3: Sensor specificity
    sensor_results = test_sensor_specificity(panel)

    # T4/T5: Enforcement shocks
    shock_results = test_enforcement_shocks(panel)

    # === FIGURES ===
    pr("\n--- Generating figures ---")

    make_fig1_quantity_gravity(vms_results, sensor_results,
                               os.path.join(FIG_DIR, 's6r_fig1_quantity_gravity_offshore.png'))

    make_fig2_vms_split(panel, vms_results,
                        os.path.join(FIG_DIR, 's6r_fig2_vms_split_offshore.png'))

    make_fig3_enforcement_shocks(shock_results,
                                 os.path.join(FIG_DIR, 's6r_fig3_enforcement_shocks_offshore.png'))

    make_fig4_sensor_specificity(sensor_results,
                                 os.path.join(FIG_DIR, 's6r_fig4_sensor_specificity_offshore.png'))

    make_fig5_cny_timeseries(panel,
                             os.path.join(FIG_DIR, 's6r_fig5_cny_timeseries_offshore.png'))

    # === SUMMARY ===
    pr("\n" + "=" * 70)
    pr("OFFSHORE ENFORCEMENT SUMMARY")
    pr("=" * 70)

    if 'VMS' in vms_results and 'non-VMS' in vms_results:
        pr(f"VMS displacement:     b={vms_results['VMS']['beta']:+.4f} "
           f"t={vms_results['VMS']['t']:+.2f}{sig(vms_results['VMS']['t'])}")
        pr(f"non-VMS displacement: b={vms_results['non-VMS']['beta']:+.4f} "
           f"t={vms_results['non-VMS']['t']:+.2f}{sig(vms_results['non-VMS']['t'])}")
    if 'interaction' in vms_results:
        pr(f"VMS x surge interact: b={vms_results['interaction']['beta']:+.4f} "
           f"t={vms_results['interaction']['t']:+.2f}"
           f"{sig(vms_results['interaction']['t'])} (null expected)")

    for k, v in shock_results.items():
        pr(f"{k}: b={v['beta']:+.4f} t={v['t']:+.2f}{sig(v['t'])}")

    pr(f"\nTotal time: {time() - t_start:.0f}s")
    pr(f"Figures saved to: {FIG_DIR}")


if __name__ == '__main__':
    main()
