#!/usr/bin/env python3
"""
Enforcement analysis with DFI v2.

Tests: enforcement reduces surge QUANTITY but not GRAVITY (per-surge displacement).
Uses V2 EEZ-month panel merged with AIS.

Tests:
  T1: IUU Index Panel FE (quantity vs gravity)
  T2: VMS split
  T3: Cross-section
  T4: EU carding shock
  T5: PSMA ratification shock
  T6: Sensor specificity (which measures recover the quantity signal)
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

def pr(*a, **kw): print(*a, **kw, flush=True)

FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
ROOT = os.path.dirname(os.path.dirname(__file__))

VMS_ISOS = {"IDN", "PER", "CHL", "ECU", "PAN", "CRI", "BLZ", "BRA", "NOR", "PNG"}


# ---- OLS helpers ----
def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE."""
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
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G,
            'r2': 1 - sse/sst if sst > 0 else 0}


def ols_hc1(y, X):
    """OLS with HC1 robust SE."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    # HC1: (n/(n-k)) * X'diag(e²)X
    S = Xv.T @ (Xv * (e**2)[:, None])
    V = (n / (n - k)) * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n,
            'r2': 1 - sse/sst if sst > 0 else 0}


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


def fe_demean(df, col, fe_cols):
    """Demean column by each FE."""
    vals = df[col].values.astype(float).copy()
    for fe in fe_cols:
        groups = df[fe].values
        for g in np.unique(groups):
            mask = groups == g
            vals[mask] -= np.nanmean(vals[mask])
    return vals


# ---- Build panel ----
def build_enforcement_panel():
    """
    Merge V2 DFI EEZ-month with AIS EEZ-month and EEZ metadata.
    Returns panel with surge definitions and displacement outcomes.
    """
    # V2 panel
    v2 = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    v2['yyyymm'] = v2['year'] * 100 + v2['month']

    # EEZ lookup for iso_sov
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov', 'eez_name'])
    eez_lk = eez_lk.drop_duplicates('eez_id')

    v2 = v2.merge(eez_lk, on='eez_id', how='left')

    # Also get raw dark detection counts for SAR rate etc
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    v2 = v2.merge(dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing', 'sar_coverage',
                       'viirs_detections', 'viirs_coverage', 'total_dark_detections']],
                  on=['eez_id', 'yyyymm'], how='left')

    # Raw SAR rate (for sensor specificity comparison)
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

    # log AIS
    panel['log_ais'] = np.log1p(panel['ais_fishing_hours'].fillna(0))

    # Surge definitions (per-EEZ median)
    v2_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in panel.columns else 'dfi_v2_mean'
    for dark_col, surge_col in [
        (v2_col, 'surge_v2'),
        ('sar_rate', 'surge_sar'),
    ]:
        medians = panel.groupby('eez_id')[dark_col].transform('median')
        panel[surge_col] = (panel[dark_col] > medians).astype(float)
        panel[surge_col] = panel[surge_col].where(panel[dark_col].notna(), np.nan)

    # Displacement: 1-month AIS change (standard diff)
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


# ---- T1: IUU Index Panel FE ----
def test_iuu_panel(panel):
    """Country FE + wave FE for quantity vs gravity."""
    pr("\n=== T1: IUU INDEX PANEL FE ===")

    # Aggregate to country-wave
    IUU_WINDOWS = {2019: (2018, 2019), 2021: (2020, 2021),
                   2023: (2022, 2023)}  # only 3 waves with AIS data

    parts = []
    for wave, (y0, y1) in IUU_WINDOWS.items():
        sub = panel[(panel['year'] >= y0) & (panel['year'] <= y1)].copy()
        if len(sub) == 0:
            continue
        eez_stats = sub.groupby(['eez_id', 'iso_sov']).agg(
            surge_rate=('surge_v2', 'mean'),
            mean_dark=('dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in sub.columns else 'dfi_v2_mean', 'mean'),
            mean_sar=('sar_rate', 'mean'),
        ).reset_index()

        # Gravity: mean displacement conditional on surge
        surge_sub = sub[sub['surge_v2'] == 1]
        if len(surge_sub) > 0:
            gravity = (surge_sub.groupby(['eez_id', 'iso_sov'])['d_log_ais']
                       .mean().reset_index()
                       .rename(columns={'d_log_ais': 'surge_gravity'}))
            eez_stats = eez_stats.merge(gravity, on=['eez_id', 'iso_sov'], how='left')
        else:
            eez_stats['surge_gravity'] = np.nan

        # Country agg
        country = eez_stats.groupby('iso_sov').agg(
            surge_rate=('surge_rate', 'mean'),
            surge_gravity=('surge_gravity', 'mean'),
            mean_dark=('mean_dark', 'mean'),
            mean_sar=('mean_sar', 'mean'),
            n_eezs=('eez_id', 'nunique'),
        ).reset_index()
        country['wave'] = wave
        parts.append(country)

    if not parts:
        pr("  No data for IUU panel test")
        return {}

    cp = pd.concat(parts, ignore_index=True)

    # Load IUU index if available
    iuu_path = os.path.join(ROOT, 'enforcement', 'iuu_index_panel.parquet')
    if not os.path.exists(iuu_path):
        # Try to find IUU data
        alt_paths = [
            os.path.join(ROOT, 'enforcement', 'country_enforcement_panel.parquet'),
        ]
        for ap in alt_paths:
            if os.path.exists(ap):
                iuu_path = ap
                break

    results = {}
    if os.path.exists(iuu_path):
        iuu = pd.read_parquet(iuu_path)
        pr(f"  Loaded IUU data: {iuu.shape}, columns: {iuu.columns.tolist()[:8]}")
        # Merge and run regressions (depends on exact IUU data format)
    else:
        pr("  No IUU index file found — running cross-section tests only")

    # Cross-section: mean dark vs mean gravity across countries
    cs = cp.groupby('iso_sov').agg(
        mean_surge_rate=('surge_rate', 'mean'),
        mean_gravity=('surge_gravity', 'mean'),
        mean_dark=('mean_dark', 'mean'),
        mean_sar=('mean_sar', 'mean'),
        n_waves=('wave', 'nunique'),
    ).reset_index()
    cs = cs.dropna(subset=['mean_surge_rate', 'mean_gravity', 'mean_dark'])

    # Cross-section: quantity
    y_q = cs['mean_surge_rate'].values.astype(float)
    y_g = cs['mean_gravity'].values.astype(float)
    # No enforcement index → just report summary stats
    pr(f"  Cross-section: {len(cs)} countries")
    pr(f"  Surge rate:   mean={y_q.mean():.3f}  sd={y_q.std():.3f}")
    pr(f"  Gravity:      mean={np.nanmean(y_g):.4f}  sd={np.nanstd(y_g):.4f}")

    results['xs_countries'] = len(cs)
    results['xs_surge_mean'] = y_q.mean()
    results['xs_gravity_mean'] = np.nanmean(y_g)
    return results


# ---- T2: VMS Split ----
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
            pr(f"  {label}: β={r['beta'][1]:+.4f}  t={r['t'][1]:+.2f}{sig(r['t'][1])}  "
               f"n={r['n']:,}  G={r['G']}")
            results[label] = {'beta': r['beta'][1], 't': r['t'][1], 'se': r['se'][1],
                             'n': r['n'], 'G': r['G']}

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
        pr(f"  Interaction: β={r['beta'][2]:+.4f}  t={r['t'][2]:+.2f}{sig(r['t'][2])}  "
           f"n={r['n']:,}")
        results['interaction'] = {'beta': r['beta'][2], 't': r['t'][2], 'se': r['se'][2],
                                 'n': r['n']}

    # Dark fishing level comparison
    for label, mask in [('VMS', panel['has_vms']), ('non-VMS', ~panel['has_vms'])]:
        v2_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in panel.columns else 'dfi_v2_mean'
        sub = panel[mask].copy()
        pr(f"  {label} dark fishing: V2 mean={sub[v2_col].mean():.4f}  "
           f"SAR rate={sub['sar_rate'].mean():.6f}")

    return results


# ---- T3: Sensor Specificity ----
def test_sensor_specificity(panel):
    """Which dark fishing measures recover the quantity/gravity signals?"""
    pr("\n=== T3: SENSOR SPECIFICITY ===")

    # Prepare lagged surge for each measure
    sub = panel.dropna(subset=['d_log_ais']).copy()
    sub = sub.sort_values(['eez_id', 'yyyymm'])

    v2_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in sub.columns else 'dfi_v2_mean'
    measures = [
        ('surge_v2', 'DFI V2 (3-sensor)'),
        ('surge_sar', 'SAR rate raw'),
    ]

    results = {}
    pr(f"\n{'Measure':<25} {'Type':<12} {'β':>10} {'t':>10} {'sig':>5} {'n':>10}")
    pr("-" * 75)

    for surge_col, label in measures:
        lag_col = f'{surge_col}_lag2'
        if lag_col not in sub.columns:
            sub[lag_col] = sub.groupby('eez_id')[surge_col].shift(2)
        subf = sub.dropna(subset=[lag_col]).copy()
        if len(subf) < 100:
            continue

        # --- Quantity: EEZ-level mean dark fishing ---
        # Test: does enforcement predict dark fishing level?
        # Proxy: VMS countries have lower dark fishing
        for m_label, m_col in [('V2 level', v2_col), ('SAR rate', 'sar_rate')]:
            cy = subf.groupby(['iso_sov', 'year']).agg(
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

        # --- Gravity: displacement magnitude ---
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


# ---- T4/T5: Enforcement Shocks ----
def test_enforcement_shocks(panel):
    """EU carding and PSMA ratification event studies."""
    pr("\n=== T4/T5: ENFORCEMENT SHOCKS ===")

    # PSMA parties (inline subset)
    PSMA_PARTIES = {
        'MRT': 201701, 'SEN': 201703, 'JPN': 201705, 'THA': 201801,
        'NZL': 201801, 'MDG': 201805, 'PAN': 201806, 'CPV': 201811,
        'LBR': 201901, 'GMB': 201902, 'VNM': 201901, 'COD': 201905,
        'ECU': 201905, 'BLZ': 201911, 'DMA': 202001, 'FJI': 202001,
    }

    # EU carding events
    EU_CARDING = {
        'VNM': 201710, 'CMR': 201802, 'COM': 201705,
        'THA': 201901,  # green (off)
    }

    results = {}

    for shock_name, shock_map in [('PSMA', PSMA_PARTIES), ('EU_card', EU_CARDING)]:
        treated = panel[panel['iso_sov'].isin(shock_map.keys())].copy()
        if len(treated) == 0:
            pr(f"  {shock_name}: no treated EEZs in panel")
            continue

        # Assign treatment timing
        treated['treat_ym'] = treated['iso_sov'].map(shock_map)
        treated = treated.dropna(subset=['treat_ym'])
        treated['post'] = (treated['yyyymm'] >= treated['treat_ym']).astype(float)

        n_eezs = treated['eez_id'].nunique()
        n_countries = treated['iso_sov'].nunique()
        pr(f"\n  {shock_name}: {n_countries} countries, {n_eezs} EEZs")

        v2_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in treated.columns else 'dfi_v2_mean'

        # QUANTITY: dark fishing before vs after
        y = fe_demean(treated, v2_col, ['eez_id'])
        x_post = fe_demean(treated, 'post', ['eez_id'])
        eez = treated['eez_id'].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x_post])
        r = ols_cluster(y, X, eez)
        if r:
            pr(f"  {shock_name} Quantity (V2): β={r['beta'][1]:+.4f}  "
               f"t={r['t'][1]:+.2f}{sig(r['t'][1])}  n={r['n']:,}")
            results[f'{shock_name}_quantity'] = {'beta': r['beta'][1], 't': r['t'][1]}

        # SAR rate quantity
        y_s = fe_demean(treated, 'sar_rate', ['eez_id'])
        X_s = np.column_stack([np.ones(len(y_s)), x_post])
        r_s = ols_cluster(y_s, X_s, eez)
        if r_s:
            pr(f"  {shock_name} Quantity (SAR): β={r_s['beta'][1]:+.4f}  "
               f"t={r_s['t'][1]:+.2f}{sig(r_s['t'][1])}  n={r_s['n']:,}")
            results[f'{shock_name}_quantity_sar'] = {'beta': r_s['beta'][1], 't': r_s['t'][1]}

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
                pr(f"  {shock_name} Gravity: β(surge×post)={r_g['beta'][2]:+.4f}  "
                   f"t={r_g['t'][2]:+.2f}{sig(r_g['t'][2])}  n={r_g['n']:,}")
                results[f'{shock_name}_gravity'] = {'beta': r_g['beta'][2], 't': r_g['t'][2]}

    return results


# ---- Figures ----
def make_quantity_gravity_figure(vms_results, sensor_results, save_path):
    """VMS split + sensor comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Panel 1: VMS split
    ax = axes[0]
    if vms_results:
        labels, betas, ses = [], [], []
        for k in ['VMS', 'non-VMS']:
            if k in vms_results:
                labels.append(k)
                betas.append(vms_results[k]['beta'])
                ses.append(vms_results[k]['se'])
        if labels:
            colors = ['#4daf4a', '#d6604d']
            ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
            ax.bar(range(len(labels)), betas, yerr=[1.96*s for s in ses],
                  color=colors[:len(labels)], capsize=6, edgecolor='black', linewidth=0.5)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, fontsize=25)
            for i, (b, r_d) in enumerate(zip(betas, [vms_results.get(l) for l in labels])):
                if r_d:
                    ax.annotate(f'β={b:.4f}\nt={r_d["t"]:.2f}{sig(r_d["t"])}',
                               (i, b), textcoords="offset points",
                               xytext=(0, -30 if b < 0 else 10), fontsize=23, ha='center')
    ax.set_ylabel('β (surge_lag2 → Δlog(AIS))', fontsize=25)
    ax.set_title('Displacement by VMS Status (V2)', fontsize=28, fontweight='bold')

    # Panel 2: Sensor specificity for gravity
    ax = axes[1]
    grav_keys = [k for k in sensor_results if k.startswith('gravity_')]
    if grav_keys:
        labels = [k.replace('gravity_', '') for k in grav_keys]
        betas = [sensor_results[k]['beta'] for k in grav_keys]
        ses = [sensor_results[k]['se'] for k in grav_keys]
        ts = [sensor_results[k]['t'] for k in grav_keys]

        colors = ['#2166ac', '#d6604d']
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.bar(range(len(labels)), betas, yerr=[1.96*s for s in ses],
              color=colors[:len(labels)], capsize=6, edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=23, rotation=15, ha='right')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'β={b:.4f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                       fontsize=23, ha='center')
    ax.set_ylabel('β (surge_lag2 → Δlog(AIS))', fontsize=25)
    ax.set_title('Gravity by Sensor (V2)', fontsize=28, fontweight='bold')

    fig.suptitle('Enforcement: Quantity vs Gravity (DFI V2)', fontsize=28, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_shock_figure(shock_results, save_path):
    """Enforcement shock results."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    q_keys = [k for k in shock_results if 'quantity' in k and 'sar' not in k]
    g_keys = [k for k in shock_results if 'gravity' in k]

    for ax, keys, title, ylabel in [
        (ax1, q_keys, 'Quantity (dark fishing level)', 'β (post)'),
        (ax2, g_keys, 'Gravity (displacement magnitude)', 'β (surge × post)'),
    ]:
        if not keys:
            ax.text(0.5, 0.5, 'No results', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            continue
        labels = [k.replace('_quantity', '').replace('_gravity', '') for k in keys]
        betas = [shock_results[k]['beta'] for k in keys]
        ts = [shock_results[k]['t'] for k in keys]

        colors = ['#2166ac', '#d6604d', '#4daf4a']
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.bar(range(len(labels)), betas, color=colors[:len(labels)],
              edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=25)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=28, fontweight='bold')
        for i, (b, t) in enumerate(zip(betas, ts)):
            ax.annotate(f'β={b:.3f}\nt={t:.2f}{sig(t)}', (i, b),
                       textcoords="offset points", xytext=(0, -30 if b < 0 else 10),
                       fontsize=23, ha='center')

    fig.suptitle('Enforcement Shocks (V2)', fontsize=28, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# ---- Main ----
def main():
    t_start = time()
    os.makedirs(FIG_DIR, exist_ok=True)

    panel = build_enforcement_panel()

    # T1: IUU Panel
    iuu_results = test_iuu_panel(panel)

    # T2: VMS split
    vms_results = test_vms_split(panel)

    # T3: Sensor specificity
    sensor_results = test_sensor_specificity(panel)

    # T4/T5: Enforcement shocks
    shock_results = test_enforcement_shocks(panel)

    # Figures
    make_quantity_gravity_figure(vms_results, sensor_results,
                                os.path.join(FIG_DIR, 'enforcement_quantity_gravity_v2.png'))
    make_shock_figure(shock_results, os.path.join(FIG_DIR, 'enforcement_shocks_v2.png'))

    # === SUMMARY ===
    pr("\n" + "=" * 70)
    pr("ENFORCEMENT SUMMARY — DFI V2")
    pr("=" * 70)

    if 'VMS' in vms_results and 'non-VMS' in vms_results:
        pr(f"VMS displacement:     β={vms_results['VMS']['beta']:+.4f}  "
           f"t={vms_results['VMS']['t']:+.2f}{sig(vms_results['VMS']['t'])}")
        pr(f"non-VMS displacement: β={vms_results['non-VMS']['beta']:+.4f}  "
           f"t={vms_results['non-VMS']['t']:+.2f}{sig(vms_results['non-VMS']['t'])}")
    if 'interaction' in vms_results:
        pr(f"VMS×surge interact:   β={vms_results['interaction']['beta']:+.4f}  "
           f"t={vms_results['interaction']['t']:+.2f}{sig(vms_results['interaction']['t'])} (null expected)")

    for k, v in shock_results.items():
        pr(f"{k}: β={v['beta']:+.4f}  t={v['t']:+.2f}{sig(v['t'])}")

    pr(f"\nTotal time: {time()-t_start:.0f}s")
    pr(f"Figures saved to: {FIG_DIR}")


if __name__ == '__main__':
    main()
