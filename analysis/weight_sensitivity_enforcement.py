#!/usr/bin/env python3
"""
Weight sensitivity sweep — ENFORCEMENT (Section 6).

Recomputes DFI from per-sensor z-score means at EEZ-month level,
then re-runs enforcement regressions with DFI as the dark fishing measure.

Tests swept:
  1. VMS Quantity: mean DFI by VMS status
  2. VMS Gravity: displacement conditional on DFI surge, by VMS status + interaction
  3. PSMA Quantity: DFI ~ post + eez_FE
  4. PSMA Gravity: d_log_ais ~ surge_lag2 + surge×post + eez_FE
  5. EU Carding: same spec as PSMA
"""
import numpy as np
import pandas as pd
import os, sys
from time import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

SCHEMES = [
    ('50/30/20', 0.5, 0.3, 0.2),
    ('60/20/20', 0.6, 0.2, 0.2),
    ('70/15/15', 0.7, 0.15, 0.15),
    ('80/10/10', 0.8, 0.1, 0.1),
]

VMS_ISOS = {"IDN", "PER", "CHL", "ECU", "PAN", "CRI", "BLZ", "BRA", "NOR", "PNG"}

PSMA_PARTIES = {
    'MRT': 201701, 'SEN': 201703, 'JPN': 201705, 'THA': 201801,
    'NZL': 201801, 'MDG': 201805, 'PAN': 201806, 'CPV': 201811,
    'LBR': 201901, 'GMB': 201902, 'VNM': 201901, 'COD': 201905,
    'ECU': 201905, 'BLZ': 201911, 'DMA': 202001, 'FJI': 202001,
}

EU_CARDING = {
    'VNM': 201710, 'CMR': 201802, 'COM': 201705, 'THA': 201901,
}


def ols_cluster(y, X, clusters):
    """OLS with Cameron-Miller cluster-robust SE."""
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
        score = Xv[mask].T @ e[mask]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': G}


def fe_demean(vals, groups):
    """Demean array by group."""
    out = vals.copy()
    for g in np.unique(groups[np.isfinite(groups)]):
        m = groups == g
        out[m] -= np.nanmean(out[m])
    return out


def reweight_dfi(v2, w_sar, w_viirs, w_s2):
    """Recompute DFI from per-sensor z-score means."""
    z_sar = v2['z_sar_mean'].values.astype(float)
    z_viirs = v2['z_viirs_mean'].values.astype(float)
    z_s2 = v2['z_s2_mean'].values.astype(float)

    ws = np.where(np.isfinite(z_sar), w_sar, 0.0)
    wv = np.where(np.isfinite(z_viirs), w_viirs, 0.0)
    w2 = np.where(np.isfinite(z_s2), w_s2, 0.0)
    wt = ws + wv + w2
    return np.where(
        wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
        np.nan
    )


def build_base_panel():
    """Load and merge V2 + AIS + EEZ metadata once."""
    pr("Loading data...")

    v2 = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    v2['yyyymm'] = v2['year'] * 100 + v2['month']

    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov', 'eez_name'])
    eez_lk = eez_lk.drop_duplicates('eez_id')
    v2 = v2.merge(eez_lk, on='eez_id', how='left')

    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)

    panel = v2.merge(ais[['eez_id', 'yyyymm', 'ais_fishing_hours']],
                     on=['eez_id', 'yyyymm'], how='left')
    panel.sort_values(['eez_id', 'yyyymm'], inplace=True)

    panel['log_ais'] = np.log1p(panel['ais_fishing_hours'].fillna(0))
    panel['d_log_ais'] = panel.groupby('eez_id')['log_ais'].diff()
    panel['has_vms'] = panel['iso_sov'].isin(VMS_ISOS)

    pr(f"Panel: {panel.shape}, {panel['eez_id'].nunique()} EEZs, "
       f"{panel['iso_sov'].nunique()} countries")
    return panel


def run_enforcement_sweep():
    """Run all enforcement tests for each weight scheme."""
    panel = build_base_panel()

    results = []

    for label, w_sar, w_viirs, w_s2 in SCHEMES:
        pr(f"\n{'='*60}")
        pr(f"WEIGHTS: {label}")
        pr(f"{'='*60}")

        # Reweight DFI
        panel['dfi_sweep'] = reweight_dfi(panel, w_sar, w_viirs, w_s2)

        # Surge: above per-EEZ median
        medians = panel.groupby('eez_id')['dfi_sweep'].transform('median')
        panel['surge'] = (panel['dfi_sweep'] > medians).astype(float)
        panel['surge'] = panel['surge'].where(panel['dfi_sweep'].notna(), np.nan)
        panel['surge_lag2'] = panel.groupby('eez_id')['surge'].shift(2)

        eez_arr = panel['eez_id'].values.astype(float)

        # ---- T2: VMS SPLIT ----
        pr("\n--- VMS Split ---")
        for vms_label, vms_mask in [('VMS', panel['has_vms']), ('non-VMS', ~panel['has_vms'])]:
            sub = panel[vms_mask].dropna(subset=['d_log_ais', 'surge_lag2']).copy()
            if len(sub) < 100:
                pr(f"  {vms_label}: too few obs ({len(sub)})")
                continue

            y = fe_demean(sub['d_log_ais'].values.astype(float), sub['eez_id'].values.astype(float))
            x = fe_demean(sub['surge_lag2'].values.astype(float), sub['eez_id'].values.astype(float))
            X = np.column_stack([np.ones(len(y)), x])
            r = ols_cluster(y, X, sub['eez_id'].values.astype(float))
            if r:
                pr(f"  {vms_label} gravity: β={r['beta'][1]:+.4f} t={r['t'][1]:+.2f}{sig(r['t'][1])} "
                   f"n={r['n']:,} G={r['G']}")
                results.append({
                    'weights': label, 'test': f'VMS_gravity_{vms_label}',
                    'beta': r['beta'][1], 't': r['t'][1], 'se': r['se'][1],
                    'n': r['n'], 'G': r['G'],
                })

            # Quantity: mean DFI
            mean_dfi = sub['dfi_sweep'].mean()
            pr(f"  {vms_label} quantity: mean DFI = {mean_dfi:.4f}")
            results.append({
                'weights': label, 'test': f'VMS_quantity_{vms_label}',
                'beta': mean_dfi, 't': np.nan, 'se': np.nan,
                'n': len(sub), 'G': sub['eez_id'].nunique(),
            })

        # VMS interaction
        sub = panel.dropna(subset=['d_log_ais', 'surge_lag2']).copy()
        sub['vms_f'] = sub['has_vms'].astype(float)
        sub['surge_x_vms'] = sub['surge_lag2'] * sub['vms_f']
        y = fe_demean(sub['d_log_ais'].values.astype(float), sub['eez_id'].values.astype(float))
        xs = fe_demean(sub['surge_lag2'].values.astype(float), sub['eez_id'].values.astype(float))
        xv = fe_demean(sub['surge_x_vms'].values.astype(float), sub['eez_id'].values.astype(float))
        X = np.column_stack([np.ones(len(y)), xs, xv])
        r = ols_cluster(y, X, sub['eez_id'].values.astype(float))
        if r:
            pr(f"  Interaction (surge×VMS): β={r['beta'][2]:+.4f} t={r['t'][2]:+.2f}{sig(r['t'][2])}")
            results.append({
                'weights': label, 'test': 'VMS_interaction',
                'beta': r['beta'][2], 't': r['t'][2], 'se': r['se'][2],
                'n': r['n'], 'G': r['G'],
            })

        # ---- T4/T5: ENFORCEMENT SHOCKS ----
        for shock_name, shock_map in [('PSMA', PSMA_PARTIES), ('EU_card', EU_CARDING)]:
            treated = panel[panel['iso_sov'].isin(shock_map.keys())].copy()
            if len(treated) == 0:
                continue

            treated['treat_ym'] = treated['iso_sov'].map(shock_map)
            treated = treated.dropna(subset=['treat_ym'])
            treated['post'] = (treated['yyyymm'] >= treated['treat_ym']).astype(float)

            n_eezs = treated['eez_id'].nunique()
            n_countries = treated['iso_sov'].nunique()
            pr(f"\n--- {shock_name}: {n_countries} countries, {n_eezs} EEZs ---")

            # QUANTITY: DFI ~ post + eez_FE
            y_q = fe_demean(treated['dfi_sweep'].values.astype(float),
                            treated['eez_id'].values.astype(float))
            x_post = fe_demean(treated['post'].values.astype(float),
                               treated['eez_id'].values.astype(float))
            X_q = np.column_stack([np.ones(len(y_q)), x_post])
            r_q = ols_cluster(y_q, X_q, treated['eez_id'].values.astype(float))
            if r_q:
                pr(f"  {shock_name} Quantity (DFI): β={r_q['beta'][1]:+.4f} "
                   f"t={r_q['t'][1]:+.2f}{sig(r_q['t'][1])} n={r_q['n']:,}")
                results.append({
                    'weights': label, 'test': f'{shock_name}_quantity',
                    'beta': r_q['beta'][1], 't': r_q['t'][1], 'se': r_q['se'][1],
                    'n': r_q['n'], 'G': r_q['G'],
                })

            # GRAVITY: d_log_ais ~ surge_lag2 + surge×post + eez_FE
            treated = treated.sort_values(['eez_id', 'yyyymm'])
            treated['surge_x_post'] = treated['surge_lag2'].fillna(0) * treated['post']
            grav_sub = treated.dropna(subset=['d_log_ais', 'surge_lag2']).copy()
            if len(grav_sub) > 50:
                y_g = fe_demean(grav_sub['d_log_ais'].values.astype(float),
                                grav_sub['eez_id'].values.astype(float))
                xs_g = fe_demean(grav_sub['surge_lag2'].values.astype(float),
                                 grav_sub['eez_id'].values.astype(float))
                xp_g = fe_demean(grav_sub['surge_x_post'].values.astype(float),
                                  grav_sub['eez_id'].values.astype(float))
                X_g = np.column_stack([np.ones(len(y_g)), xs_g, xp_g])
                r_g = ols_cluster(y_g, X_g, grav_sub['eez_id'].values.astype(float))
                if r_g:
                    pr(f"  {shock_name} Gravity (surge×post): β={r_g['beta'][2]:+.4f} "
                       f"t={r_g['t'][2]:+.2f}{sig(r_g['t'][2])} n={r_g['n']:,}")
                    results.append({
                        'weights': label, 'test': f'{shock_name}_gravity',
                        'beta': r_g['beta'][2], 't': r_g['t'][2], 'se': r_g['se'][2],
                        'n': r_g['n'], 'G': r_g['G'],
                    })

    return pd.DataFrame(results)


if __name__ == '__main__':
    t0 = time()
    df = run_enforcement_sweep()

    # ---- SUMMARY TABLE ----
    pr("\n" + "="*70)
    pr("ENFORCEMENT SWEEP SUMMARY (DFI as dark fishing measure)")
    pr("="*70)

    # VMS quantity
    pr("\n  VMS QUANTITY (mean DFI):")
    pr(f"  {'Weights':<12} {'VMS mean':>12} {'non-VMS mean':>14} {'Ratio':>10}")
    pr(f"  {'-'*12} {'-'*12} {'-'*14} {'-'*10}")
    for wt in [s[0] for s in SCHEMES]:
        vms = df[(df['weights'] == wt) & (df['test'] == 'VMS_quantity_VMS')]
        nvms = df[(df['weights'] == wt) & (df['test'] == 'VMS_quantity_non-VMS')]
        if len(vms) and len(nvms):
            v_val = vms['beta'].values[0]
            nv_val = nvms['beta'].values[0]
            ratio = v_val / nv_val if nv_val != 0 else np.nan
            pr(f"  {wt:<12} {v_val:>+12.4f} {nv_val:>+14.4f} {ratio:>10.3f}")

    # VMS gravity
    pr("\n  VMS GRAVITY (displacement | surge_lag2):")
    pr(f"  {'Weights':<12} {'VMS β':>10} {'t':>8} {'non-VMS β':>12} {'t':>8} {'Interact β':>12} {'t':>8}")
    pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*12} {'-'*8} {'-'*12} {'-'*8}")
    for wt in [s[0] for s in SCHEMES]:
        vms = df[(df['weights'] == wt) & (df['test'] == 'VMS_gravity_VMS')]
        nvms = df[(df['weights'] == wt) & (df['test'] == 'VMS_gravity_non-VMS')]
        inter = df[(df['weights'] == wt) & (df['test'] == 'VMS_interaction')]
        vb = vms['beta'].values[0] if len(vms) else np.nan
        vt = vms['t'].values[0] if len(vms) else np.nan
        nb = nvms['beta'].values[0] if len(nvms) else np.nan
        nt_ = nvms['t'].values[0] if len(nvms) else np.nan
        ib = inter['beta'].values[0] if len(inter) else np.nan
        it = inter['t'].values[0] if len(inter) else np.nan
        pr(f"  {wt:<12} {vb:>+10.4f} {vt:>+7.2f}{sig(vt):<1} "
           f"{nb:>+12.4f} {nt_:>+7.2f}{sig(nt_):<1} "
           f"{ib:>+12.4f} {it:>+7.2f}{sig(it):<1}")

    # Enforcement shocks
    for shock in ['PSMA', 'EU_card']:
        pr(f"\n  {shock} SHOCK:")
        pr(f"  {'Weights':<12} {'Quant β':>10} {'t':>8} {'Grav β':>10} {'t':>8}")
        pr(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*10} {'-'*8}")
        for wt in [s[0] for s in SCHEMES]:
            q = df[(df['weights'] == wt) & (df['test'] == f'{shock}_quantity')]
            g = df[(df['weights'] == wt) & (df['test'] == f'{shock}_gravity')]
            qb = q['beta'].values[0] if len(q) else np.nan
            qt = q['t'].values[0] if len(q) else np.nan
            gb = g['beta'].values[0] if len(g) else np.nan
            gt = g['t'].values[0] if len(g) else np.nan
            pr(f"  {wt:<12} {qb:>+10.4f} {qt:>+7.2f}{sig(qt):<1} "
               f"{gb:>+10.4f} {gt:>+7.2f}{sig(gt):<1}")

    # Save
    out_dir = os.path.join(ROOT, 'analysis', 'output')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'weight_sweep_enforcement.parquet')
    df.to_parquet(out_path, index=False)
    pr(f"\nSaved: {out_path} ({df.shape})")
    pr(f"Total time: {time()-t0:.0f}s")
