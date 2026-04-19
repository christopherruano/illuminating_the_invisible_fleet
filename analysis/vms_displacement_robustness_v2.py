#!/usr/bin/env python3
"""
VMS displacement robustness V2: adds leads (k=-2,-1) to IRF spec.

Mirrors the main paper's full distributed-lag spec:
    Δ log(VMS_hrs)_{i,t} = Σ_k β_k × surge_{i,t-k} + α_i + ε_{i,t}
    k = -2, -1, 0, 1, 2, 3  (leads and lags jointly estimated)

Positive leads (pre-trends) would indicate reverse causality;
the (+,+,+,−,−,−) pattern in the paper rules that out.
VMS validation should show same sign pattern if displacement is real.

Inputs:
  - dfi_v2_eez_month.parquet (275 EEZs, 108 months)
  - vms/vms_eez_month.parquet (10 countries, 145 EEZs)
  - ais_eez_month.parquet (for side-by-side comparison)

Output:
  - analysis/output/vms_displacement_robustness_v2.parquet
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def pr(*a, **kw): print(*a, **kw, flush=True)


# ── OLS helpers (from enforcement.py) ──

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
            'r2': 1 - sse / sst if sst > 0 else 0}


def fe_demean(df, col, fe_cols):
    """Demean a column by fixed effects (within transformation)."""
    vals = df[col].values.astype(float).copy()
    for fe in fe_cols:
        groups = df[fe].values
        for g in np.unique(groups):
            mask = groups == g
            vals[mask] -= np.nanmean(vals[mask])
    return vals


def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# ── Build panel ──

def build_panel():
    """Build merged DFI + VMS + AIS panel."""
    pr("Loading data...")

    # DFI v2 panel
    dfi = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    dfi['yyyymm'] = dfi['year'] * 100 + dfi['month']

    # EEZ metadata
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov', 'eez_name'])
    eez_lk = eez_lk.drop_duplicates('eez_id')
    dfi = dfi.merge(eez_lk, on='eez_id', how='left')

    # Dark detection counts (for SAR surge)
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    dfi = dfi.merge(dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing', 'sar_coverage']],
                    on=['eez_id', 'yyyymm'], how='left')
    dfi['sar_rate'] = dfi['sar_detect_dark_fishing'] / dfi['sar_coverage'].replace(0, np.nan)

    # VMS data — aggregate across source countries to EEZ-month
    vms = pd.read_parquet(os.path.join(ROOT, 'vms', 'vms_eez_month.parquet'))
    vms['eez_id'] = vms['eez_id'].astype(float)  # match DFI panel dtype
    vms_agg = vms.groupby(['eez_id', 'year', 'month'], as_index=False).agg({
        'vms_fishing_hours': 'sum',
        'vms_vessel_days': 'sum',
        'n_cells_active': 'sum',
    })
    vms_agg['yyyymm'] = vms_agg['year'].astype(int) * 100 + vms_agg['month'].astype(int)

    # AIS data (for side-by-side)
    ais_path = os.path.join(ROOT, 'ais_eez_month.parquet')
    pr(f"  AIS file: {ais_path}")
    pr(f"  AIS file exists: {os.path.exists(ais_path)}")
    ais = pd.read_parquet(ais_path)
    pr(f"  AIS loaded: {len(ais)} rows, columns: {list(ais.columns)}")
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)

    # Merge
    panel = dfi.merge(vms_agg[['eez_id', 'yyyymm', 'vms_fishing_hours', 'vms_vessel_days',
                                'n_cells_active']],
                      on=['eez_id', 'yyyymm'], how='inner')
    panel = panel.merge(ais[['eez_id', 'yyyymm', 'ais_fishing_hours', 'ais_n_vessels']],
                        on=['eez_id', 'yyyymm'], how='left')
    panel.sort_values(['eez_id', 'yyyymm'], inplace=True)

    # Log transforms
    panel['log_vms'] = np.log1p(panel['vms_fishing_hours'].fillna(0))
    panel['log_vms_vd'] = np.log1p(panel['vms_vessel_days'].fillna(0))
    panel['log_ais'] = np.log1p(panel['ais_fishing_hours'].fillna(0))

    # First differences
    panel['d_log_vms'] = panel.groupby('eez_id')['log_vms'].diff()
    panel['d_log_vms_vd'] = panel.groupby('eez_id')['log_vms_vd'].diff()
    panel['d_log_ais'] = panel.groupby('eez_id')['log_ais'].diff()

    # Surge definitions (per-EEZ median)
    v2_col = 'dfi_v2_fixed_mean' if 'dfi_v2_fixed_mean' in panel.columns else 'dfi_v2_mean'
    for dark_col, surge_name in [(v2_col, 'surge_v2'), ('sar_rate', 'surge_sar')]:
        med = panel.groupby('eez_id')[dark_col].transform('median')
        panel[surge_name] = (panel[dark_col] > med).astype(float)
        panel[surge_name] = panel[surge_name].where(panel[dark_col].notna(), np.nan)

    # Lagged surges (0 through 3)
    for lag in range(4):
        panel[f'surge_v2_lag{lag}'] = panel.groupby('eez_id')['surge_v2'].shift(lag)
        panel[f'surge_sar_lag{lag}'] = panel.groupby('eez_id')['surge_sar'].shift(lag)

    # Lead surges (for pre-trend test, mirroring main displacement spec)
    for lead in [1, 2]:
        panel[f'surge_v2_lead{lead}'] = panel.groupby('eez_id')['surge_v2'].shift(-lead)
        panel[f'surge_sar_lead{lead}'] = panel.groupby('eez_id')['surge_sar'].shift(-lead)

    # Drop rows with zero VMS (unobserved, not true zero)
    panel = panel[panel['vms_fishing_hours'] > 0].copy()

    # Flag well-observed EEZs (≥24 months, ≥100 hrs/mo mean)
    eez_stats = panel.groupby('eez_id').agg(
        n_months=('yyyymm', 'count'),
        mean_vms=('vms_fishing_hours', 'mean'))
    well_observed = set(eez_stats[
        (eez_stats['n_months'] >= 24) & (eez_stats['mean_vms'] >= 100)].index)
    panel['well_observed'] = panel['eez_id'].isin(well_observed)

    n_eez = panel['eez_id'].nunique()
    n_well = len(well_observed)
    n_country = panel['iso_sov'].nunique() if 'iso_sov' in panel.columns else 0
    pr(f"Panel built: {len(panel)} obs, {n_eez} EEZs, {n_country} countries")
    pr(f"  Well-observed EEZs (>=24mo, >=100 hrs/mo): {n_well}")
    pr(f"  VMS range: {panel['vms_fishing_hours'].min():.0f} – "
       f"{panel['vms_fishing_hours'].max():.0f} hrs")

    return panel


# ── Tests ──

def test_main_displacement(panel):
    """Test 1: VMS displacement — full and well-observed samples."""
    pr("\n" + "=" * 70)
    pr("TEST 1: VMS DISPLACEMENT (mirrors AIS displacement spec)")
    pr("=" * 70)

    results = []
    for sample_label, sample_mask in [
        ('Full sample', panel.index),
        ('Well-observed', panel[panel['well_observed']].index),
    ]:
        sub_base = panel.loc[sample_mask].copy()
        for outcome_col, outcome_label in [
            ('d_log_vms', 'Δ log(VMS hrs)'),
            ('d_log_vms_vd', 'Δ log(VMS vessel-days)'),
            ('d_log_ais', 'Δ log(AIS hrs) [comparison]'),
        ]:
            for surge_col, surge_label in [
                ('surge_v2_lag2', 'DFI V2 lag 2'),
                ('surge_sar_lag2', 'SAR lag 2'),
            ]:
                sub = sub_base.dropna(subset=[outcome_col, surge_col]).copy()
                if len(sub) < 20:
                    continue

                y = fe_demean(sub, outcome_col, ['eez_id'])
                x = fe_demean(sub, surge_col, ['eez_id'])

                r = ols_cluster(y, x.reshape(-1, 1),
                                sub['eez_id'].values.astype(float))
                if r is None:
                    continue

                results.append({
                    'sample': sample_label,
                    'outcome': outcome_label,
                    'surge': surge_label,
                    'beta': r['beta'][0],
                    'se': r['se'][0],
                    't': r['t'][0],
                    'n': r['n'],
                    'n_eez': r['G'],
                    'r2': r['r2'],
                })

    rdf = pd.DataFrame(results)
    for sample in ['Full sample', 'Well-observed']:
        sdf = rdf[rdf['sample'] == sample]
        n_eez = sdf['n_eez'].max() if len(sdf) > 0 else 0
        pr(f"\n  --- {sample} ({n_eez:.0f} EEZs) ---")
        pr(f"  {'Outcome':<28} {'Surge':<16} {'β':>8} {'SE':>8} {'t':>7} "
           f"{'N':>6}")
        pr("  " + "-" * 72)
        for _, r in sdf.iterrows():
            s = sig(r['t'])
            pr(f"  {r['outcome']:<28} {r['surge']:<16} "
               f"{r['beta']:>7.4f}{s:<3} ({r['se']:.4f}) {r['t']:>6.2f} "
               f"{r['n']:>6.0f}")

    return rdf


def test_lag_structure(panel):
    """Test 2: Lag sweep (0 through 3) for VMS and AIS side by side."""
    pr("\n" + "=" * 70)
    pr("TEST 2: LAG STRUCTURE (VMS vs AIS)")
    pr("=" * 70)

    results = []
    for lag in range(4):
        surge_col = f'surge_v2_lag{lag}'
        for outcome_col, label in [('d_log_vms', 'VMS'), ('d_log_ais', 'AIS')]:
            sub = panel.dropna(subset=[outcome_col, surge_col]).copy()
            if len(sub) < 20:
                continue
            y = fe_demean(sub, outcome_col, ['eez_id'])
            x = fe_demean(sub, surge_col, ['eez_id'])
            r = ols_cluster(y, x.reshape(-1, 1), sub['eez_id'].values.astype(float))
            if r is None:
                continue
            results.append({
                'outcome': label, 'lag': lag,
                'beta': r['beta'][0], 'se': r['se'][0],
                't': r['t'][0], 'n': r['n'], 'n_eez': r['G'],
            })

    rdf = pd.DataFrame(results)
    pr(f"\n  {'Outcome':<6} {'Lag':>3} {'β':>8} {'SE':>8} {'t':>7} {'N':>6} {'EEZs':>5}")
    pr("  " + "-" * 48)
    for _, r in rdf.iterrows():
        s = sig(r['t'])
        pr(f"  {r['outcome']:<6} {r['lag']:>3} {r['beta']:>7.4f}{s:<3} "
           f"({r['se']:.4f}) {r['t']:>6.2f} {r['n']:>6.0f} {r['n_eez']:>5.0f}")

    return rdf


def test_distributed_lag(panel):
    """Test 3: Distributed lag IRF with leads and lags — mirrors main paper spec exactly.

    Full horizon: Lead2, Lead1, Contemp (Lag0), Lag1, Lag2, Lag3
    This absorbs the pre-surge concentration phase so lags 0-1 show
    the correct sign.
    """
    pr("\n" + "=" * 70)
    pr("TEST 3: DISTRIBUTED LAG IRF WITH LEADS (VMS vs AIS)")
    pr("  Spec: k=(-2,-1,0,1,2,3) jointly, mirrors main paper")
    pr("=" * 70)

    # Horizon column names and display labels (lead2, lead1, contemp, lag1, lag2, lag3)
    horizon_cols = ['surge_v2_lead2', 'surge_v2_lead1',
                    'surge_v2_lag0', 'surge_v2_lag1',
                    'surge_v2_lag2', 'surge_v2_lag3']
    horizon_labels = ['Lead 2', 'Lead 1', 'Surge', 'Lag 1', 'Lag 2', 'Lag 3']

    results = []

    # ── Full sample ──
    pr("\n  --- Full sample ---")
    for outcome_col, label in [('d_log_vms', 'VMS'), ('d_log_ais', 'AIS')]:
        sub = panel.dropna(subset=[outcome_col] + horizon_cols).copy()
        if len(sub) < 20:
            pr(f"  {label}: insufficient data ({len(sub)} obs)")
            continue

        y = fe_demean(sub, outcome_col, ['eez_id'])
        xs = np.column_stack([fe_demean(sub, c, ['eez_id']) for c in horizon_cols])

        r = ols_cluster(y, xs, sub['eez_id'].values.astype(float))
        if r is None:
            pr(f"  {label}: OLS failed")
            continue

        pr(f"\n  {label} (n={r['n']}, EEZs={r['G']})")
        pr(f"  {'Horizon':<10} {'β':>8} {'SE':>8} {'t':>7}")
        pr("  " + "-" * 38)
        for i, hlabel in enumerate(horizon_labels):
            s = sig(r['t'][i])
            pr(f"  {hlabel:<10} {r['beta'][i]:>7.4f}{s:<3} "
               f"({r['se'][i]:.4f}) {r['t'][i]:>6.2f}")
            results.append({
                'sample': 'Full sample',
                'outcome': label,
                'horizon': hlabel,
                'horizon_k': i - 2,  # k=-2,-1,0,1,2,3
                'beta': r['beta'][i],
                'se': r['se'][i],
                't': r['t'][i],
                'n': r['n'],
                'n_eez': r['G'],
            })

        cum = sum(r['beta'][i] for i, hl in enumerate(horizon_labels) if 'Lag' in hl or hl == 'Surge')
        pr(f"  Cumulative IRF (Surge+Lags): {cum:+.4f}")

    # ── Well-observed sample ──
    pr("\n  --- Well-observed sample (>=24mo, >=100 hrs/mo) ---")
    panel_wo = panel[panel['well_observed']].copy()
    for outcome_col, label in [('d_log_vms', 'VMS'), ('d_log_ais', 'AIS')]:
        sub = panel_wo.dropna(subset=[outcome_col] + horizon_cols).copy()
        if len(sub) < 20:
            pr(f"  {label}: insufficient data ({len(sub)} obs)")
            continue

        y = fe_demean(sub, outcome_col, ['eez_id'])
        xs = np.column_stack([fe_demean(sub, c, ['eez_id']) for c in horizon_cols])

        r = ols_cluster(y, xs, sub['eez_id'].values.astype(float))
        if r is None:
            pr(f"  {label}: OLS failed")
            continue

        pr(f"\n  {label} well-observed (n={r['n']}, EEZs={r['G']})")
        pr(f"  {'Horizon':<10} {'β':>8} {'SE':>8} {'t':>7}")
        pr("  " + "-" * 38)
        for i, hlabel in enumerate(horizon_labels):
            s = sig(r['t'][i])
            pr(f"  {hlabel:<10} {r['beta'][i]:>7.4f}{s:<3} "
               f"({r['se'][i]:.4f}) {r['t'][i]:>6.2f}")
            results.append({
                'sample': 'Well-observed',
                'outcome': label,
                'horizon': hlabel,
                'horizon_k': i - 2,
                'beta': r['beta'][i],
                'se': r['se'][i],
                't': r['t'][i],
                'n': r['n'],
                'n_eez': r['G'],
            })

        cum = sum(r['beta'][i] for i, hl in enumerate(horizon_labels) if 'Lag' in hl or hl == 'Surge')
        pr(f"  Cumulative IRF (Surge+Lags): {cum:+.4f}")

    rdf = pd.DataFrame(results)
    return rdf


def test_per_country(panel):
    """Test 4: Per-country VMS displacement at lag 2."""
    pr("\n" + "=" * 70)
    pr("TEST 4: PER-COUNTRY VMS DISPLACEMENT")
    pr("=" * 70)

    results = []
    for iso in sorted(panel['iso_sov'].dropna().unique()):
        sub = panel[panel['iso_sov'] == iso].dropna(
            subset=['d_log_vms', 'surge_v2_lag2']).copy()
        n_eez = sub['eez_id'].nunique()
        if len(sub) < 20 or n_eez < 1:
            continue

        y = fe_demean(sub, 'd_log_vms', ['eez_id'])
        x = fe_demean(sub, 'surge_v2_lag2', ['eez_id'])

        # Use HC1 if only 1 EEZ (can't cluster)
        if n_eez > 1:
            r = ols_cluster(y, x.reshape(-1, 1), sub['eez_id'].values.astype(float))
        else:
            from scipy.stats import t as tdist
            r_hc = np.corrcoef(y, x)[0, 1] if len(y) > 2 else 0
            # Simple OLS
            X = np.column_stack([x])
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            e = y - X @ beta
            n = len(y)
            se = np.sqrt(np.sum(e**2) / (n - 1)) / np.sqrt(np.sum(x**2))
            t_val = beta[0] / se if se > 0 else 0
            r = {'beta': beta, 'se': np.array([se]), 't': np.array([t_val]),
                 'n': n, 'G': 1}

        if r is None:
            continue
        results.append({
            'iso': iso, 'beta': r['beta'][0], 'se': r['se'][0],
            't': r['t'][0], 'n': r['n'], 'n_eez': r['G'],
        })

    rdf = pd.DataFrame(results)
    rdf.sort_values('t', inplace=True)

    pr(f"\n  {'Country':<5} {'β':>8} {'SE':>8} {'t':>7} {'N':>6} {'EEZs':>5}")
    pr("  " + "-" * 42)
    for _, r in rdf.iterrows():
        s = sig(r['t'])
        pr(f"  {r['iso']:<5} {r['beta']:>7.4f}{s:<3} ({r['se']:.4f}) "
           f"{r['t']:>6.2f} {r['n']:>6.0f} {r['n_eez']:>5.0f}")

    n_neg = (rdf['beta'] < 0).sum()
    n_sig = (rdf['t'] < -1.96).sum()
    pr(f"\n  {n_neg}/{len(rdf)} countries show negative β (displacement)")
    pr(f"  {n_sig}/{len(rdf)} individually significant at 5%")

    return rdf


def test_permutation(panel, n_perm=500):
    """Test 5: Permutation test — is VMS displacement distinguishable from noise?"""
    pr("\n" + "=" * 70)
    pr(f"TEST 5: PERMUTATION TEST (n={n_perm})")
    pr("=" * 70)

    sub = panel.dropna(subset=['d_log_vms', 'surge_v2_lag2']).copy()
    y = fe_demean(sub, 'd_log_vms', ['eez_id'])
    x = fe_demean(sub, 'surge_v2_lag2', ['eez_id'])

    # Observed t
    r = ols_cluster(y, x.reshape(-1, 1), sub['eez_id'].values.astype(float))
    if r is None:
        pr("  Could not compute observed statistic")
        return None
    obs_t = r['t'][0]
    pr(f"  Observed t = {obs_t:.3f}")

    # Permute surge WITHIN each EEZ (preserves temporal structure)
    rng = np.random.default_rng(42)
    null_ts = []
    eez_ids = sub['eez_id'].values
    unique_eezs = np.unique(eez_ids)

    for i in range(n_perm):
        x_perm = x.copy()
        for eez in unique_eezs:
            idx = np.where(eez_ids == eez)[0]
            vals = x_perm[idx].copy()
            rng.shuffle(vals)
            x_perm[idx] = vals

        r_perm = ols_cluster(y, x_perm.reshape(-1, 1), eez_ids.astype(float))
        if r_perm is not None:
            null_ts.append(r_perm['t'][0])

    null_ts = np.array(null_ts)
    p_perm = np.mean(null_ts <= obs_t)  # one-sided (displacement is negative)

    pr(f"  Null distribution: mean={null_ts.mean():.3f}, "
       f"SD={null_ts.std():.3f}")
    pr(f"  Observed t = {obs_t:.3f} → permutation p = {p_perm:.4f}")
    pr(f"  Z-score vs null: {(obs_t - null_ts.mean()) / null_ts.std():.2f} SD")

    results = {'dfi_v2': {'obs_t': obs_t, 'p_perm': p_perm,
                          'null_mean': null_ts.mean(), 'null_sd': null_ts.std()}}

    # Also run for SAR-only surge (since that's the significant result)
    sub_sar = panel.dropna(subset=['d_log_vms', 'surge_sar_lag2']).copy()
    y_sar = fe_demean(sub_sar, 'd_log_vms', ['eez_id'])
    x_sar = fe_demean(sub_sar, 'surge_sar_lag2', ['eez_id'])
    r_sar = ols_cluster(y_sar, x_sar.reshape(-1, 1),
                         sub_sar['eez_id'].values.astype(float))
    if r_sar is not None:
        obs_t_sar = r_sar['t'][0]
        pr(f"\n  SAR-only observed t = {obs_t_sar:.3f}")

        eez_ids_sar = sub_sar['eez_id'].values
        unique_eezs_sar = np.unique(eez_ids_sar)
        null_ts_sar = []
        rng2 = np.random.default_rng(123)
        for i in range(n_perm):
            xp = x_sar.copy()
            for eez in unique_eezs_sar:
                idx = np.where(eez_ids_sar == eez)[0]
                vals = xp[idx].copy()
                rng2.shuffle(vals)
                xp[idx] = vals
            rp = ols_cluster(y_sar, xp.reshape(-1, 1), eez_ids_sar.astype(float))
            if rp is not None:
                null_ts_sar.append(rp['t'][0])

        null_ts_sar = np.array(null_ts_sar)
        p_sar = np.mean(null_ts_sar <= obs_t_sar)
        pr(f"  SAR null: mean={null_ts_sar.mean():.3f}, SD={null_ts_sar.std():.3f}")
        pr(f"  SAR observed t = {obs_t_sar:.3f} → permutation p = {p_sar:.4f}")
        pr(f"  Z-score vs null: {(obs_t_sar - null_ts_sar.mean()) / null_ts_sar.std():.2f} SD")
        results['sar'] = {'obs_t': obs_t_sar, 'p_perm': p_sar,
                          'null_mean': null_ts_sar.mean(), 'null_sd': null_ts_sar.std()}

    return results


# ── Main ──

def main():
    pr("=" * 70)
    pr("VMS DISPLACEMENT ROBUSTNESS CHECK V2 (with leads)")
    pr("Does mandatory VMS effort decline after dark fishing surges?")
    pr("Full IRF: Lead2, Lead1, Surge, Lag1, Lag2, Lag3")
    pr("(Rules out AIS transponder avoidance as alternative explanation)")
    pr("=" * 70)

    panel = build_panel()

    # Summary stats
    pr(f"\n  VMS countries: {sorted(panel['iso_sov'].dropna().unique())}")
    pr(f"  VMS EEZs: {panel['eez_id'].nunique()}")
    pr(f"  Well-observed EEZs: {panel['well_observed'].sum() // panel.groupby('eez_id').size().mean():.0f} approx")
    pr(f"  Observations: {len(panel)}")
    pr(f"  Time range: {panel['yyyymm'].min()} – {panel['yyyymm'].max()}")

    # Run all tests
    t1 = test_main_displacement(panel)
    t2 = test_lag_structure(panel)
    t3 = test_distributed_lag(panel)
    t4 = test_per_country(panel)
    t5 = test_permutation(panel)

    # ── Summary ──
    pr("\n" + "=" * 70)
    pr("SUMMARY")
    pr("=" * 70)

    # Extract key numbers — well-observed sample is primary
    vms_wo = t1[(t1['sample'] == 'Well-observed') &
                 (t1['outcome'] == 'Δ log(VMS hrs)') &
                 (t1['surge'] == 'DFI V2 lag 2')]
    ais_wo = t1[(t1['sample'] == 'Well-observed') &
                 (t1['outcome'] == 'Δ log(AIS hrs) [comparison]') &
                 (t1['surge'] == 'DFI V2 lag 2')]

    if len(vms_wo) > 0 and len(ais_wo) > 0:
        vr = vms_wo.iloc[0]
        ar = ais_wo.iloc[0]
        pr(f"\n  === HEADLINE (Well-observed EEZs, DFI V2) ===")
        pr(f"  VMS displacement: β={vr['beta']:.4f}, t={vr['t']:.2f}{sig(vr['t'])}")
        pr(f"  AIS displacement: β={ar['beta']:.4f}, t={ar['t']:.2f}{sig(ar['t'])}")
        pr(f"  ({vr['n_eez']:.0f} EEZs, {vr['n']:.0f} obs, same dark surge definition)")

        if vr['t'] < -1.96:
            pr(f"\n  CONCLUSION: VMS effort declines after DFI V2 dark surges.")
            pr(f"  Mandatory government-tracked transponders confirm displacement.")
            pr(f"  This RULES OUT AIS transponder avoidance as the explanation.")
            pr(f"  Displacement is real: fishermen leave, not just turn off tracking.")
        elif vr['t'] < -1.64:
            pr(f"\n  CONCLUSION: VMS displacement is marginally significant (10% level).")
            pr(f"  Directionally consistent with AIS displacement but lower power.")
        else:
            pr(f"\n  CONCLUSION: VMS displacement is not significant in this sample.")

    if t5 is not None and 'dfi_v2' in t5:
        d = t5['dfi_v2']
        pr(f"\n  DFI V2 permutation p = {d['p_perm']:.4f}")
        if 'sar' in t5:
            s = t5['sar']
            pr(f"  SAR permutation p = {s['p_perm']:.4f} "
               f"({(s['obs_t'] - s['null_mean']) / s['null_sd']:.1f} SD from null)")

    # SAR-specific headline
    vms_sar = t1[(t1['outcome'] == 'Δ log(VMS hrs)') &
                  (t1['surge'] == 'SAR lag 2')]
    ais_sar = t1[(t1['outcome'] == 'Δ log(AIS hrs) [comparison]') &
                  (t1['surge'] == 'SAR lag 2')]
    if len(vms_sar) > 0 and len(ais_sar) > 0:
        vs = vms_sar.iloc[0]
        asr = ais_sar.iloc[0]
        pr(f"\n  === SAR-ONLY (cleanest dark fishing signal) ===")
        pr(f"  VMS displacement: β={vs['beta']:.4f}, t={vs['t']:.2f}{sig(vs['t'])}")
        pr(f"  AIS displacement: β={asr['beta']:.4f}, t={asr['t']:.2f}{sig(asr['t'])}")
        if vs['t'] < -1.96:
            pr(f"\n  MANDATORY VMS CONFIRMS DISPLACEMENT.")
            pr(f"  Fishermen with government-tracked transponders ALSO leave")
            pr(f"  after dark fishing surges. This rules out AIS avoidance.")

    # IRF summary table
    pr("\n  === IRF SUMMARY TABLE (Test 3) ===")
    if len(t3) > 0:
        for sample in ['Full sample', 'Well-observed']:
            pr(f"\n  Sample: {sample}")
            sdf = t3[t3['sample'] == sample]
            pr(f"  {'Outcome':<6} {'Horizon':<10} {'β':>8} {'SE':>8} {'t':>7} {'N':>6} {'EEZs':>5}")
            pr("  " + "-" * 52)
            for _, row in sdf.iterrows():
                s = sig(row['t'])
                pr(f"  {row['outcome']:<6} {row['horizon']:<10} "
                   f"{row['beta']:>7.4f}{s:<3} ({row['se']:.4f}) "
                   f"{row['t']:>6.2f} {row['n']:>6.0f} {row['n_eez']:>5.0f}")

    # Save all results
    out_path = os.path.join(ROOT, 'analysis', 'output', 'vms_displacement_robustness_v2.parquet')
    t1.to_parquet(out_path, index=False)
    pr(f"\n  Saved: {out_path}")

    # Also save the IRF results
    if len(t3) > 0:
        irf_path = os.path.join(ROOT, 'analysis', 'output', 'vms_irf_v2.parquet')
        t3.to_parquet(irf_path, index=False)
        pr(f"  Saved IRF: {irf_path}")

    return {'main': t1, 'lags': t2, 'irf': t3, 'country': t4}


if __name__ == '__main__':
    main()
