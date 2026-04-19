#!/usr/bin/env python3
"""
DFI V2 with strong-sensor requirement: reject VIIRS-only cells.

Wraps the original compute_v2_for_month() without modifying v2_core.py.
After computing the standard DFI V2, NaNs out cells where neither SAR
nor S2 contributed — i.e., cells where DFI V2 = z_viirs (pure VIIRS).

Rationale: offshore, 78% of cells are VIIRS-only, which dilutes the SAR
signal and causes the price channel to go null at ≥100km. VIIRS is the
weakest sensor (nighttime lights, no AIS matching metadata, includes
tracked vessels). Requiring at least one "strong" sensor ensures DFI V2
is always grounded in vessel-detection data.

Outputs (all separate from originals):
  - dfi_v2_strong_eez_month.parquet        (all-cells panel)
  - dfi_v2_strong_sensor_eez_month.parquet  (sensor decomposition)
  - dfi_v2_strong_offshore_eez_month.parquet (≥100km cells only)

Usage:
    python3 -m index_redux.v2_strong_sensor
"""
import numpy as np
import pandas as pd
import os
from time import time

from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def pr(*a, **kw):
    print(*a, **kw, flush=True)


def compute_v2_strong(df):
    """
    Compute DFI V2 then gate: require at least one strong sensor (SAR or S2).
    Pure-VIIRS cells get NaN for dfi_v2; all other fields unchanged.
    """
    v = compute_v2_for_month(df)
    has_strong = np.isfinite(v['z_sar']) | np.isfinite(v['z_s2'])
    v['dfi_v2'] = np.where(has_strong, v['dfi_v2'], np.nan)
    return v


# ═══════════════════════════════════════════════════════════════
# Panel builders (mirror v2_core.build_eez_month_panel logic)
# ═══════════════════════════════════════════════════════════════

def build_panel(index_dir, shore_filter=None, label="all-cells"):
    """
    Stream cell indices, compute V2 with strong-sensor gate, aggregate to EEZ-month.

    Parameters
    ----------
    index_dir : str — path to cell_indices_month/
    shore_filter : str or None — if set, filter to this shore_band value (e.g. '100km+')
    label : str — for logging
    """
    files = sorted(f for f in os.listdir(index_dir) if f.endswith('.parquet'))
    pr(f"Building {label} panel from {len(files)} months...")
    t0 = time()
    parts = []

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(index_dir, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].notna()].copy()
        if shore_filter:
            df = df[df['shore_band'] == shore_filter].copy()
        if len(df) == 0:
            continue

        v = compute_v2_strong(df)
        year = int(df['year'].iloc[0])
        month = int(df['month'].iloc[0])

        tmp = pd.DataFrame({
            'eez_id': df['eez_id'].values,
            'v2': v['dfi_v2'],
            'v1': df['dfi_combined'].values.astype(float),
            'sr': v['sar_rate_raw'],
            'zs': v['z_sar'],
            'zv': v['z_viirs'],
            'z2': v['z_s2'],
        })
        agg = tmp.groupby('eez_id', sort=False).agg(
            dfi_v2_mean=('v2', 'mean'),
            dfi_v1_mean=('v1', 'mean'),
            sar_rate_mean=('sr', 'mean'),
            z_sar_mean=('zs', 'mean'),
            z_viirs_mean=('zv', 'mean'),
            z_s2_mean=('z2', 'mean'),
            n_cells=('eez_id', 'size'),
        ).reset_index()
        agg['year'] = year
        agg['month'] = month
        agg['yyyymm'] = year * 100 + month
        parts.append(agg)
        del df, v, tmp, agg

        if (i + 1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    panel = pd.concat(parts, ignore_index=True)
    pr(f"  {label}: {panel.shape} ({panel['eez_id'].nunique()} EEZs, "
       f"{panel['yyyymm'].nunique()} months, {time()-t0:.0f}s)")
    return panel


# ═══════════════════════════════════════════════════════════════
# Robustness checks (lightweight — displacement + price channel)
# ═══════════════════════════════════════════════════════════════

def ols_cluster(y, X, clusters):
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


def demean_twfe(arrs, eez_ids, ym_ids, n_iter=5):
    """Alternating-demeaning projection for EEZ + year-month FE."""
    for _ in range(n_iter):
        for eid in np.unique(eez_ids):
            m = eez_ids == eid
            for a in arrs:
                a[m] -= a[m].mean()
        for ym in np.unique(ym_ids):
            m = ym_ids == ym
            for a in arrs:
                a[m] -= a[m].mean()


def run_displacement(panel, label):
    """EEZ-month displacement: ΔAIS ~ surge_lag2, TWFE."""
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'),
                          columns=['eez_id', 'year', 'month', 'ais_fishing_hours'])
    ais = ais.rename(columns={'ais_fishing_hours': 'ais_hours'})
    ais['eez_id'] = ais['eez_id'].astype(float)
    ais['yyyymm'] = ais['year'].astype(int) * 100 + ais['month'].astype(int)

    mg = panel.merge(ais[['eez_id', 'yyyymm', 'ais_hours']],
                     on=['eez_id', 'yyyymm'], how='inner')
    mg = mg.sort_values(['eez_id', 'yyyymm']).copy()
    mg['log_ais'] = np.log1p(mg['ais_hours'].clip(lower=0))
    mg['sar_rate_lag2'] = mg.groupby('eez_id')['sar_rate_mean'].shift(2)
    p50 = mg['sar_rate_mean'].quantile(0.5)
    mg['surge_lag2'] = (mg['sar_rate_lag2'] > p50).astype(float)
    mg['dlog_ais'] = mg.groupby('eez_id')['log_ais'].diff()
    mg = mg.dropna(subset=['dlog_ais', 'surge_lag2']).copy()

    y = mg['dlog_ais'].values.copy()
    x = mg['surge_lag2'].values.copy()
    eez = mg['eez_id'].values
    ym = mg['yyyymm'].values
    demean_twfe([y, x], eez, ym)

    r = ols_cluster(y, x.reshape(-1, 1), eez)
    if r:
        b, t_val = r['beta'][0], r['t'][0]
        pr(f"  {label}: β={b:+.4f}  t(cl)={t_val:+.2f}{sig(t_val)}  "
           f"n={r['n']:,}  G={r['G']}")
    return r


def run_price_channel(panel, label, dark_col='dfi_v2_mean'):
    """DD: log(Y) = β₁DWF + β₂Dark + β₃(DWF×Dark) + EEZ_FE + Year_FE, Tier 1."""
    v2_ann = panel[panel['year'].isin([2017, 2018, 2019])].copy()
    annual = v2_ann.groupby(['eez_id', 'year']).agg(
        dark_measure=(dark_col, 'mean'),
        n_cells=('n_cells', 'mean'),
    ).reset_index()

    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    mg = sau.merge(annual, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
                   how='left', suffixes=('', '_panel'))

    TIER1 = {
        'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA', 'DEU',
        'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD', 'POL', 'PRT',
        'ROU', 'SVK', 'SVN', 'ESP', 'SWE', 'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN',
        'KOR', 'AUS', 'NZL',
    }
    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    mg = mg.merge(eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
                  left_on='MRGID', right_on='eez_lk', how='left')
    tier1 = mg[mg['iso3'].str[:3].isin(TIER1)].copy()

    pr(f"\n  {label}")
    pr(f"  {'Outcome':<10} {'β₃':>10} {'SE':>10} {'t':>10} {'n':>8} {'G':>5}")
    pr(f"  {'-'*50}")

    results = {}
    for out_col, out_label in [('log_catch', 'Catch'), ('log_price', 'Price'), ('log_revenue', 'Revenue')]:
        df = tier1.dropna(subset=[out_col, 'dark_measure', 'is_iuu_target', 'MRGID']).copy()
        if len(df) < 100:
            pr(f"  {out_label:<10} INSUFFICIENT DATA ({len(df)} rows)")
            continue

        dwf = df['is_iuu_target'].astype(float).values.copy()
        dark = df['dark_measure'].values.astype(float).copy()
        y = df[out_col].values.astype(float).copy()
        eez = df['MRGID'].values.astype(float)
        yr = df['year'].values.astype(float)
        interaction = dwf * dark

        demean_twfe([y, dwf, dark, interaction], eez, yr)

        X = np.column_stack([dwf, dark, interaction])
        r = ols_cluster(y, X, eez)
        if r:
            b3, se3, t3 = r['beta'][2], r['se'][2], r['t'][2]
            pr(f"  {out_label:<10} {b3:>+10.4f} {se3:>10.4f} {t3:>+10.2f}{sig(t3)} {r['n']:>8,} {r['G']:>5}")
            results[out_label] = {'beta': b3, 'se': se3, 't': t3, 'n': r['n'], 'G': r['G']}
    return results


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    t0 = time()
    index_dir = os.path.join(ROOT, 'cell_indices_month')

    # ── 1. Build all-cells panel ──────────────────────────────
    pr("=" * 72)
    pr("STEP 1: Build strong-sensor all-cells panel")
    pr("=" * 72)
    allp = build_panel(index_dir, shore_filter=None, label="STRONG all-cells")
    allp['dfi_v2_fixed_mean'] = allp['dfi_v2_mean']
    allp['sar_rate_raw_mean'] = allp['sar_rate_mean']

    all_path = os.path.join(ROOT, 'dfi_v2_strong_eez_month.parquet')
    allp.to_parquet(all_path, index=False)
    pr(f"  Saved: {all_path} ({os.path.getsize(all_path) / 1e6:.1f} MB)")

    sensor_cols = ['eez_id', 'year', 'month', 'yyyymm',
                   'dfi_v2_mean', 'z_sar_mean', 'z_viirs_mean', 'z_s2_mean',
                   'sar_rate_mean', 'n_cells']
    sensor_path = os.path.join(ROOT, 'dfi_v2_strong_sensor_eez_month.parquet')
    allp[[c for c in sensor_cols if c in allp.columns]].to_parquet(sensor_path, index=False)
    pr(f"  Saved: {sensor_path}")

    # ── 2. Build offshore panel ───────────────────────────────
    pr("\n" + "=" * 72)
    pr("STEP 2: Build strong-sensor offshore (>100km) panel")
    pr("=" * 72)
    offp = build_panel(index_dir, shore_filter='100km+', label="STRONG offshore")

    off_path = os.path.join(ROOT, 'dfi_v2_strong_offshore_eez_month.parquet')
    offp.to_parquet(off_path, index=False)
    pr(f"  Saved: {off_path} ({os.path.getsize(off_path) / 1e6:.1f} MB)")

    # ── 3. Load original panels for comparison ────────────────
    pr("\n" + "=" * 72)
    pr("STEP 3: Robustness comparison (original vs strong-sensor)")
    pr("=" * 72)

    orig_all = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    for col_old, col_new in [('dfi_v2_fixed_mean', 'dfi_v2_mean'), ('sar_rate_raw_mean', 'sar_rate_mean')]:
        if col_old in orig_all.columns and col_new not in orig_all.columns:
            orig_all = orig_all.rename(columns={col_old: col_new})

    orig_off_path = os.path.join(ROOT, 'dfi_v2_offshore_eez_month.parquet')
    orig_off = pd.read_parquet(orig_off_path) if os.path.exists(orig_off_path) else None

    # ── 4. Displacement ───────────────────────────────────────
    pr("\n" + "=" * 72)
    pr("DISPLACEMENT (EEZ-month, surge_lag2)")
    pr("=" * 72)
    run_displacement(orig_all, "ORIGINAL all-cells")
    run_displacement(allp, "STRONG all-cells")
    run_displacement(offp, "STRONG offshore")
    if orig_off is not None:
        run_displacement(orig_off, "ORIGINAL offshore")

    # ── 5. Price channel ──────────────────────────────────────
    pr("\n" + "=" * 72)
    pr("PRICE CHANNEL (Tier 1, DFI V2)")
    pr("=" * 72)
    run_price_channel(orig_all, "ORIGINAL all-cells, DFI V2")
    run_price_channel(allp, "STRONG all-cells, DFI V2")
    run_price_channel(offp, "STRONG offshore, DFI V2")
    if orig_off is not None:
        run_price_channel(orig_off, "ORIGINAL offshore, DFI V2")

    # Also with SAR rate
    pr("\n" + "=" * 72)
    pr("PRICE CHANNEL (Tier 1, SAR rate)")
    pr("=" * 72)
    run_price_channel(allp, "STRONG all-cells, SAR rate", dark_col='sar_rate_mean')
    run_price_channel(offp, "STRONG offshore, SAR rate", dark_col='sar_rate_mean')

    pr(f"\n{'='*72}")
    pr(f"Total time: {time()-t0:.0f}s")
