#!/usr/bin/env python3
"""
Rebuild DFI v2: residualized, multi-sensor, compare to original.
OPTIMIZED: vectorized numpy, no per-cell loops, ~5 min total.
Only saves EEZ-month aggregates (<10 MB). Cell-level done in-memory.
"""
import pandas as pd
import numpy as np
import os, gc, sys
from time import time
import warnings
warnings.filterwarnings('ignore')

# Force unbuffered output
def pr(*args, **kwargs):
    print(*args, **kwargs, flush=True)

# ============================================================
# CONFIG
# ============================================================
INDEX_DIR = 'cell_indices_month'
W_SAR, W_VIIRS, W_S2 = 0.5, 0.3, 0.2

NEEDED_COLS = [
    'i_lat', 'i_lon', 'year', 'month', 'eez_id',
    'n_detect_sum', 'cvg_sum',
    'n_detect_dark_fishing', 'n_scenes',
    's2_detect_dark_vessel', 's2_effective_cov',
    'sd_commercial', 'sd_nonfishing',
    'shore_band', 'dfi_combined',
]

# Pre-encode shore bands as integers for speed
SHORE_MAP = {'0-10km': 1, '10-50km': 2, '50-100km': 3, '100km+': 4}

# ============================================================
# HELPERS (fully vectorized)
# ============================================================
def encode_shore(shore_series):
    """Convert shore_band strings to integer codes. 0 = missing/unknown."""
    return shore_series.map(SHORE_MAP).fillna(0).values.astype(np.int8)

def residualize_vec(y, sd_comm, sd_nonf, shore_codes, min_obs=100):
    """Vectorized OLS residualization. shore_codes: int array (1-4 valid, 0=missing)."""
    valid = np.isfinite(y) & np.isfinite(sd_comm) & np.isfinite(sd_nonf) & (shore_codes > 0)
    nv = valid.sum()
    if nv < min_obs:
        return y.copy()

    # Design matrix: intercept + log(sd_comm+1) + log(sd_nonf+1) + 3 shore dummies
    X = np.empty((nv, 6))
    X[:, 0] = 1.0
    X[:, 1] = np.log1p(sd_comm[valid])
    X[:, 2] = np.log1p(sd_nonf[valid])
    sc = shore_codes[valid]
    X[:, 3] = (sc == 1).astype(float)  # 0-10km
    X[:, 4] = (sc == 2).astype(float)  # 10-50km
    X[:, 5] = (sc == 3).astype(float)  # 50-100km
    # reference: 100km+ (code 4)

    yv = y[valid]
    try:
        beta = np.linalg.lstsq(X, yv, rcond=None)[0]
        out = y.copy()
        out[valid] = yv - X @ beta
        return out
    except Exception:
        return y.copy()

def zscore_vec(arr):
    """Z-score finite values."""
    f = np.isfinite(arr)
    if f.sum() < 2:
        return np.full_like(arr, np.nan)
    m = arr[f].mean()
    s = arr[f].std(ddof=1)
    if s < 1e-10: s = 1.0
    out = np.full_like(arr, np.nan)
    out[f] = (arr[f] - m) / s
    return out

def process_month_eez(fpath):
    """Process one month → EEZ-level aggregates only. Returns DataFrame."""
    df = pd.read_parquet(fpath, columns=NEEDED_COLS)
    eez_mask = df['eez_id'].notna()
    df = df[eez_mask]
    n = len(df)
    if n == 0:
        return None

    # Sensor rates (Bayesian smoothed)
    ns = df['n_scenes'].values; ns_f = np.nan_to_num(ns)
    cv = df['cvg_sum'].values; cv_f = np.nan_to_num(cv)
    s2c = df['s2_effective_cov'].values; s2c_f = np.nan_to_num(s2c)

    has_sar = ns_f > 0
    has_viirs = cv_f > 0
    has_s2 = s2c_f > 0

    sar_rate = np.full(n, np.nan)
    viirs_rate = np.full(n, np.nan)
    s2_rate = np.full(n, np.nan)

    ndf = np.nan_to_num(df['n_detect_dark_fishing'].values)
    nds = np.nan_to_num(df['n_detect_sum'].values)
    s2d = np.nan_to_num(df['s2_detect_dark_vessel'].values)

    sar_rate[has_sar] = (ndf[has_sar] + 1) / (ns[has_sar] + 1)
    viirs_rate[has_viirs] = (nds[has_viirs] + 1) / (cv[has_viirs] + 1)
    s2_rate[has_s2] = (s2d[has_s2] + 1) / (s2c[has_s2] + 1)

    log_sar = np.where(has_sar, np.log(sar_rate), np.nan)
    log_viirs = np.where(has_viirs, np.log(viirs_rate), np.nan)
    log_s2 = np.where(has_s2, np.log(s2_rate), np.nan)

    sd_comm = df['sd_commercial'].values.astype(float)
    sd_nonf = df['sd_nonfishing'].values.astype(float)
    shore_codes = encode_shore(df['shore_band'])

    # Residualized z-scores
    z_sar = zscore_vec(residualize_vec(log_sar, sd_comm, sd_nonf, shore_codes))
    z_viirs = zscore_vec(residualize_vec(log_viirs, sd_comm, sd_nonf, shore_codes))
    z_s2 = zscore_vec(residualize_vec(log_s2, sd_comm, sd_nonf, shore_codes))

    # Fixed-weight combination
    ws = np.where(np.isfinite(z_sar), W_SAR, 0.0)
    wv = np.where(np.isfinite(z_viirs), W_VIIRS, 0.0)
    w2 = np.where(np.isfinite(z_s2), W_S2, 0.0)
    wt = ws + wv + w2
    dfi_fixed = np.where(wt > 0,
        (ws*np.nan_to_num(z_sar) + wv*np.nan_to_num(z_viirs) + w2*np.nan_to_num(z_s2)) / wt,
        np.nan)

    # Exposure-weighted combination
    se = np.nan_to_num(ns).astype(float)
    ve = np.nan_to_num(cv).astype(float)
    ce = np.nan_to_num(s2c).astype(float)
    if has_sar.sum() > 10: se = np.minimum(se, np.percentile(se[has_sar], 95))
    if has_viirs.sum() > 10: ve = np.minimum(ve, np.percentile(ve[has_viirs], 95))
    if has_s2.sum() > 10: ce = np.minimum(ce, np.percentile(ce[has_s2], 95))
    se *= np.isfinite(z_sar); ve *= np.isfinite(z_viirs); ce *= np.isfinite(z_s2)
    et = se + ve + ce
    dfi_exp = np.where(et > 0,
        (se*np.nan_to_num(z_sar) + ve*np.nan_to_num(z_viirs) + ce*np.nan_to_num(z_s2)) / et,
        np.nan)

    year = int(df['year'].iloc[0])
    month = int(df['month'].iloc[0])

    # Vectorized EEZ aggregation
    eez_ids = df['eez_id'].values
    dfi_v1 = df['dfi_combined'].values.astype(float)

    tmp = pd.DataFrame({
        'eez_id': eez_ids,
        'v1': dfi_v1, 'v2f': dfi_fixed, 'v2e': dfi_exp, 'v2s': z_sar,
        'sr': sar_rate,
    })
    agg = tmp.groupby('eez_id', sort=False).agg(
        dfi_v1_mean=('v1','mean'), dfi_v2_fixed_mean=('v2f','mean'),
        dfi_v2_exp_mean=('v2e','mean'), dfi_v2_sar_r_mean=('v2s','mean'),
        sar_rate_raw_mean=('sr','mean'), n_cells=('eez_id','size'),
    ).reset_index()
    agg['year'] = year
    agg['month'] = month
    agg['yyyymm'] = year * 100 + month
    return agg


# ============================================================
# PHASE 1: Build EEZ-month panel
# ============================================================
def build_eez_panel():
    t0 = time()
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    pr(f"PHASE 1: {len(files)} months → EEZ aggregates")
    parts = []
    for i, fname in enumerate(files):
        agg = process_month_eez(os.path.join(INDEX_DIR, fname))
        if agg is not None:
            parts.append(agg)
        if (i+1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")
    panel = pd.concat(parts, ignore_index=True)
    pr(f"EEZ panel: {panel.shape} ({panel['eez_id'].nunique()} EEZs, {panel['yyyymm'].nunique()} months)")
    vcols = ['dfi_v1_mean','dfi_v2_fixed_mean','dfi_v2_exp_mean','dfi_v2_sar_r_mean','sar_rate_raw_mean']
    pr(f"\nCorrelations (n={panel[vcols].dropna().shape[0]}):")
    pr(panel[vcols].dropna().corr().round(3).to_string())
    panel.to_parquet('dfi_v2_eez_month.parquet', index=False)
    pr(f"Saved ({os.path.getsize('dfi_v2_eez_month.parquet')/1e6:.1f} MB). Phase 1: {time()-t0:.0f}s")
    return panel


# ============================================================
# PHASE 2: EEZ-level displacement
# ============================================================
def ols(y, X):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2: return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    resid = yv - Xv @ beta
    sse = resid @ resid
    s2 = sse / (n - k)
    try:
        cov = s2 * np.linalg.inv(Xv.T @ Xv)
        se = np.sqrt(np.diag(cov))
    except: return None
    t = beta / se
    ss_tot = np.sum((yv - yv.mean())**2)
    r2 = 1 - sse/ss_tot if ss_tot > 0 else 0
    return {'beta': beta, 't': t, 'r2': r2, 'n': n}

def run_eez_displacement(eez_panel):
    pr("\n" + "=" * 70)
    pr("PHASE 2: EEZ-LEVEL DISPLACEMENT")
    pr("ΔAIS(t) = α + β·ΔAIS(t-1) + γ·ΔDFI(t-lag) + ε")
    pr("=" * 70)
    ais = pd.read_parquet('ais_eez_month.parquet')
    ais['yyyymm'] = ais['year'] * 100 + ais['month']
    merged = eez_panel.merge(ais[['eez_id','yyyymm','ais_fishing_hours']],
                             on=['eez_id','yyyymm'], how='inner')
    pr(f"Merged: {len(merged)} rows, {merged['eez_id'].nunique()} EEZs")

    cols = {
        'V1: Original DFI         ': 'dfi_v1_mean',
        'V2: 3-sensor fixed-wt    ': 'dfi_v2_fixed_mean',
        'V3: 3-sensor exp-wt      ': 'dfi_v2_exp_mean',
        'V4: SAR-only residualized ': 'dfi_v2_sar_r_mean',
        'V5: SAR rate raw          ': 'sar_rate_raw_mean',
    }
    results = []
    for label, col in cols.items():
        for lag in [1, 2, 3]:
            all_y, all_xd, all_xa = [], [], []
            for eid, grp in merged.groupby('eez_id'):
                grp = grp.sort_values('yyyymm')
                if len(grp) < 12: continue
                dv = grp[col].values.astype(float)
                av = grp['ais_fishing_hours'].values.astype(float)
                mo = grp['month'].values
                for m in range(1,13):
                    mm = mo == m
                    if mm.sum() > 0:
                        dv[mm] -= np.nanmean(dv[mm])
                        av[mm] -= np.nanmean(av[mm])
                dd, da = np.diff(dv), np.diff(av)
                nob = min(len(da)-lag, len(dd)-lag)
                if nob < 3: continue
                all_y.extend(da[lag:lag+nob])
                all_xd.extend(dd[:nob])
                all_xa.extend(da[lag-1:lag-1+nob])
            y = np.array(all_y)
            X = np.column_stack([np.ones(len(y)), np.array(all_xa), np.array(all_xd)])
            res = ols(y, X)
            if res:
                results.append({'variant': label.strip(), 'lag': lag,
                                'beta': res['beta'][2], 't': res['t'][2], 'n': res['n']})

    pr(f"\n{'Variant':30s}  {'Lag':>3s}  {'β':>9s}  {'t':>9s}  {'n':>7s}")
    pr("-" * 65)
    for _, r in pd.DataFrame(results).sort_values(['lag','variant']).iterrows():
        sig = '***' if abs(r['t']) > 3.29 else '**' if abs(r['t']) > 2.58 else '*' if abs(r['t']) > 1.96 else ''
        mark = ' ◀ HEADLINE' if r['lag'] == 2 else ''
        pr(f"{r['variant']:30s}  {r['lag']:3.0f}  {r['beta']:+9.4f}  {r['t']:+9.2f}{sig:3s}  {r['n']:7.0f}{mark}")
    return pd.DataFrame(results)


# ============================================================
# PHASE 3: Cell-level (streaming, memory-efficient)
# ============================================================
def run_cell_displacement():
    pr("\n" + "=" * 70)
    pr("PHASE 3: CELL-LEVEL DISPLACEMENT (streaming)")
    pr("Δ_ais_z(t) = β·surge(t-k) + cell_FE + ε")
    pr("=" * 70)
    t0 = time()

    # Load AIS, pick top EEZs to keep memory manageable
    pr("Loading AIS...")
    ais = pd.read_parquet('ais_cell_month_displacement.parquet')
    ais['ym'] = ais['year'] * 100 + ais['month']

    # Filter: EEZs with ≥24 months and ≥100 cells
    eez_mos = ais.groupby('eez_id')['ym'].nunique()
    eez_cls = ais.groupby('eez_id').apply(lambda g: g[['i_lat','i_lon']].drop_duplicates().shape[0])
    good = set(eez_mos[eez_mos >= 24].index) & set(eez_cls[eez_cls >= 100].index)
    # Further limit to top 50 EEZs by observation count to control memory
    eez_sz = ais[ais['eez_id'].isin(good)].groupby('eez_id').size()
    top_eezs = set(eez_sz.nlargest(50).index)
    ais = ais[ais['eez_id'].isin(top_eezs)].copy()
    pr(f"Using {len(top_eezs)} EEZs, {len(ais):,} AIS rows")

    ais['cell_key'] = (ais['i_lat'].values.astype(np.int64) * 10000 +
                       ais['i_lon'].values.astype(np.int64))
    ais_cells = set(ais['cell_key'].unique())
    pr(f"Unique cells in AIS: {len(ais_cells):,}")

    # Build cell→time series arrays (vectorized)
    # Sort by cell and time, then split into per-cell arrays
    ais = ais.sort_values(['cell_key', 'ym'])
    cell_keys_all = ais['cell_key'].values
    ais_hours_all = ais['ais_fishing_hours'].values.astype(float)
    ym_all = ais['ym'].values.astype(int)
    month_all = ais['month'].values.astype(int)

    # Get breakpoints for each cell
    uniq_cells, cell_starts, cell_counts = np.unique(cell_keys_all, return_index=True, return_counts=True)
    pr(f"Processing {len(uniq_cells):,} cells")

    # For each cell, compute AIS z-score and deseasonalized first diff
    # Store: cell_key → (ym_array, ais_z_deseas_diff, month_array)
    cell_ais = {}
    for ci in range(len(uniq_cells)):
        start = cell_starts[ci]
        cnt = cell_counts[ci]
        if cnt < 12:
            continue
        sl = slice(start, start + cnt)
        h = ais_hours_all[sl]
        fin = np.isfinite(h)
        if fin.sum() < 12:
            continue
        m_h, s_h = h[fin].mean(), h[fin].std(ddof=1)
        if s_h < 1e-10:
            continue
        z = (h - m_h) / s_h
        mo = month_all[sl]
        for m in range(1, 13):
            mm = mo == m
            if mm.sum() > 0 and np.isfinite(z[mm]).sum() > 0:
                z[mm] -= np.nanmean(z[mm])
        dz = np.diff(z)
        cell_ais[int(uniq_cells[ci])] = (ym_all[sl], dz, mo)

    del ais, cell_keys_all, ais_hours_all, ym_all, month_all
    gc.collect()
    pr(f"Cell AIS precomputed: {len(cell_ais):,} cells ({time()-t0:.0f}s)")

    # Now stream through cell_indices months, compute DFI variants for matching cells
    # Store: cell_key → {ym: (sar_rate, v2_fixed, v2_exp, v2_sar)}
    cell_dfi = {}  # cell_key → list of (ym, sar, fixed, exp, sar_r)

    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    ais_cell_arr = np.array(list(ais_cells))

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(top_eezs)].copy()
        if len(df) == 0: continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])

        # Cell keys
        ck = (df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64))
        in_ais = np.isin(ck, ais_cell_arr)
        if in_ais.sum() == 0:
            del df; continue

        # Compute DFI for these cells only
        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]
        n_sub = len(df_sub)

        # Rates
        ns = np.nan_to_num(df_sub['n_scenes'].values)
        cv = np.nan_to_num(df_sub['cvg_sum'].values)
        s2c = np.nan_to_num(df_sub['s2_effective_cov'].values)
        has_sar = ns > 0; has_viirs = cv > 0; has_s2 = s2c > 0

        sr = np.full(n_sub, np.nan)
        vr = np.full(n_sub, np.nan)
        s2r = np.full(n_sub, np.nan)
        if has_sar.any(): sr[has_sar] = (np.nan_to_num(df_sub.loc[has_sar,'n_detect_dark_fishing'].values)+1)/(df_sub.loc[has_sar,'n_scenes'].values+1)
        if has_viirs.any(): vr[has_viirs] = (np.nan_to_num(df_sub.loc[has_viirs,'n_detect_sum'].values)+1)/(df_sub.loc[has_viirs,'cvg_sum'].values+1)
        if has_s2.any(): s2r[has_s2] = (np.nan_to_num(df_sub.loc[has_s2,'s2_detect_dark_vessel'].values)+1)/(df_sub.loc[has_s2,'s2_effective_cov'].values+1)

        log_s = np.where(has_sar, np.log(sr), np.nan)
        log_v = np.where(has_viirs, np.log(vr), np.nan)
        log_2 = np.where(has_s2, np.log(s2r), np.nan)

        sc = encode_shore(df_sub['shore_band'])
        sd_c = df_sub['sd_commercial'].values.astype(float)
        sd_n = df_sub['sd_nonfishing'].values.astype(float)

        zs = zscore_vec(residualize_vec(log_s, sd_c, sd_n, sc))
        zv = zscore_vec(residualize_vec(log_v, sd_c, sd_n, sc))
        z2 = zscore_vec(residualize_vec(log_2, sd_c, sd_n, sc))

        # Fixed-weight
        ws = np.where(np.isfinite(zs), W_SAR, 0.0)
        wv = np.where(np.isfinite(zv), W_VIIRS, 0.0)
        w2 = np.where(np.isfinite(z2), W_S2, 0.0)
        wt = ws + wv + w2
        v2f = np.where(wt>0, (ws*np.nan_to_num(zs)+wv*np.nan_to_num(zv)+w2*np.nan_to_num(z2))/wt, np.nan)

        # Exp-weight
        se = np.minimum(ns, np.percentile(ns[has_sar],95) if has_sar.sum()>10 else 1e9).astype(float)
        ve = np.minimum(cv, np.percentile(cv[has_viirs],95) if has_viirs.sum()>10 else 1e9).astype(float)
        ce = np.minimum(s2c, np.percentile(s2c[has_s2],95) if has_s2.sum()>10 else 1e9).astype(float)
        se *= np.isfinite(zs); ve *= np.isfinite(zv); ce *= np.isfinite(z2)
        et = se+ve+ce
        v2e = np.where(et>0, (se*np.nan_to_num(zs)+ve*np.nan_to_num(zv)+ce*np.nan_to_num(z2))/et, np.nan)

        # Store
        for j in range(n_sub):
            key = int(ck_sub[j])
            if key not in cell_ais:
                continue
            if key not in cell_dfi:
                cell_dfi[key] = []
            cell_dfi[key].append((ym, float(sr[j]), float(v2f[j]), float(v2e[j]), float(zs[j])))

        del df, df_sub
        if (i+1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    pr(f"DFI collected: {len(cell_dfi):,} cells ({time()-t0:.0f}s)")

    # Now run regressions
    variant_names = ['sar_rate', 'v2_fixed', 'v2_exp', 'v2_sar_r']
    variant_labels = ['V5: SAR rate raw', 'V2: Fixed-wt resid', 'V3: Exp-wt resid', 'V4: SAR-only resid']
    variant_pos = [1, 2, 3, 4]  # position in the tuple (ym, sar, fixed, exp, sar_r)

    pr("\nRunning cell-level regressions...")
    for lag_k in [1, 2, 3]:
        accum = {vn: {'y': [], 'xs': [], 'xa': []} for vn in variant_names}
        n_cells_used = 0

        for cell_key, ais_data in cell_ais.items():
            if cell_key not in cell_dfi:
                continue
            ym_ais, d_ais_z, mo_ais = ais_data
            dfi_records = cell_dfi[cell_key]
            if len(dfi_records) < 6:
                continue

            # Build DFI time series aligned to AIS time
            dfi_records.sort(key=lambda x: x[0])
            dfi_yms = np.array([r[0] for r in dfi_records], dtype=int)

            n_cells_used += 1

            for vi, vn in enumerate(variant_names):
                vp = variant_pos[vi]
                dfi_vals = np.array([r[vp] for r in dfi_records])

                # Compute surge: above cell median
                fin = np.isfinite(dfi_vals)
                if fin.sum() < 6: continue
                med = np.nanmedian(dfi_vals[fin])
                surge = np.where(fin, (dfi_vals > med).astype(float), np.nan)

                # Align DFI surge with AIS d_ais_z via ym matching
                # d_ais_z[t] = ais_z[t+1] - ais_z[t], so d_ais_z index t corresponds to ym_ais[t]
                # We want: y = d_ais_z[t], x = surge at ym_ais[t] - lag_k months
                # Create lookup: ym → surge
                dfi_lookup = dict(zip(dfi_yms, surge))

                # For each AIS diff observation
                T = len(d_ais_z)
                y_list, xs_list, xa_list = [], [], []
                for t in range(max(1, lag_k), T):
                    yi = d_ais_z[t]
                    # What ym corresponds to d_ais_z[t]? It's ym_ais[t]
                    target_ym = int(ym_ais[t])
                    # Surge at t - lag_k: need ym that is lag_k months before target_ym
                    # Approximate: subtract lag_k from month, handle year boundary
                    yr = target_ym // 100
                    mo = target_ym % 100
                    mo_lag = mo - lag_k
                    if mo_lag <= 0:
                        yr -= 1
                        mo_lag += 12
                    lag_ym = yr * 100 + mo_lag

                    surge_val = dfi_lookup.get(lag_ym, np.nan)
                    # AIS persistence: d_ais_z[t-1]
                    xa_val = d_ais_z[t-1] if t > 0 else np.nan

                    if np.isfinite(yi) and np.isfinite(surge_val) and np.isfinite(xa_val):
                        y_list.append(yi)
                        xs_list.append(surge_val)
                        xa_list.append(xa_val)

                if len(y_list) >= 3:
                    # Demean (cell FE)
                    ya = np.array(y_list); ya -= ya.mean()
                    xsa = np.array(xs_list); xsa -= xsa.mean()
                    xaa = np.array(xa_list); xaa -= xaa.mean()
                    accum[vn]['y'].extend(ya)
                    accum[vn]['xs'].extend(xsa)
                    accum[vn]['xa'].extend(xaa)

        pr(f"\n  Lag {lag_k} ({n_cells_used:,} cells with matched DFI):")
        for vi, vn in enumerate(variant_names):
            ya = np.array(accum[vn]['y'])
            if len(ya) < 100:
                pr(f"    {variant_labels[vi]:30s}  insufficient data ({len(ya)})")
                continue
            X = np.column_stack([np.array(accum[vn]['xs']), np.array(accum[vn]['xa'])])
            res = ols(ya, X)
            if res:
                sig = '***' if abs(res['t'][0])>3.29 else '**' if abs(res['t'][0])>2.58 else '*' if abs(res['t'][0])>1.96 else ''
                pr(f"    {variant_labels[vi]:30s}  β={res['beta'][0]:+.4f}  t={res['t'][0]:+.2f}{sig}  n={res['n']:,}")

    pr(f"\nPhase 3: {time()-t0:.0f}s")


# ============================================================
if __name__ == '__main__':
    pr("=" * 70)
    pr("DFI v2 REBUILD AND COMPARISON")
    pr("=" * 70)
    eez_panel = build_eez_panel()
    gc.collect()
    run_eez_displacement(eez_panel)
    del eez_panel; gc.collect()
    run_cell_displacement()
    pr("\nDone.")
