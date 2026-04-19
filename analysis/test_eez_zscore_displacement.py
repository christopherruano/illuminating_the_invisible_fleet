"""
Robustness check: does the displacement result survive if z-scores
are computed WITHIN each EEZ instead of globally?

Global z-score:  z_i = (log_rate_i - mu_global) / sigma_global
EEZ z-score:     z_i = (log_rate_i - mu_eez) / sigma_eez

The EEZ z-score removes between-EEZ level differences and asks:
"is this cell unusually active relative to its own EEZ?"

If displacement is a within-EEZ phenomenon (dark entry → local AIS exit),
EEZ z-scores should preserve or strengthen the result.
If the result is driven by between-EEZ variation (high-IUU EEZs also
have declining AIS), EEZ z-scores will weaken it.
"""
import os, sys, gc
import numpy as np
import pandas as pd
from time import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import _residualize, _zscore, NEEDED_COLS, SHORE_MAP, W_SAR, W_VIIRS, W_S2

INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cell_indices_month')
AIS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ais_cell_month_displacement.parquet')

def pr(*a, **kw): print(*a, **kw, flush=True)


def _zscore_by_eez(arr, eez_ids):
    """Z-score within each EEZ. NaN where EEZ has <10 finite values."""
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for eid in np.unique(eez_ids[np.isfinite(eez_ids)]):
        mask = eez_ids == eid
        vals = arr[mask]
        fin = np.isfinite(vals)
        if fin.sum() < 10:
            continue
        m, s = vals[fin].mean(), vals[fin].std(ddof=1)
        if s < 1e-10:
            s = 1.0
        z = np.full_like(vals, np.nan)
        z[fin] = (vals[fin] - m) / s
        out[mask] = z
    return out


def compute_v2_eez_zscore(df):
    """Like compute_v2_for_month but z-scores within each EEZ."""
    n = len(df)
    eez = df['eez_id'].values.astype(float)

    ns = np.nan_to_num(df['n_scenes'].values)
    cv = np.nan_to_num(df['cvg_sum'].values)
    s2c = np.nan_to_num(df['s2_effective_cov'].values)
    has_sar = ns > 0
    has_viirs = cv > 0
    has_s2 = s2c > 0

    sar_rate = np.full(n, np.nan)
    viirs_rate = np.full(n, np.nan)
    s2_rate = np.full(n, np.nan)

    ndf = np.nan_to_num(df['n_detect_dark_fishing'].values)
    nds = np.nan_to_num(df['n_detect_sum'].values)
    s2d = np.nan_to_num(df['s2_detect_dark_vessel'].values)

    if has_sar.any():
        sar_rate[has_sar] = (ndf[has_sar] + 1) / (ns[has_sar] + 1)
    if has_viirs.any():
        viirs_rate[has_viirs] = (nds[has_viirs] + 1) / (cv[has_viirs] + 1)
    if has_s2.any():
        s2_rate[has_s2] = (s2d[has_s2] + 1) / (s2c[has_s2] + 1)

    log_sar = np.where(has_sar, np.log(sar_rate), np.nan)
    log_viirs = np.where(has_viirs, np.log(viirs_rate), np.nan)
    log_s2 = np.where(has_s2, np.log(s2_rate), np.nan)

    # Residualize globally (same as baseline — shipping/shore is structural)
    sd_c = df['sd_commercial'].values.astype(float)
    sd_n = df['sd_nonfishing'].values.astype(float)
    sc = df['shore_band'].map(SHORE_MAP).fillna(0).values.astype(np.int8)

    resid_sar = _residualize(log_sar, sd_c, sd_n, sc)
    resid_viirs = _residualize(log_viirs, sd_c, sd_n, sc)
    resid_s2 = _residualize(log_s2, sd_c, sd_n, sc)

    # Z-score WITHIN each EEZ instead of globally
    z_sar = _zscore_by_eez(resid_sar, eez)
    z_viirs = _zscore_by_eez(resid_viirs, eez)
    z_s2 = _zscore_by_eez(resid_s2, eez)

    # Fixed-weight combination
    ws = np.where(np.isfinite(z_sar), W_SAR, 0.0)
    wv = np.where(np.isfinite(z_viirs), W_VIIRS, 0.0)
    w2 = np.where(np.isfinite(z_s2), W_S2, 0.0)
    wt = ws + wv + w2
    dfi_v2 = np.where(
        wt > 0,
        (ws * np.nan_to_num(z_sar) + wv * np.nan_to_num(z_viirs) + w2 * np.nan_to_num(z_s2)) / wt,
        np.nan
    )

    sar_raw = np.full(n, np.nan)
    if has_sar.any():
        sar_raw[has_sar] = ndf[has_sar] / ns[has_sar]

    return {
        'dfi_v2': dfi_v2,
        'z_sar': z_sar,
        'z_viirs': z_viirs,
        'z_s2': z_s2,
        'sar_rate_raw': sar_raw,
    }


# ============================================================
# OLS helper
# ============================================================
def ols(y, X):
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        n, k = X.shape
        sse = np.sum(resid ** 2)
        sst = np.sum((y - y.mean()) ** 2)
        r2 = 1 - sse / sst if sst > 0 else 0
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * (sse / (n - k))))
        t = beta / se
        return {'beta': beta, 'se': se, 't': t, 'r2': r2, 'n': n}
    except Exception as e:
        return {'error': str(e)}


def ym_lag(ym, k):
    y, m = ym // 100, ym % 100
    m -= k
    while m < 1: m += 12; y -= 1
    while m > 12: m -= 12; y += 1
    return y * 100 + m


# ============================================================
# MAIN
# ============================================================
def main():
    pr("=" * 70)
    pr("ROBUSTNESS: EEZ-level z-scores vs global z-scores")
    pr("=" * 70)

    # --- Load AIS ---
    pr("\n1. Loading AIS cell data...")
    ais = pd.read_parquet(AIS_FILE)
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # Filter EEZs
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id').apply(lambda g: g[['i_lat','i_lon']].drop_duplicates().shape[0])
    good = set(eez_mos[eez_mos >= 24].index) & set(eez_cls[eez_cls >= 50].index)
    ais = ais[ais['eez_id'].isin(good)].copy()
    pr(f"Using {len(good)} EEZs, {len(ais):,} rows, {ais['cell_key'].nunique():,} cells")

    # Pre-compute AIS z-scores
    pr("Computing AIS z-scores...")
    t0 = time()
    ais = ais.sort_values(['cell_key', 'yyyymm'])
    cell_ais = {}
    for ck, grp in ais.groupby('cell_key'):
        h = grp['ais_fishing_hours'].values.astype(float)
        fin = np.isfinite(h)
        if fin.sum() < 12: continue
        m_h, s_h = h[fin].mean(), h[fin].std(ddof=1)
        if s_h < 1e-10: continue
        z = (h - m_h) / s_h
        mo = grp['month'].values.astype(int)
        for m in range(1, 13):
            mm = mo == m
            if mm.sum() > 0 and np.isfinite(z[mm]).sum() > 0:
                z[mm] -= np.nanmean(z[mm])
        cell_ais[int(ck)] = (grp['yyyymm'].values.astype(int), np.diff(z), mo, z)

    ais_cells = set(cell_ais.keys())
    ais_cell_arr = np.array(list(ais_cells))
    del ais; gc.collect()
    pr(f"AIS precomputed: {len(cell_ais):,} cells ({time()-t0:.0f}s)")

    # --- Stream DFI: both global and EEZ z-scores ---
    pr("\n2. Streaming cell indices (computing BOTH global & EEZ z-scores)...")
    t0 = time()
    from index_redux.v2_core import compute_v2_for_month

    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    cell_dfi_global = {}  # global z-score version
    cell_dfi_eez = {}     # EEZ z-score version

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(good)].copy()
        if len(df) == 0: del df; continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        ck = (df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64))
        in_ais = np.isin(ck, ais_cell_arr)
        if in_ais.sum() == 0: del df; continue

        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]

        # Global z-score (baseline)
        v_global = compute_v2_for_month(df_sub)
        # EEZ z-score (test)
        v_eez = compute_v2_eez_zscore(df_sub)

        for j in range(len(ck_sub)):
            key = int(ck_sub[j])
            if key not in cell_ais: continue

            if key not in cell_dfi_global: cell_dfi_global[key] = []
            cell_dfi_global[key].append((ym, float(v_global['dfi_v2'][j])))

            if key not in cell_dfi_eez: cell_dfi_eez[key] = []
            cell_dfi_eez[key].append((ym, float(v_eez['dfi_v2'][j])))

        del df, df_sub
        if (i+1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    pr(f"DFI collected: global={len(cell_dfi_global):,}, eez={len(cell_dfi_eez):,} cells ({time()-t0:.0f}s)")

    # --- Run displacement regressions ---
    pr("\n3. Running displacement regressions...")
    lags = [1, 2, 3]
    pct = 50  # median threshold

    for label, cell_dfi in [("GLOBAL z-score", cell_dfi_global), ("EEZ z-score", cell_dfi_eez)]:
        pr(f"\n{'='*60}")
        pr(f"  {label} — surge threshold = p{pct}")
        pr(f"{'='*60}")

        for lag_k in lags:
            accum_y, accum_xs, accum_xa = [], [], []
            for ck, ais_data in cell_ais.items():
                if ck not in cell_dfi: continue
                ym_ais, d_ais_z, mo_ais = ais_data[:3]
                records = sorted(cell_dfi[ck], key=lambda r: r[0])
                if len(records) < 6: continue

                dfi_yms = np.array([r[0] for r in records], dtype=int)
                dfi_vals = np.array([r[1] for r in records])
                fin = np.isfinite(dfi_vals)
                if fin.sum() < 6: continue
                thresh = np.nanpercentile(dfi_vals[fin], pct)
                surge = np.where(fin, (dfi_vals > thresh).astype(float), np.nan)
                lookup = dict(zip(dfi_yms, surge))

                T = len(d_ais_z)
                for t in range(max(1, lag_k), T):
                    yi = d_ais_z[t]
                    lag_ym_val = ym_lag(int(ym_ais[t]), lag_k)
                    sv = lookup.get(lag_ym_val, np.nan)
                    xa = d_ais_z[t-1] if t > 0 else np.nan
                    if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                        accum_y.append(yi)
                        accum_xs.append(sv)
                        accum_xa.append(xa)

            if len(accum_y) < 100:
                pr(f"  Lag {lag_k}: insufficient obs ({len(accum_y)})")
                continue

            ya = np.array(accum_y); ya -= ya.mean()
            xsa = np.array(accum_xs); xsa -= xsa.mean()
            xaa = np.array(accum_xa); xaa -= xaa.mean()
            X = np.column_stack([xsa, xaa])
            res = ols(ya, X)

            if 'error' in res:
                pr(f"  Lag {lag_k}: OLS error — {res['error']}")
            else:
                pr(f"  Lag {lag_k}: β={res['beta'][0]:+.5f}  SE={res['se'][0]:.5f}  "
                   f"t={res['t'][0]:+.2f}  n={res['n']:,}  R²={res['r2']:.4f}")

    # --- Also test p75 and p90 ---
    pr("\n\n4. Threshold robustness (EEZ z-score only)...")
    for pct_test in [75, 90]:
        pr(f"\n  p{pct_test}:")
        for lag_k in [1, 2, 3]:
            accum_y, accum_xs, accum_xa = [], [], []
            for ck, ais_data in cell_ais.items():
                if ck not in cell_dfi_eez: continue
                ym_ais, d_ais_z, mo_ais = ais_data[:3]
                records = sorted(cell_dfi_eez[ck], key=lambda r: r[0])
                if len(records) < 6: continue

                dfi_yms = np.array([r[0] for r in records], dtype=int)
                dfi_vals = np.array([r[1] for r in records])
                fin = np.isfinite(dfi_vals)
                if fin.sum() < 6: continue
                thresh = np.nanpercentile(dfi_vals[fin], pct_test)
                surge = np.where(fin, (dfi_vals > thresh).astype(float), np.nan)
                lookup = dict(zip(dfi_yms, surge))

                T = len(d_ais_z)
                for t in range(max(1, lag_k), T):
                    yi = d_ais_z[t]
                    lag_ym_val = ym_lag(int(ym_ais[t]), lag_k)
                    sv = lookup.get(lag_ym_val, np.nan)
                    xa = d_ais_z[t-1] if t > 0 else np.nan
                    if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                        accum_y.append(yi)
                        accum_xs.append(sv)
                        accum_xa.append(xa)

            if len(accum_y) < 100: continue
            ya = np.array(accum_y); ya -= ya.mean()
            xsa = np.array(accum_xs); xsa -= xsa.mean()
            xaa = np.array(accum_xa); xaa -= xaa.mean()
            X = np.column_stack([xsa, xaa])
            res = ols(ya, X)
            if 'error' not in res:
                pr(f"    Lag {lag_k}: β={res['beta'][0]:+.5f}  t={res['t'][0]:+.2f}  n={res['n']:,}")


if __name__ == '__main__':
    main()
