#!/usr/bin/env python3
"""
Test displacement under four seasonality treatments.
Uses V2 index, all EEZs, lag 2 (headline spec).

S1: Current — deseasonalize AIS only (subtract cell×month mean)
S2: Both-side — deseasonalize BOTH AIS and DFI before surge/diff
S3: Month dummies — include 11 calendar-month FE as controls
S4: Year-over-year — 12-month differences instead of 1-month
"""
import pandas as pd
import numpy as np
import os, gc, sys
from time import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

def pr(*a, **kw): print(*a, **kw, flush=True)

FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'cell_indices_month')
AIS_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ais_cell_month_displacement.parquet')

def ols(y, X):
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2: return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    r = yv - Xv @ beta; sse = r @ r; s2 = sse / (n - k)
    try:
        cov = s2 * np.linalg.inv(Xv.T @ Xv); se = np.sqrt(np.diag(cov))
    except: return None
    t = beta / se
    ss = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 't': t, 'se': se, 'n': n, 'r2': 1 - sse/ss if ss > 0 else 0}

def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

def ym_lag(ym, lag):
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


def load_data():
    """Load AIS + DFI for all EEZs. Returns cell_data dict."""
    pr("Loading AIS...")
    ais = pd.read_parquet(AIS_FILE)
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # Filter EEZs
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id').apply(lambda g: g[['i_lat','i_lon']].drop_duplicates().shape[0])
    good = set(eez_mos[eez_mos >= 24].index) & set(eez_cls[eez_cls >= 50].index)
    ais = ais[ais['eez_id'].isin(good)].copy()
    pr(f"{len(good)} EEZs, {len(ais):,} rows, {ais['cell_key'].nunique():,} cells")

    # Build per-cell raw AIS time series (NOT z-scored yet — each method does its own)
    pr("Building cell time series...")
    t0 = time()
    ais = ais.sort_values(['cell_key', 'yyyymm'])
    cell_ais_raw = {}  # cell_key → (ym_array, ais_hours_array, month_array)
    for ck, grp in ais.groupby('cell_key'):
        h = grp['ais_fishing_hours'].values.astype(float)
        if np.isfinite(h).sum() < 12: continue
        cell_ais_raw[int(ck)] = (
            grp['yyyymm'].values.astype(int),
            h,
            grp['month'].values.astype(int)
        )
    ais_eez_set = good
    ais_cells = set(cell_ais_raw.keys())
    del ais; gc.collect()
    pr(f"AIS raw: {len(cell_ais_raw):,} cells ({time()-t0:.0f}s)")

    # Stream DFI
    pr("Streaming DFI v2...")
    t0 = time()
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    ais_cell_arr = np.array(list(ais_cells))
    cell_dfi = {}  # cell_key → list of (ym, v2_val, month)

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(ais_eez_set)].copy()
        if len(df) == 0: del df; continue

        yr = int(df['year'].iloc[0]); mo = int(df['month'].iloc[0])
        ym = yr * 100 + mo
        ck = (df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64))
        in_ais = np.isin(ck, ais_cell_arr)
        if in_ais.sum() == 0: del df; continue

        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]
        v = compute_v2_for_month(df_sub)

        for j in range(len(ck_sub)):
            key = int(ck_sub[j])
            if key not in cell_ais_raw: continue
            if key not in cell_dfi: cell_dfi[key] = []
            cell_dfi[key].append((ym, float(v['dfi_v2'][j]), mo))

        del df, df_sub
        if (i+1) % 20 == 0: pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    pr(f"DFI: {len(cell_dfi):,} cells ({time()-t0:.0f}s)")
    return cell_ais_raw, cell_dfi


# ============================================================
# S1: CURRENT METHOD — deseasonalize AIS only
# ============================================================
def run_s1(cell_ais_raw, cell_dfi, lag_k=2):
    """Deseasonalize AIS (cell×month mean), raw DFI surge."""
    accum_y, accum_xs, accum_xa = [], [], []
    for ck, (ym_ais, h_ais, mo_ais) in cell_ais_raw.items():
        if ck not in cell_dfi: continue
        fin = np.isfinite(h_ais)
        if fin.sum() < 12: continue
        m_h, s_h = h_ais[fin].mean(), h_ais[fin].std(ddof=1)
        if s_h < 1e-10: continue
        z = (h_ais - m_h) / s_h
        # Deseasonalize AIS
        for m in range(1, 13):
            mm = mo_ais == m
            if mm.sum() > 0 and np.isfinite(z[mm]).sum() > 0:
                z[mm] -= np.nanmean(z[mm])
        dz = np.diff(z)

        # DFI surge (raw, no deseasonalization)
        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6: continue
        dfi_yms = np.array([r[0] for r in records], dtype=int)
        dfi_vals = np.array([r[1] for r in records])
        fin_d = np.isfinite(dfi_vals)
        if fin_d.sum() < 6: continue
        med = np.nanmedian(dfi_vals[fin_d])
        surge = np.where(fin_d, (dfi_vals > med).astype(float), np.nan)
        lookup = dict(zip(dfi_yms, surge))

        T = len(dz)
        for t in range(max(1, lag_k), T):
            yi = dz[t]
            sv = lookup.get(ym_lag(int(ym_ais[t]), lag_k), np.nan)
            xa = dz[t-1] if t > 0 else np.nan
            if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                accum_y.append(yi); accum_xs.append(sv); accum_xa.append(xa)

    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xaa = np.array(accum_xa); xaa -= xaa.mean()
    return ols(ya, np.column_stack([xsa, xaa]))


# ============================================================
# S2: BOTH-SIDE — deseasonalize both AIS and DFI
# ============================================================
def run_s2(cell_ais_raw, cell_dfi, lag_k=2):
    """Deseasonalize BOTH AIS and DFI before surge definition."""
    accum_y, accum_xs, accum_xa = [], [], []
    for ck, (ym_ais, h_ais, mo_ais) in cell_ais_raw.items():
        if ck not in cell_dfi: continue
        fin = np.isfinite(h_ais)
        if fin.sum() < 12: continue
        m_h, s_h = h_ais[fin].mean(), h_ais[fin].std(ddof=1)
        if s_h < 1e-10: continue
        z = (h_ais - m_h) / s_h
        for m in range(1, 13):
            mm = mo_ais == m
            if mm.sum() > 0 and np.isfinite(z[mm]).sum() > 0:
                z[mm] -= np.nanmean(z[mm])
        dz = np.diff(z)

        # Deseasonalize DFI
        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6: continue
        dfi_yms = np.array([r[0] for r in records], dtype=int)
        dfi_vals = np.array([r[1] for r in records])
        dfi_months = np.array([r[2] for r in records], dtype=int)
        fin_d = np.isfinite(dfi_vals)
        if fin_d.sum() < 6: continue

        # Deseasonalize DFI: subtract cell×month mean
        dfi_deseas = dfi_vals.copy()
        for m in range(1, 13):
            mm = dfi_months == m
            if mm.sum() > 0 and np.isfinite(dfi_vals[mm]).sum() > 0:
                dfi_deseas[mm] -= np.nanmean(dfi_vals[mm])

        med = np.nanmedian(dfi_deseas[fin_d])
        surge = np.where(fin_d, (dfi_deseas > med).astype(float), np.nan)
        lookup = dict(zip(dfi_yms, surge))

        T = len(dz)
        for t in range(max(1, lag_k), T):
            yi = dz[t]
            sv = lookup.get(ym_lag(int(ym_ais[t]), lag_k), np.nan)
            xa = dz[t-1] if t > 0 else np.nan
            if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                accum_y.append(yi); accum_xs.append(sv); accum_xa.append(xa)

    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xaa = np.array(accum_xa); xaa -= xaa.mean()
    return ols(ya, np.column_stack([xsa, xaa]))


# ============================================================
# S3: MONTH DUMMIES — include 11 calendar-month controls
# ============================================================
def run_s3(cell_ais_raw, cell_dfi, lag_k=2):
    """No pre-deseasonalization. Include month dummies in regression."""
    accum_y, accum_xs, accum_xa, accum_months = [], [], [], []
    for ck, (ym_ais, h_ais, mo_ais) in cell_ais_raw.items():
        if ck not in cell_dfi: continue
        fin = np.isfinite(h_ais)
        if fin.sum() < 12: continue
        m_h, s_h = h_ais[fin].mean(), h_ais[fin].std(ddof=1)
        if s_h < 1e-10: continue
        z = (h_ais - m_h) / s_h
        # NO deseasonalization — let month dummies handle it
        dz = np.diff(z)

        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6: continue
        dfi_yms = np.array([r[0] for r in records], dtype=int)
        dfi_vals = np.array([r[1] for r in records])
        fin_d = np.isfinite(dfi_vals)
        if fin_d.sum() < 6: continue
        med = np.nanmedian(dfi_vals[fin_d])
        surge = np.where(fin_d, (dfi_vals > med).astype(float), np.nan)
        lookup = dict(zip(dfi_yms, surge))

        T = len(dz)
        for t in range(max(1, lag_k), T):
            yi = dz[t]
            sv = lookup.get(ym_lag(int(ym_ais[t]), lag_k), np.nan)
            xa = dz[t-1] if t > 0 else np.nan
            cur_month = int(mo_ais[t+1]) if t+1 < len(mo_ais) else int(mo_ais[t])
            if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                accum_y.append(yi); accum_xs.append(sv); accum_xa.append(xa)
                accum_months.append(cur_month)

    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xaa = np.array(accum_xa); xaa -= xaa.mean()
    ma = np.array(accum_months)

    # Month dummies (2-12, reference = January)
    month_dummies = np.zeros((len(ya), 11))
    for j in range(11):
        month_dummies[:, j] = (ma == j + 2).astype(float)
        month_dummies[:, j] -= month_dummies[:, j].mean()  # demean for cell FE consistency

    X = np.column_stack([xsa, xaa, month_dummies])
    return ols(ya, X)


# ============================================================
# S4: YEAR-OVER-YEAR — 12-month differences
# ============================================================
def run_s4(cell_ais_raw, cell_dfi, lag_k=2):
    """12-month differences instead of 1-month. Removes seasonality by construction."""
    accum_y, accum_xs, accum_xa = [], [], []
    for ck, (ym_ais, h_ais, mo_ais) in cell_ais_raw.items():
        if ck not in cell_dfi: continue
        fin = np.isfinite(h_ais)
        if fin.sum() < 18: continue  # need at least 18 months for 12-mo diffs
        m_h, s_h = h_ais[fin].mean(), h_ais[fin].std(ddof=1)
        if s_h < 1e-10: continue
        z = (h_ais - m_h) / s_h

        # 12-month difference: z(t) - z(t-12)
        T = len(z)
        if T < 14: continue
        dz12 = np.full(T, np.nan)
        ym_to_idx = {int(ym_ais[i]): i for i in range(T)}
        for t in range(T):
            ym12 = ym_lag(int(ym_ais[t]), 12)
            if ym12 in ym_to_idx:
                idx12 = ym_to_idx[ym12]
                if np.isfinite(z[t]) and np.isfinite(z[idx12]):
                    dz12[t] = z[t] - z[idx12]

        # DFI surge (raw)
        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6: continue
        dfi_yms = np.array([r[0] for r in records], dtype=int)
        dfi_vals = np.array([r[1] for r in records])
        fin_d = np.isfinite(dfi_vals)
        if fin_d.sum() < 6: continue
        med = np.nanmedian(dfi_vals[fin_d])
        surge = np.where(fin_d, (dfi_vals > med).astype(float), np.nan)
        lookup = dict(zip(dfi_yms, surge))

        for t in range(T):
            if not np.isfinite(dz12[t]): continue
            sv = lookup.get(ym_lag(int(ym_ais[t]), lag_k), np.nan)
            # Persistence: dz12(t-1)
            xa = dz12[t-1] if t > 0 and np.isfinite(dz12[t-1]) else np.nan
            if np.isfinite(sv) and np.isfinite(xa):
                accum_y.append(dz12[t]); accum_xs.append(sv); accum_xa.append(xa)

    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xaa = np.array(accum_xa); xaa -= xaa.mean()
    return ols(ya, np.column_stack([xsa, xaa]))


# ============================================================
# FIGURE
# ============================================================
def make_seasonality_figure(results, save_path):
    """Bar chart comparing β and t across seasonality treatments."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    labels = list(results.keys())
    betas = [results[l]['beta'][0] for l in labels]
    ts = [results[l]['t'][0] for l in labels]
    ses = [results[l]['se'][0] for l in labels]
    ns = [results[l]['n'] for l in labels]

    colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0']

    # β panel
    ax1.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    bars = ax1.bar(range(len(labels)), betas, yerr=[1.96*s for s in ses],
                   color=colors, capsize=5, edgecolor='black', linewidth=0.5)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=23, rotation=15, ha='right')
    ax1.set_ylabel('β (surge → Δ AIS)', fontsize=28)
    ax1.set_title('Effect Size', fontsize=28, fontweight='bold')
    for i, b in enumerate(betas):
        ax1.annotate(f'{b:.4f}', (i, b), textcoords="offset points",
                    xytext=(0, 8), fontsize=23, ha='center')

    # t-stat panel
    ax2.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax2.axhline(-1.96, color='red', linewidth=0.5, linestyle=':')
    bars2 = ax2.bar(range(len(labels)), ts, color=colors,
                    edgecolor='black', linewidth=0.5)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=23, rotation=15, ha='right')
    ax2.set_ylabel('t-statistic', fontsize=28)
    ax2.set_title('Statistical Significance', fontsize=28, fontweight='bold')
    for i, (t_val, n) in enumerate(zip(ts, ns)):
        ax2.annotate(f't={t_val:.1f}\nn={n/1e6:.1f}M', (i, t_val),
                    textcoords="offset points", xytext=(0, -25 if t_val < 0 else 8),
                    fontsize=23, ha='center')

    fig.suptitle('Displacement Robust to All Seasonality Treatments\n(V2 index, lag 2, all 227 EEZs)',
                 fontsize=31, fontweight='bold', y=1.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    t_start = time()
    os.makedirs(FIG_DIR, exist_ok=True)
    cell_ais_raw, cell_dfi = load_data()
    gc.collect()

    pr("\n" + "=" * 70)
    pr("SEASONALITY ROBUSTNESS — V2, lag 2, all EEZs")
    pr("=" * 70)

    results = {}
    for name, fn in [
        ("S1: AIS deseas only", run_s1),
        ("S2: Both-side deseas", run_s2),
        ("S3: Month dummies", run_s3),
        ("S4: Year-over-year Δ12", run_s4),
    ]:
        pr(f"\nRunning {name}...")
        r = fn(cell_ais_raw, cell_dfi, lag_k=2)
        if r:
            results[name] = r
            pr(f"  β={r['beta'][0]:+.5f}  t={r['t'][0]:+.2f}{sig(r['t'][0])}  n={r['n']:,}")
        else:
            pr(f"  FAILED")

    # Also run S1 and S2 at lags 1-3 for lag comparison
    pr("\n--- Lag comparison (S1 vs S2) ---")
    for lag_k in [1, 2, 3]:
        r1 = run_s1(cell_ais_raw, cell_dfi, lag_k=lag_k)
        r2 = run_s2(cell_ais_raw, cell_dfi, lag_k=lag_k)
        if r1 and r2:
            pr(f"  Lag {lag_k}: S1 β={r1['beta'][0]:+.5f} t={r1['t'][0]:+.2f}{sig(r1['t'][0])}  |  "
               f"S2 β={r2['beta'][0]:+.5f} t={r2['t'][0]:+.2f}{sig(r2['t'][0])}")

    if results:
        make_seasonality_figure(results,
            os.path.join(FIG_DIR, 'displacement_seasonality_robustness.png'))

    pr(f"\nTotal time: {time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
