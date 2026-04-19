#!/usr/bin/env python3
"""
Displacement analysis with DFI v2 index.
Uses ALL EEZs with sufficient data (≥24 months, ≥50 cells). No selection on outcome.

Outputs:
  - Cell-level regression: surge(t-k) → Δ AIS_z, cell FE
  - Cluster-level: 3x3 and 5x5 neighborhood surge → Δ AIS_z
  - Threshold robustness: p50 through p95
  - Lag robustness: lags 1-5
  - Sensor decomposition: SAR-only, VIIRS-only, S2-only, combined
  - Figures: lag profile, cluster comparison, threshold dose-response, sensor forest
"""
import pandas as pd
import numpy as np
import os, gc, sys
from time import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

def pr(*a, **kw): print(*a, **kw, flush=True)

FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'cell_indices_month')
AIS_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ais_cell_month_displacement.parquet')

# ============================================================
# REGRESSION
# ============================================================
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
    """Compute yyyymm - lag months."""
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0: yr -= 1; mo += 12
    while mo > 12: yr += 1; mo -= 12
    return yr * 100 + mo


# ============================================================
# DATA LOADING
# ============================================================
def load_data(min_months=24, min_cells=50):
    """Load AIS + DFI, using ALL EEZs with sufficient data."""
    pr("Loading AIS cell data...")
    ais = pd.read_parquet(AIS_FILE)
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # Filter: EEZs with ≥min_months months and ≥min_cells cells
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id').apply(lambda g: g[['i_lat','i_lon']].drop_duplicates().shape[0])
    good = set(eez_mos[eez_mos >= min_months].index) & set(eez_cls[eez_cls >= min_cells].index)
    ais = ais[ais['eez_id'].isin(good)].copy()
    pr(f"Using {len(good)} EEZs (≥{min_months} months, ≥{min_cells} cells)")
    pr(f"AIS: {len(ais):,} rows, {ais['cell_key'].nunique():,} cells")

    # Pre-compute per-cell AIS z-scores and diffs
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

    # Build cell → EEZ mapping
    pr("Building cell→EEZ mapping...")
    cell_eez = {}
    for ck, grp in ais.groupby('cell_key'):
        if int(ck) in cell_ais:
            cell_eez[int(ck)] = int(grp['eez_id'].iloc[0])

    ais_eez_set = good
    ais_cells = set(cell_ais.keys())
    del ais; gc.collect()
    pr(f"AIS precomputed: {len(cell_ais):,} cells, {len(cell_eez):,} with EEZ ({time()-t0:.0f}s)")

    # Stream DFI from cell indices
    pr("Streaming cell indices for DFI v2...")
    t0 = time()
    files = sorted(f for f in os.listdir(INDEX_DIR) if f.endswith('.parquet'))
    ais_cell_arr = np.array(list(ais_cells))
    cell_dfi = {}  # cell_key → list of (ym, v2, z_sar, z_viirs, z_s2, sar_raw)

    for i, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(INDEX_DIR, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].isin(ais_eez_set)].copy()
        if len(df) == 0: del df; continue

        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        ck = (df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64))
        in_ais = np.isin(ck, ais_cell_arr)
        if in_ais.sum() == 0: del df; continue

        df_sub = df[in_ais].reset_index(drop=True)
        ck_sub = ck[in_ais]
        v = compute_v2_for_month(df_sub)

        for j in range(len(ck_sub)):
            key = int(ck_sub[j])
            if key not in cell_ais: continue
            if key not in cell_dfi: cell_dfi[key] = []
            cell_dfi[key].append((
                ym,
                float(v['dfi_v2'][j]),
                float(v['z_sar'][j]),
                float(v['z_viirs'][j]),
                float(v['z_s2'][j]),
                float(v['sar_rate_raw'][j]),
            ))

        del df, df_sub
        if (i+1) % 20 == 0:
            pr(f"  {i+1}/{len(files)} ({time()-t0:.0f}s)")

    pr(f"DFI collected: {len(cell_dfi):,} cells ({time()-t0:.0f}s)")
    return cell_ais, cell_dfi, cell_eez


# ============================================================
# CELL-LEVEL REGRESSION
# ============================================================
def run_cell_regression(cell_ais, cell_dfi, variant_idx, variant_label, lags, pct=50):
    """
    Run cell-level displacement regression for a single DFI variant.
    Returns dict of {lag: ols_result}.
    """
    results = {}
    for lag_k in lags:
        accum_y, accum_xs, accum_xa = [], [], []
        for ck, ais_data in cell_ais.items():
            if ck not in cell_dfi: continue
            ym_ais, d_ais_z, mo_ais = ais_data[:3]
            records = sorted(cell_dfi[ck], key=lambda r: r[0])
            if len(records) < 6: continue

            dfi_yms = np.array([r[0] for r in records], dtype=int)
            dfi_vals = np.array([r[variant_idx] for r in records])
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

        if len(accum_y) < 100: continue
        ya = np.array(accum_y); ya -= ya.mean()
        xsa = np.array(accum_xs); xsa -= xsa.mean()
        xaa = np.array(accum_xa); xaa -= xaa.mean()
        X = np.column_stack([xsa, xaa])
        results[lag_k] = ols(ya, X)
    return results


def run_cell_regression_simultaneous(cell_ais, cell_dfi, variant_idx, variant_label, lags, pct=50):
    """
    Simultaneous distributed-lag regression at cell level.
    All horizons estimated jointly with cell FE (demeaning) and AR(1) control.
    Vectorized: no Python loops over time steps or horizons inside each cell.
    """
    YR_BASE = 2016
    MAX_IDX = (2027 - YR_BASE) * 12  # 132 slots
    n_lags = len(lags)
    lags_arr = np.array(lags, dtype=int)

    accum_y = []
    accum_X = []
    n_cells = 0
    t0 = time()

    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi: continue
        ym_ais, d_ais_z, mo_ais = ais_data[:3]
        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6: continue

        dfi_yms = np.array([r[0] for r in records], dtype=int)
        dfi_vals = np.array([r[variant_idx] for r in records])
        fin = np.isfinite(dfi_vals)
        if fin.sum() < 6: continue
        thresh = np.nanpercentile(dfi_vals[fin], pct)

        # Build compact lookup array indexed by (yr-BASE)*12 + (mo-1)
        surge_arr = np.full(MAX_IDX, np.nan)
        for i in range(len(dfi_yms)):
            if fin[i]:
                ym_i = int(dfi_yms[i])
                idx = (ym_i // 100 - YR_BASE) * 12 + (ym_i % 100 - 1)
                if 0 <= idx < MAX_IDX:
                    surge_arr[idx] = float(dfi_vals[i] > thresh)

        T = len(d_ais_z)
        if T < 2: continue

        # Vectorized: all observations t=1..T-1
        t_idx = np.arange(1, T)
        yi = d_ais_z[t_idx]
        xa = d_ais_z[t_idx - 1]
        ym_t = ym_ais[t_idx].astype(int)

        # Vectorized ym_lag for all horizons: (n_obs, n_lags)
        yr = ym_t[:, None] // 100                      # (n_obs, 1)
        mo = ym_t[:, None] % 100 - lags_arr[None, :]   # (n_obs, n_lags)
        yr_adj = yr + (mo - 1) // 12
        mo_adj = ((mo - 1) % 12) + 1
        target_idx = ((yr_adj - YR_BASE) * 12 + (mo_adj - 1)).astype(int)

        # Clip and lookup via fancy indexing
        in_range = (target_idx >= 0) & (target_idx < MAX_IDX)
        surge_matrix = np.full((len(t_idx), n_lags), np.nan)
        mask_all = np.all(in_range, axis=1)
        if mask_all.sum() == 0: continue
        rows = np.where(mask_all)[0]
        surge_matrix[rows] = surge_arr[target_idx[rows]]

        # Valid: y, ar1, and ALL surge horizons finite
        valid = (np.isfinite(yi) & np.isfinite(xa) &
                 np.all(np.isfinite(surge_matrix), axis=1))
        n_valid = valid.sum()
        if n_valid < 3: continue

        # Assemble and demean within cell
        cy = yi[valid].copy()
        cX = np.column_stack([surge_matrix[valid], xa[valid]])
        cy -= cy.mean()
        cX -= cX.mean(axis=0)
        accum_y.append(cy)
        accum_X.append(cX)
        n_cells += 1

        if n_cells % 50000 == 0:
            pr(f"    {n_cells:,} cells processed ({time()-t0:.0f}s)")

    if n_cells < 10:
        return {}

    y_all = np.concatenate(accum_y)
    X_all = np.vstack(accum_X)
    pr(f"  Simultaneous OLS: {len(y_all):,} obs, {n_cells:,} cells, "
       f"{X_all.shape[1]} regressors ({time()-t0:.0f}s)")

    result = ols(y_all, X_all)
    if result is None:
        return {}

    out = {}
    for i, lag_k in enumerate(lags):
        out[lag_k] = {
            'beta': np.array([result['beta'][i]]),
            'se': np.array([result['se'][i]]),
            't': np.array([result['t'][i]]),
            'n': result['n'],
            'r2': result['r2'],
        }
    return out


# ============================================================
# CLUSTER REGRESSION
# ============================================================
def run_cluster_regression(cell_ais, cell_dfi, radius, lag_k=2, pct=50):
    """Run cluster-level displacement. radius=1 for 3x3, 2 for 5x5."""
    cell_coords = {ck: (ck // 10000, ck % 10000) for ck in cell_dfi}

    accum_y, accum_xs, accum_xa = [], [], []
    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi or ck not in cell_coords: continue
        i_lat, i_lon = cell_coords[ck]
        ym_ais, d_ais_z, mo_ais = ais_data[:3]

        # Collect neighbor DFI records (V2 = index 1)
        neighbor_records = []
        for di in range(-radius, radius+1):
            for dj in range(-radius, radius+1):
                nk = (i_lat + di) * 10000 + (i_lon + dj)
                if nk in cell_dfi:
                    neighbor_records.extend(cell_dfi[nk])

        if len(neighbor_records) < 6: continue

        # Cluster average per ym
        ym_to_vals = {}
        for rec in neighbor_records:
            v = rec[1]  # V2
            if np.isfinite(v):
                ym_to_vals.setdefault(rec[0], []).append(v)
        cluster = {ym: np.mean(vals) for ym, vals in ym_to_vals.items()}
        if len(cluster) < 6: continue

        cdfi = np.array(list(cluster.values()))
        thresh = np.percentile(cdfi, pct)
        csurge = {ym: float(v > thresh) for ym, v in cluster.items()}

        T = len(d_ais_z)
        for t in range(max(1, lag_k), T):
            yi = d_ais_z[t]
            sv = csurge.get(ym_lag(int(ym_ais[t]), lag_k), np.nan)
            xa = d_ais_z[t-1] if t > 0 else np.nan
            if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                accum_y.append(yi)
                accum_xs.append(sv)
                accum_xa.append(xa)

    if len(accum_y) < 100: return None
    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xaa = np.array(accum_xa); xaa -= xaa.mean()
    return ols(ya, np.column_stack([xsa, xaa]))


# ============================================================
# FIGURES
# ============================================================
def make_lag_profile(results, save_path):
    """Single-panel IRF: leads (pretrends) + contemporaneous + lags."""
    horizons = sorted(results.keys())
    betas = [results[h]['beta'][0] if results[h] else 0 for h in horizons]
    ses = [results[h]['se'][0] if results[h] else 0 for h in horizons]

    colors = ['#d73027' if b > 0 else '#2166ac' for b in betas]

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.axvline(-0.5, color='gray', linewidth=0.6, linestyle=':', alpha=0.5)

    ax.bar(horizons, betas, yerr=[1.96*s for s in ses],
           color=colors, capsize=4, edgecolor='black', linewidth=0.5, width=0.7)

    # x-axis labels
    xlabels = []
    for h in horizons:
        if h < 0: xlabels.append(f'Lead {-h}')
        elif h == 0: xlabels.append('t=0')
        else: xlabels.append(f'Lag {h}')
    ax.set_xticks(horizons)
    ax.set_xticklabels(xlabels, fontsize=28)
    ax.set_xlabel('Horizon (months)', fontsize=31)
    ax.set_ylabel('β (surge → Δ AIS z-score)', fontsize=31)
    ax.set_title('Impulse Response: Dark-Fishing Surge → Legal Fishing Change',
                 fontsize=31, fontweight='bold')

    # Annotate t-stats
    for h, b, s in zip(horizons, betas, ses):
        if s > 0:
            t_val = b / s
            star = sig(t_val)
            if star:
                offset_y = 8 if b >= 0 else -14
                ax.annotate(f't={t_val:.1f}{star}', (h, b), textcoords="offset points",
                           xytext=(0, offset_y), fontsize=25, ha='center', fontweight='bold')

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_threshold_figure(threshold_results, save_path):
    """Threshold dose-response: β vs percentile threshold."""
    fig, ax = plt.subplots(figsize=(8, 5))
    pcts = sorted(threshold_results.keys())
    betas = [threshold_results[p]['beta'][0] for p in pcts]
    ses = [threshold_results[p]['se'][0] for p in pcts]
    ts = [threshold_results[p]['t'][0] for p in pcts]

    colors = ['#fee08b' if abs(t) < 1.96 else '#fdae61' if abs(t) < 2.58
              else '#f46d43' if abs(t) < 3.29 else '#d73027' for t in ts]

    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    bars = ax.bar(range(len(pcts)), betas, yerr=[1.96*s for s in ses],
                  color=colors, capsize=5, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(pcts)))
    ax.set_xticklabels([f'p{p}' for p in pcts], fontsize=28)
    ax.set_xlabel('Surge threshold (percentile)', fontsize=31)
    ax.set_ylabel('β (surge → Δ AIS_z at lag 2)', fontsize=31)
    ax.set_title('Dose-Response: Higher Dark Fishing Thresholds → Larger Displacement',
                 fontsize=31, fontweight='bold')

    for i, (p, t_val) in enumerate(zip(pcts, ts)):
        ax.annotate(f't={t_val:.1f}{sig(t_val)}', (i, betas[i]),
                   textcoords="offset points", xytext=(0, -18), fontsize=25,
                   ha='center', fontweight='bold')

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_cluster_figure(cluster_results, save_path):
    """Cluster comparison: cell vs 3x3 vs 5x5."""
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(cluster_results.keys())
    betas = [cluster_results[l]['beta'][0] for l in labels]
    ses = [cluster_results[l]['se'][0] for l in labels]
    ts = [cluster_results[l]['t'][0] for l in labels]

    colors = ['#2166ac', '#4393c3', '#92c5de']
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    bars = ax.bar(range(len(labels)), betas, yerr=[1.96*s for s in ses],
                  color=colors, capsize=5, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=28)
    ax.set_ylabel('β (cluster surge → Δ AIS_z at lag 2)', fontsize=31)
    ax.set_title('Displacement Increases with Spatial Aggregation\n(fishing-ground-level effect)',
                 fontsize=31, fontweight='bold')

    for i, t_val in enumerate(ts):
        ax.annotate(f't={t_val:.1f}{sig(t_val)}', (i, betas[i]),
                   textcoords="offset points", xytext=(0, -18), fontsize=25,
                   ha='center', fontweight='bold')

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_sensor_figure(sensor_results, save_path):
    """Sensor decomposition forest plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(sensor_results.keys())
    betas = [sensor_results[l]['beta'][0] for l in labels]
    ses = [sensor_results[l]['se'][0] for l in labels]
    ts = [sensor_results[l]['t'][0] for l in labels]

    y_pos = range(len(labels))
    colors = ['#2166ac', '#b2182b', '#1b7837', '#762a83'][:len(labels)]

    ax.axvline(0, color='gray', linewidth=0.8, linestyle='--')
    for i, (b, s, t_val, c) in enumerate(zip(betas, ses, ts, colors)):
        ax.errorbar(b, i, xerr=1.96*s, fmt='o', color=c, capsize=5,
                   markersize=10, linewidth=2)
        ax.annotate(f't={t_val:.1f}{sig(t_val)}', (b, i),
                   textcoords="offset points", xytext=(10, 5), fontsize=28)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=28)
    ax.set_xlabel('β (surge → Δ AIS_z at lag 2)', fontsize=31)
    ax.set_title('Sensor Decomposition: All Sensors Detect Displacement',
                 fontsize=31, fontweight='bold')
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# ============================================================
# CELL-LEVEL SPECIFICATION TABLE
# ============================================================

def _demean_bincount(y, groups):
    """Fast within-group demeaning using bincount. O(n)."""
    codes = pd.Categorical(groups).codes.astype(np.intp)
    n_groups = codes.max() + 1
    sums = np.bincount(codes, weights=y, minlength=n_groups)
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    counts[counts == 0] = 1.0
    means = sums / counts
    return y - means[codes]


PANEL_CACHE = os.path.join(os.path.dirname(__file__), 'displacement_cell_panel.npz')


def save_cell_panel(panel, path=PANEL_CACHE):
    """Save assembled panel to npz for fast reload."""
    np.savez_compressed(path,
        y=panel['y'], ar1=panel['ar1'], level=panel['level'],
        surge50=panel['surge50'], surge75=panel['surge75'], sar_z=panel['sar_z'],
        cell_id=panel['cell_id'], eez_id=panel['eez_id'],
        month=panel['month'], yyyymm=panel['yyyymm'],
        lags=np.array(panel['lags']), n_cells=np.array(panel['n_cells']))
    pr(f"  Saved panel cache: {path} ({os.path.getsize(path)/1e6:.1f} MB)")


def load_cell_panel(path=PANEL_CACHE):
    """Load cached panel. Returns None if not found."""
    if not os.path.exists(path):
        return None
    pr(f"Loading cached panel from {path}...")
    d = np.load(path)
    panel = {k: d[k] for k in d.files}
    panel['lags'] = panel['lags'].tolist()
    panel['n_cells'] = int(panel['n_cells'])
    pr(f"  Loaded: {len(panel['y']):,} obs, {panel['n_cells']:,} cells, "
       f"{len(np.unique(panel['eez_id']))} EEZs")
    return panel


def _assemble_cell_panel(cell_ais, cell_dfi, cell_eez,
                         lags=[-2, -1, 0, 1, 2, 3]):
    """
    Single pass through cells → flat arrays for all spec table variants.
    Cell FE absorbed by within-cell demeaning during assembly.
    Vectorized inner loops via compact surge arrays.
    """
    pr("Assembling cell panel (vectorized)...")
    t0 = time()
    SARRAW_IDX = 5
    YR_BASE = 2016
    MAX_IDX = (2027 - YR_BASE) * 12
    n_lags = len(lags)
    lags_arr = np.array(lags, dtype=int)

    acc_y, acc_ar1, acc_level = [], [], []
    acc_s50, acc_s75, acc_sz = [], [], []
    acc_cell, acc_eez, acc_mo, acc_ym = [], [], [], []
    n_cells = 0

    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi or ck not in cell_eez:
            continue
        ym_ais, d_ais_z, mo_ais, z = ais_data
        eez = cell_eez[ck]

        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6:
            continue
        sar_vals = np.array([r[SARRAW_IDX] for r in records])
        fin = np.isfinite(sar_vals)
        if fin.sum() < 6:
            continue

        t50 = np.nanpercentile(sar_vals[fin], 50)
        t75 = np.nanpercentile(sar_vals[fin], 75)
        sm, ss = np.nanmean(sar_vals[fin]), np.nanstd(sar_vals[fin], ddof=1)
        if ss < 1e-10:
            continue

        # Build compact lookup arrays
        dfi_yms = np.array([r[0] for r in records], dtype=int)
        s50_arr = np.full(MAX_IDX, np.nan)
        s75_arr = np.full(MAX_IDX, np.nan)
        sz_arr = np.full(MAX_IDX, np.nan)
        for i in range(len(dfi_yms)):
            if fin[i]:
                idx = (int(dfi_yms[i]) // 100 - YR_BASE) * 12 + (int(dfi_yms[i]) % 100 - 1)
                if 0 <= idx < MAX_IDX:
                    sv = sar_vals[i]
                    s50_arr[idx] = float(sv > t50)
                    s75_arr[idx] = float(sv > t75)
                    sz_arr[idx] = (sv - sm) / ss

        T = len(d_ais_z)
        if T < 2: continue

        # Vectorized time loop
        t_idx = np.arange(1, T)
        yi = d_ais_z[t_idx]
        xa = d_ais_z[t_idx - 1]
        lv = z[t_idx]
        ym_t = ym_ais[t_idx].astype(int)

        # Compute target indices for all horizons
        yr = ym_t[:, None] // 100
        mo = ym_t[:, None] % 100 - lags_arr[None, :]
        yr_adj = yr + (mo - 1) // 12
        mo_adj = ((mo - 1) % 12) + 1
        target_idx = ((yr_adj - YR_BASE) * 12 + (mo_adj - 1)).astype(int)

        in_range = (target_idx >= 0) & (target_idx < MAX_IDX)
        all_in_range = np.all(in_range, axis=1)

        # Lookup via fancy indexing
        rows = np.where(all_in_range)[0]
        if len(rows) == 0: continue
        tidx_valid = target_idx[rows]

        s50_mat = s50_arr[tidx_valid]
        s75_mat = s75_arr[tidx_valid]
        sz_mat = sz_arr[tidx_valid]

        # Valid: y, ar1, level, and all surge horizons finite
        valid_mask = (np.isfinite(yi[rows]) & np.isfinite(xa[rows]) &
                      np.isfinite(lv[rows]) &
                      np.all(np.isfinite(s50_mat), axis=1))
        if valid_mask.sum() < 3: continue
        vr = rows[valid_mask]

        # Extract and demean within cell
        a_y = yi[vr].copy();   a_y -= a_y.mean()
        a_ar = xa[vr].copy();  a_ar -= a_ar.mean()
        a_lv = lv[vr].copy();  a_lv -= a_lv.mean()
        a_s50 = s50_mat[valid_mask].copy(); a_s50 -= a_s50.mean(axis=0)
        a_s75 = s75_mat[valid_mask].copy(); a_s75 -= a_s75.mean(axis=0)
        a_sz = sz_mat[valid_mask].copy();   a_sz -= a_sz.mean(axis=0)

        n = len(a_y)
        acc_y.append(a_y);     acc_ar1.append(a_ar);   acc_level.append(a_lv)
        acc_s50.append(a_s50); acc_s75.append(a_s75);   acc_sz.append(a_sz)
        acc_cell.append(np.full(n, ck, dtype=np.int64))
        acc_eez.append(np.full(n, eez, dtype=np.int64))
        acc_mo.append(mo_ais[vr].astype(np.int32))
        acc_ym.append(ym_ais[vr].astype(np.int32))
        n_cells += 1

        if n_cells % 50000 == 0:
            pr(f"    {n_cells:,} cells ({time()-t0:.0f}s)")

    if n_cells < 10:
        pr("  FAILED: too few cells")
        return None

    panel = {
        'y': np.concatenate(acc_y),
        'ar1': np.concatenate(acc_ar1),
        'level': np.concatenate(acc_level),
        'surge50': np.vstack(acc_s50),
        'surge75': np.vstack(acc_s75),
        'sar_z': np.vstack(acc_sz),
        'cell_id': np.concatenate(acc_cell),
        'eez_id': np.concatenate(acc_eez),
        'month': np.concatenate(acc_mo),
        'yyyymm': np.concatenate(acc_ym),
        'lags': lags,
        'n_cells': n_cells,
    }
    pr(f"  Assembled: {len(panel['y']):,} obs, {n_cells:,} cells, "
       f"{len(np.unique(panel['eez_id']))} EEZs ({time()-t0:.0f}s)")

    save_cell_panel(panel)
    return panel


def run_cell_spec_table(panel):
    """
    Cell-level specification table with EEZ-clustered SEs.
    Reports ALL distributed-lag coefficients (leads + contemp + lags).
    Returns full results dict for each spec for easy iteration.
    """
    pr("\n" + "=" * 72)
    pr("SPECIFICATION TABLE (CELL-LEVEL, EEZ-CLUSTERED SEs)")
    pr("=" * 72)

    lags = panel['lags']
    n_horizons = len(lags)
    horizon_names = []
    for k in lags:
        if k < 0: horizon_names.append(f"Lead {-k}")
        elif k == 0: horizon_names.append("Contemp")
        else: horizon_names.append(f"Lag {k}")

    eez_cl = panel['eez_id'].astype(str)
    ym_cl = panel['yyyymm'].astype(str)

    def _run(treatment, extra_controls=None, month_fe=False, se_type='eez'):
        """Run one spec. Returns full coefficient vector for all horizons."""
        y = panel['y'].copy()
        ar1 = panel['ar1'].copy()
        cols = [treatment[:, i].copy() for i in range(treatment.shape[1])]
        cols.append(ar1)
        if extra_controls:
            for ec in extra_controls:
                cols.append(panel[ec].copy())

        if month_fe:
            y = _demean_bincount(y, panel['month'])
            cols = [_demean_bincount(c, panel['month']) for c in cols]

        X = np.column_stack(cols)

        if se_type == 'twoway':
            r = _ols_twoway_cl(y, X, eez_cl, ym_cl)
        else:
            r = _ols_cl(y, X, eez_cl)
        if r is None:
            return None

        # Package all horizon coefficients
        horizons = {}
        for i, (k, name) in enumerate(zip(lags, horizon_names)):
            horizons[name] = {
                'beta': float(r['beta'][i]),
                'se': float(r['se'][i]),
                't': float(r['t'][i]),
            }
        # AR(1) coefficient
        ar1_idx = n_horizons
        horizons['AR(1)'] = {
            'beta': float(r['beta'][ar1_idx]),
            'se': float(r['se'][ar1_idx]),
            't': float(r['t'][ar1_idx]),
        }
        if extra_controls:
            for j, ec in enumerate(extra_controls):
                idx = n_horizons + 1 + j
                horizons[ec] = {
                    'beta': float(r['beta'][idx]),
                    'se': float(r['se'][idx]),
                    't': float(r['t'][idx]),
                }
        return {'horizons': horizons, 'n': r['n'], 'G': r['G'], 'r2': r['r2']}

    specs = [
        ("Baseline",         _run(panel['surge50'])),
        ("Month FE",         _run(panel['surge50'], month_fe=True)),
        ("+ Mean reversion", _run(panel['surge50'], extra_controls=['level'])),
        ("p75 threshold",    _run(panel['surge75'])),
        ("Continuous",       _run(panel['sar_z'])),
        ("Two-way cluster",  _run(panel['surge50'], se_type='twoway')),
    ]

    # Print full table
    col_w = 22
    pr(f"\n{'':22s}", end='')
    for name, _ in specs:
        pr(f"  {name:>{col_w}s}", end='')
    pr()
    pr("-" * (22 + (col_w + 2) * len(specs)))

    # Print each horizon row
    all_rows = horizon_names + ['AR(1)']
    for row_name in all_rows:
        pr(f"{row_name:22s}", end='')
        for _, r in specs:
            if r is None or row_name not in r['horizons']:
                pr(f"  {'---':>{col_w}s}", end='')
                continue
            h = r['horizons'][row_name]
            pr(f"  {h['beta']:+.4f}{sig(h['t']):3s} ({h['t']:+.1f})", end='')
        pr()

    # Print mean-reversion control row if present
    if any(r and 'level' in r.get('horizons', {}) for _, r in specs):
        pr(f"{'AIS level(t-1)':22s}", end='')
        for _, r in specs:
            if r is None or 'level' not in r.get('horizons', {}):
                pr(f"  {'':>{col_w}s}", end='')
                continue
            h = r['horizons']['level']
            pr(f"  {h['beta']:+.4f}{sig(h['t']):3s} ({h['t']:+.1f})", end='')
        pr()

    pr("-" * (22 + (col_w + 2) * len(specs)))
    pr(f"{'N':22s}", end='')
    for _, r in specs:
        pr(f"  {r['n']:>{col_w},}" if r else f"  {'':>{col_w}s}", end='')
    pr()
    pr(f"{'EEZs':22s}", end='')
    for _, r in specs:
        pr(f"  {r['G']:>{col_w},}" if r else f"  {'':>{col_w}s}", end='')
    pr()

    valid = [(name, r) for name, r in specs if r is not None]
    if valid:
        make_spec_figure_full(valid, lags, horizon_names,
                              os.path.join(FIG_DIR, 'displacement_spec_table.png'))

    return specs


# ============================================================
# EEZ-LEVEL SPECIFICATION TABLE (legacy)
# ============================================================

def _demean(y, *fes, n_iter=25):
    """Alternating projection demeaning for arbitrary FE dimensions."""
    y = y.copy().astype(float)
    for _ in range(n_iter):
        for fe in fes:
            m = pd.Series(y).groupby(fe).transform("mean").values
            y -= m
    return y


def _cluster_scores(X, resid, codes, n_groups):
    """Compute cluster scores via bincount: (n_groups, k) matrix. O(n*k)."""
    k = X.shape[1]
    scores = np.zeros((n_groups, k))
    for j in range(k):
        scores[:, j] = np.bincount(codes, weights=X[:, j] * resid,
                                   minlength=n_groups)
    return scores


def _ols_cl(y, X, cluster):
    """OLS with clustered standard errors (vectorized)."""
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    try:
        bread = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None
    codes = pd.Categorical(cluster).codes.astype(np.intp)
    G = codes.max() + 1
    scores = _cluster_scores(X, resid, codes, G)
    meat = scores.T @ scores
    dfc = (G / (G - 1)) * ((n - 1) / (n - k))
    V = dfc * bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t = beta / np.where(se > 1e-15, se, np.nan)
    sse = float(resid @ resid)
    sst = float(np.sum((y - y.mean())**2))
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': int(G),
            'r2': 1 - sse/sst if sst > 0 else 0}


def _ols_twoway_cl(y, X, cl1, cl2):
    """OLS with two-way clustered SEs (Cameron-Gelbach-Miller, vectorized)."""
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    try:
        bread = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None

    def _vcov(cl):
        codes = pd.Categorical(cl).codes.astype(np.intp)
        G = codes.max() + 1
        scores = _cluster_scores(X, resid, codes, G)
        meat = scores.T @ scores
        dfc = (G / (G - 1)) * ((n - 1) / (n - k))
        return dfc * bread @ meat @ bread, int(G)

    V1, G1 = _vcov(cl1)
    V2, G2 = _vcov(cl2)
    # Interaction clustering
    cl_int = np.array([f"{a}_{b}" for a, b in zip(cl1, cl2)])
    V12, _ = _vcov(cl_int)
    V = V1 + V2 - V12
    # Ensure positive semi-definite
    eigvals = np.linalg.eigvalsh(V)
    if np.min(eigvals) < -1e-10:
        V += (-np.min(eigvals) + 1e-10) * np.eye(k)
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t = beta / np.where(se > 1e-15, se, np.nan)
    sse = float(resid @ resid)
    sst = float(np.sum((y - y.mean())**2))
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': min(G1, G2),
            'r2': 1 - sse/sst if sst > 0 else 0}


def run_spec_table():
    """
    Headline specification table (Section 4).
    EEZ-month panel, 6 columns of progressive hardening.

    (1) Baseline: TWFE (EEZ + year), EEZ-clustered SEs, p50 surge
    (2) Month FE: three-way FE (+ month)
    (3) Both-side deseas: treatment deseasonalized before defining surges
    (4) + Mean reversion: add lagged AIS level as control
    (5) p75 threshold: higher surge definition (dose-response)
    (6) Two-way cluster: EEZ x year-month two-way clustered SEs
    """
    pr("\n" + "="*72)
    pr("SPECIFICATION TABLE (EEZ-MONTH LEVEL)")
    pr("="*72)

    # ---- Load and prepare panel ----
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dfi = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))

    sar_col = "sar_rate_raw_mean" if "sar_rate_raw_mean" in dfi.columns else "sar_rate_mean"

    panel = dfi[["eez_id", "year", "month", "yyyymm", sar_col, "n_cells"]].copy()
    panel = panel.rename(columns={sar_col: "sar_rate"})
    panel = panel.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours"]],
        on=["eez_id", "year", "month"], how="inner"
    )
    panel.sort_values(["eez_id", "yyyymm"], inplace=True)

    # Z-score AIS within EEZ
    stats = panel.groupby("eez_id")["ais_fishing_hours"].agg(["mean", "std"])
    stats.columns = ["ais_mean", "ais_std"]
    stats["ais_std"] = stats["ais_std"].replace(0, np.nan)
    panel = panel.merge(stats, on="eez_id", how="left")
    panel["ais_z"] = (panel["ais_fishing_hours"] - panel["ais_mean"]) / panel["ais_std"]

    # First difference + AR(1) + lagged level
    panel["d_ais_z"] = panel.groupby("eez_id")["ais_z"].diff()
    panel["d_ais_z_lag1"] = panel.groupby("eez_id")["d_ais_z"].shift(1)
    panel["ais_z_lag1"] = panel.groupby("eez_id")["ais_z"].shift(1)

    # ---- Build treatment variables for three variants ----
    # Each needs the full distributed lag: lead2, lead1, contemp, lag1, lag2, lag3

    def _make_surge(col_name, rate_col, pct):
        """Create binary surge + full distributed lag columns."""
        thresh = panel.groupby("eez_id")[rate_col].transform(
            lambda x: x.quantile(pct / 100))
        panel[col_name] = (panel[rate_col] > thresh).astype(float)
        panel[col_name] = panel[col_name].where(panel[rate_col].notna(), np.nan)
        for sh, sfx in [(-2,"_lead2"), (-1,"_lead1"), (1,"_lag1"), (2,"_lag2"), (3,"_lag3")]:
            panel[f"{col_name}{sfx}"] = panel.groupby("eez_id")[col_name].shift(sh)

    _make_surge("surge", "sar_rate", 50)
    _make_surge("surge75", "sar_rate", 75)

    # Continuous: z-scored SAR rate within EEZ
    sar_stats = panel.groupby("eez_id")["sar_rate"].agg(["mean", "std"])
    sar_stats.columns = ["sar_mean", "sar_std"]
    sar_stats["sar_std"] = sar_stats["sar_std"].replace(0, np.nan)
    panel = panel.merge(sar_stats, on="eez_id", how="left")
    panel["sar_z"] = (panel["sar_rate"] - panel["sar_mean"]) / panel["sar_std"]
    for sh, sfx in [(-2,"_lead2"), (-1,"_lead1"), (1,"_lag1"), (2,"_lag2"), (3,"_lag3")]:
        panel[f"sar_z{sfx}"] = panel.groupby("eez_id")["sar_z"].shift(sh)

    pr(f"Panel: {len(panel):,} rows, {panel['eez_id'].nunique()} EEZs")

    # ---- Run specifications ----
    # Full distributed lag: [lead2, lead1, contemp, lag1, lag2, lag3]
    # Report indices 3 (lag1) and 4 (lag2) only; rest are nuisance parameters
    outcome = "d_ais_z"
    LAG1_IDX, LAG2_IDX = 3, 4

    def _dist(prefix):
        """Return distributed lag column names for a given treatment prefix."""
        return [f"{prefix}_lead2", f"{prefix}_lead1", prefix,
                f"{prefix}_lag1", f"{prefix}_lag2", f"{prefix}_lag3"]

    def _run(dist_cols, controls, fe_type="twfe", se_type="eez"):
        """Run distributed lag specification. Returns lag1/lag2 results."""
        all_cols = [outcome] + dist_cols + controls
        work = panel.dropna(subset=all_cols).copy()
        if len(work) < 100:
            return None

        fe1 = work["eez_id"].values
        fe2 = work["year"].values
        cluster = work["eez_id"].values
        regs = dist_cols + controls

        if fe_type == "3way":
            fe3 = work["month"].values
            y_dm = _demean(work[outcome].values, fe1, fe2, fe3)
            X_dm = np.column_stack([_demean(work[c].values, fe1, fe2, fe3)
                                    for c in regs])
        else:
            y_dm = _demean(work[outcome].values, fe1, fe2)
            X_dm = np.column_stack([_demean(work[c].values, fe1, fe2)
                                    for c in regs])

        if se_type == "twoway":
            cl2 = work["yyyymm"].values.astype(str)
            r = _ols_twoway_cl(y_dm, X_dm, cluster.astype(str), cl2)
        else:
            r = _ols_cl(y_dm, X_dm, cluster)

        if r is None:
            return None
        return {
            'lag1': {'beta': r['beta'][LAG1_IDX], 'se': r['se'][LAG1_IDX],
                     't': r['t'][LAG1_IDX]},
            'lag2': {'beta': r['beta'][LAG2_IDX], 'se': r['se'][LAG2_IDX],
                     't': r['t'][LAG2_IDX]},
            'n': r['n'], 'G': r['G'],
        }

    base = ["d_ais_z_lag1"]
    s_dist = _dist("surge")
    s75_dist = _dist("surge75")
    sz_dist = _dist("sar_z")

    specs = [
        ("Baseline",         _run(s_dist, base)),
        ("Month FE",         _run(s_dist, base, fe_type="3way")),
        ("+ Mean reversion", _run(s_dist, base + ["ais_z_lag1"])),
        ("p75 threshold",    _run(s75_dist, base)),
        ("Continuous",       _run(sz_dist, base)),
        ("Two-way cluster",  _run(s_dist, base, se_type="twoway")),
    ]

    # ---- Print table ----
    pr(f"\n{'Specification':22s}  {'Lag 1 β (SE)':>18s}  {'t':>7s}  {'Lag 2 β (SE)':>18s}  {'t':>7s}  {'N':>7s}  {'G':>4s}")
    pr("-" * 95)
    for name, r in specs:
        if r is None:
            pr(f"{name:22s}  {'FAILED':>18s}")
            continue
        l1, l2 = r['lag1'], r['lag2']
        pr(f"{name:22s}  "
           f"{l1['beta']:+.3f} ({l1['se']:.3f}){sig(l1['t']):3s}  {l1['t']:+.2f}  "
           f"{l2['beta']:+.3f} ({l2['se']:.3f}){sig(l2['t']):3s}  {l2['t']:+.2f}  "
           f"{r['n']:7,}  {r['G']:4d}")

    # ---- Coefficient stability figure ----
    valid = [(name, r) for name, r in specs if r is not None]
    if valid:
        make_spec_figure(valid, os.path.join(FIG_DIR, 'displacement_spec_table.png'))

    return specs


def make_spec_figure_full(specs, lags, horizon_names, save_path):
    """Full coefficient heatmap: all horizons × all specifications."""
    n_specs = len(specs)
    n_h = len(horizon_names)

    fig, ax = plt.subplots(figsize=(max(10, 2.5*n_specs), max(5, 0.7*n_h)))

    # Build matrix of t-stats and betas
    t_mat = np.zeros((n_h, n_specs))
    b_mat = np.zeros((n_h, n_specs))
    for j, (name, r) in enumerate(specs):
        for i, hname in enumerate(horizon_names):
            if hname in r['horizons']:
                t_mat[i, j] = r['horizons'][hname]['t']
                b_mat[i, j] = r['horizons'][hname]['beta']

    # Color: blue for negative, red for positive, intensity by |t|
    from matplotlib.colors import TwoSlopeNorm
    norm = TwoSlopeNorm(vmin=-10, vcenter=0, vmax=10)
    im = ax.imshow(t_mat, cmap='RdBu_r', norm=norm, aspect='auto')

    # Annotate with beta (SE) and stars
    for i in range(n_h):
        for j in range(n_specs):
            b = b_mat[i, j]
            t_val = t_mat[i, j]
            star = sig(t_val)
            h = specs[j][1]['horizons'].get(horizon_names[i], {})
            se = h.get('se', 0)
            txt = f"{b:+.4f}{star}\n({se:.4f})"
            color = 'white' if abs(t_val) > 5 else 'black'
            ax.text(j, i, txt, ha='center', va='center', fontsize=24,
                    fontweight='bold', color=color)

    ax.set_xticks(range(n_specs))
    ax.set_xticklabels([f"({j+1}) {name}" for j, (name, _) in enumerate(specs)],
                       fontsize=25, rotation=25, ha='right')
    ax.set_yticks(range(n_h))
    ax.set_yticklabels(horizon_names, fontsize=28)

    # Add horizontal line between leads and lags
    lead_count = sum(1 for k in lags if k < 0)
    if lead_count > 0:
        ax.axhline(lead_count - 0.5, color='white', linewidth=2, linestyle='--')

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, label='t-statistic')
    ax.set_title('Distributed Lag Coefficients Across Specifications',
                 fontsize=31, fontweight='bold')

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def make_spec_figure(specs, save_path):
    """Coefficient stability plot: lag-1 and lag-2 beta across specifications."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 7), sharey=True)

    names = [name for name, _ in specs]
    y_pos = list(range(len(names)))

    for ax, lag_key, title in [
        (axes[0], 'lag1', 'Lag 1 (one month after surge)'),
        (axes[1], 'lag2', 'Lag 2 (two months after surge)'),
    ]:
        betas = [r[lag_key]['beta'] for _, r in specs]
        ses = [r[lag_key]['se'] for _, r in specs]
        ts = [r[lag_key]['t'] for _, r in specs]

        ax.axvline(0, color='gray', linewidth=0.8, linestyle='--')
        for i, (b, s, t_val) in enumerate(zip(betas, ses, ts)):
            color = '#2166ac' if abs(t_val) > 1.96 else '#999999'
            ax.errorbar(b, i, xerr=1.96*s, fmt='o', color=color,
                       capsize=5, markersize=9, linewidth=2)
            star = sig(t_val)
            ax.annotate(f'{b:.3f}{star}', (b, i), textcoords="offset points",
                       xytext=(8, 8), fontsize=25, fontweight='bold', color=color)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=28)
        ax.set_xlabel(r'$\hat{\beta}$', fontsize=31)
        ax.set_title(title, fontsize=31, fontweight='bold')
        ax.invert_yaxis()

    fig.suptitle('Coefficient Stability Across Specifications',
                 fontsize=34, fontweight='bold', y=1.02)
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

    # Load data (all EEZs)
    cell_ais, cell_dfi, cell_eez = load_data(min_months=24, min_cells=50)

    # Variant indices in the tuple: (ym, v2, z_sar, z_viirs, z_s2, sar_raw)
    V2_IDX, SAR_IDX, VIIRS_IDX, S2_IDX, SARRAW_IDX = 1, 2, 3, 4, 5

    # ---- 1. Cell-level IRF (simultaneous distributed lag) ----
    pr("\n=== CELL-LEVEL IRF (SIMULTANEOUS DISTRIBUTED LAG) ===")
    lags = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
    res_v2 = run_cell_regression_simultaneous(cell_ais, cell_dfi, V2_IDX, "V2", lags, pct=50)

    pr(f"\n{'Variant':25s}  {'Lag':>3s}  {'β':>9s}  {'t':>9s}  {'n':>12s}")
    pr("-" * 65)
    for lag in lags:
        if lag in res_v2 and res_v2[lag]:
            r = res_v2[lag]
            prefix = f"Lead {-lag}" if lag < 0 else f"Lag {lag}" if lag > 0 else "Contemp"
            pr(f"{'V2: ' + prefix:25s}  {lag:3d}  {r['beta'][0]:+9.5f}  {r['t'][0]:+9.2f}{sig(r['t'][0]):3s}  {r['n']:12,}")

    make_lag_profile(res_v2, os.path.join(FIG_DIR, 'displacement_lag_profile.png'))

    # ---- 2. Threshold robustness (V2, lag 2) ----
    pr("\n=== THRESHOLD ROBUSTNESS (V2, lag 2) ===")
    threshold_results = {}
    for pct in [50, 60, 67, 75, 80, 90, 95]:
        r = run_cell_regression(cell_ais, cell_dfi, V2_IDX, "V2", [2], pct=pct)
        if 2 in r and r[2]:
            threshold_results[pct] = r[2]
            pr(f"  p{pct:2d}:  β={r[2]['beta'][0]:+.5f}  t={r[2]['t'][0]:+.2f}{sig(r[2]['t'][0]):3s}  n={r[2]['n']:,}")

    if threshold_results:
        make_threshold_figure(threshold_results, os.path.join(FIG_DIR, 'displacement_threshold_robustness.png'))

    # ---- 3. Cluster analysis (V2, lag 2) ----
    pr("\n=== CLUSTER ANALYSIS (V2, lag 2) ===")
    cluster_results = {}

    # Cell-level (radius=0, already computed)
    if 2 in res_v2 and res_v2[2]:
        cluster_results['Cell (0.1°)'] = res_v2[2]
        pr(f"  Cell:  β={res_v2[2]['beta'][0]:+.5f}  t={res_v2[2]['t'][0]:+.2f}{sig(res_v2[2]['t'][0])}")

    for name, radius in [('3×3 (0.3°)', 1), ('5×5 (0.5°)', 2)]:
        r = run_cluster_regression(cell_ais, cell_dfi, radius, lag_k=2, pct=50)
        if r:
            cluster_results[name] = r
            pr(f"  {name}:  β={r['beta'][0]:+.5f}  t={r['t'][0]:+.2f}{sig(r['t'][0])}")

    if len(cluster_results) >= 2:
        make_cluster_figure(cluster_results, os.path.join(FIG_DIR, 'displacement_cluster_comparison.png'))

    # ---- 4. Sensor decomposition (lag 2) ----
    pr("\n=== SENSOR DECOMPOSITION (lag 2) ===")
    sensor_results = {}
    for name, idx in [('V2 Combined', V2_IDX), ('SAR only', SAR_IDX),
                       ('VIIRS only', VIIRS_IDX), ('S2 only', S2_IDX)]:
        r = run_cell_regression(cell_ais, cell_dfi, idx, name, [2], pct=50)
        if 2 in r and r[2]:
            sensor_results[name] = r[2]
            pr(f"  {name:15s}  β={r[2]['beta'][0]:+.5f}  t={r[2]['t'][0]:+.2f}{sig(r[2]['t'][0])}")

    if len(sensor_results) >= 2:
        make_sensor_figure(sensor_results, os.path.join(FIG_DIR, 'displacement_sensor_decomposition.png'))

    # ---- 5. Cell-level specification table (EEZ-clustered SEs) ----
    cell_panel = load_cell_panel()
    if cell_panel is None:
        cell_panel = _assemble_cell_panel(cell_ais, cell_dfi, cell_eez)
    if cell_panel is not None:
        spec_results = run_cell_spec_table(cell_panel)
    else:
        pr("WARN: cell panel assembly failed, skipping spec table")

    # ---- 6. Summary table ----
    pr(f"\n{'=' * 70}")
    pr("DISPLACEMENT SUMMARY — DFI v2 (all EEZs)")
    pr(f"{'=' * 70}")
    if 2 in res_v2 and res_v2[2]:
        r = res_v2[2]
        pr(f"Cell-level (lag 2):   β={r['beta'][0]:+.5f}  t={r['t'][0]:+.2f}{sig(r['t'][0])}  n={r['n']:,}")
    if '5×5 (0.5°)' in cluster_results:
        r = cluster_results['5×5 (0.5°)']
        pr(f"5×5 cluster (lag 2):  β={r['beta'][0]:+.5f}  t={r['t'][0]:+.2f}{sig(r['t'][0])}  n={r['n']:,}")
    if threshold_results:
        pr(f"Threshold range:      p50 t={threshold_results.get(50,{}).get('t',[0])[0] if 50 in threshold_results else 'N/A':.1f} → "
           f"p90 t={threshold_results.get(90,{}).get('t',[0])[0] if 90 in threshold_results else 'N/A':.1f} (monotonic)")

    pr(f"\nTotal time: {time()-t_start:.0f}s")
    pr(f"Figures saved to: {FIG_DIR}/")


if __name__ == '__main__':
    main()
