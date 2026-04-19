#!/usr/bin/env python3
"""
Full coefficient table for cell-level displacement (offshore >100km).
Reports all distributed lag coefficients across 8 specifications.
Uses cached panel — runs in ~3 minutes.
"""
import numpy as np, pandas as pd, os, sys
from time import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'analysis', 'output', 'cell_panel_v2_cache.npz')

t0 = time()
d = np.load(CACHE, allow_pickle=False)
panel = {k: d[k] for k in d.files}

# Offshore only (>100km, matching Section 2 Step 6)
offshore = panel['dist_shore'] > 100
for k in panel:
    if k in ('n_cells', 'lags'): continue
    if panel[k].ndim == 2: panel[k] = panel[k][offshore]
    elif panel[k].ndim == 1: panel[k] = panel[k][offshore]

n_cells = len(np.unique(panel['cell_id']))
n_eez = len(np.unique(panel['eez_id']))
N = len(panel['y'])
print(f'Panel: {N:,} obs, {n_cells:,} cells, {n_eez} EEZs (offshore >100km)', flush=True)


# ============================================================
# OLS with clustered SEs
# ============================================================
def _cscores(X, resid, codes, ng):
    k = X.shape[1]
    s = np.zeros((ng, k))
    for j in range(k):
        s[:, j] = np.bincount(codes, weights=X[:, j] * resid, minlength=ng)
    return s

def ols_cl(y, X, cluster):
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    try:
        bread = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None
    codes = pd.Categorical(cluster).codes.astype(np.intp)
    G = codes.max() + 1
    scores = _cscores(X, resid, codes, G)
    meat = scores.T @ scores
    dfc = (G / (G - 1)) * ((n - 1) / (n - k))
    V = dfc * bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t = beta / np.where(se > 1e-15, se, np.nan)
    sse = float(resid @ resid)
    sst = float(np.sum((y - y.mean())**2))
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': int(G),
            'r2': 1 - sse / sst if sst > 0 else 0}

def ols_twoway(y, X, cl1, cl2):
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
        sc = _cscores(X, resid, codes, G)
        meat = sc.T @ sc
        dfc = (G / (G - 1)) * ((n - 1) / (n - k))
        return dfc * bread @ meat @ bread, int(G)
    V1, G1 = _vcov(cl1)
    V2, G2 = _vcov(cl2)
    cl_int = np.array([f'{a}_{b}' for a, b in zip(cl1, cl2)])
    V12, _ = _vcov(cl_int)
    V = V1 + V2 - V12
    ev = np.linalg.eigvalsh(V)
    if np.min(ev) < -1e-10:
        V += (-np.min(ev) + 1e-10) * np.eye(k)
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t = beta / np.where(se > 1e-15, se, np.nan)
    sse = float(resid @ resid)
    sst = float(np.sum((y - y.mean())**2))
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': min(G1, G2),
            'r2': 1 - sse / sst if sst > 0 else 0}

def demean(y, g):
    codes = pd.Categorical(g).codes.astype(np.intp)
    ng = codes.max() + 1
    s = np.bincount(codes, weights=y, minlength=ng)
    c = np.bincount(codes, minlength=ng).astype(float)
    c[c == 0] = 1.0
    return y - (s / c)[codes]

def sig(t):
    return '***' if abs(t) > 3.29 else '** ' if abs(t) > 2.58 else '*  ' if abs(t) > 1.96 else '   '


# ============================================================
# Run specifications
# ============================================================
eez_cl = panel['eez_id'].astype(str)
ym_cl = panel['yyyymm'].astype(str)

def run(treat_key, month_fe=False, se_type='eez'):
    y = panel['y'].copy()
    ar1 = panel['ar1'].copy()
    treat = panel[treat_key].copy()
    mo = panel['month']
    cl_e, cl_y = eez_cl, ym_cl

    valid = np.all(np.isfinite(treat), axis=1) & np.isfinite(y) & np.isfinite(ar1)
    if valid.sum() < 100:
        return None
    y = y[valid]; ar1 = ar1[valid]; treat = treat[valid]
    mo = mo[valid]; cl_e = cl_e[valid]; cl_y = cl_y[valid]

    cols = [treat[:, i] for i in range(treat.shape[1])]
    cols.append(ar1)
    if month_fe:
        y = demean(y, mo)
        cols = [demean(c, mo) for c in cols]
    X = np.column_stack(cols)

    if se_type == 'twoway':
        return ols_twoway(y, X, cl_e, cl_y)
    return ols_cl(y, X, cl_e)


# 8 specifications
spec_keys = ['(1)', '(2)', '(3)', '(4)', '(5)', '(6)', '(7)', '(8)']
spec_meta = {
    '(1)': {'label': 'Baseline',       'treat': 'v2_50',     'mfe': False, 'se': 'eez',
            'type': 'binary', 'pctile': 'p50', 'dfi': 'DFI v2', 'cluster': 'EEZ', 'mofe': ''},
    '(2)': {'label': 'p75',            'treat': 'v2_75',     'mfe': False, 'se': 'eez',
            'type': 'binary', 'pctile': 'p75', 'dfi': 'DFI v2', 'cluster': 'EEZ', 'mofe': ''},
    '(3)': {'label': 'p90',            'treat': 'v2_90',     'mfe': False, 'se': 'eez',
            'type': 'binary', 'pctile': 'p90', 'dfi': 'DFI v2', 'cluster': 'EEZ', 'mofe': ''},
    '(4)': {'label': 'Continuous',     'treat': 'v2_z',      'mfe': False, 'se': 'eez',
            'type': 'contin.', 'pctile': '---', 'dfi': 'DFI v2', 'cluster': 'EEZ', 'mofe': ''},
    '(5)': {'label': '+ Month FE',     'treat': 'v2_50',     'mfe': True,  'se': 'eez',
            'type': 'binary', 'pctile': 'p50', 'dfi': 'DFI v2', 'cluster': 'EEZ', 'mofe': 'Y'},
    '(6)': {'label': '2-way clust.',   'treat': 'v2_50',     'mfe': False, 'se': 'twoway',
            'type': 'binary', 'pctile': 'p50', 'dfi': 'DFI v2', 'cluster': 'EEZ x mo', 'mofe': ''},
    '(7)': {'label': 'SAR z-score',    'treat': 'sar_50',    'mfe': False, 'se': 'eez',
            'type': 'binary', 'pctile': 'p50', 'dfi': 'SAR z', 'cluster': 'EEZ', 'mofe': ''},
    '(8)': {'label': 'SAR raw rate',   'treat': 'sarraw_50', 'mfe': False, 'se': 'eez',
            'type': 'binary', 'pctile': 'p50', 'dfi': 'SAR raw', 'cluster': 'EEZ', 'mofe': ''},
}

results = {}
for key in spec_keys:
    m = spec_meta[key]
    r = run(m['treat'], month_fe=m['mfe'], se_type=m['se'])
    results[key] = r
    status = f"n={r['n']:,}, G={r['G']}" if r else "FAILED"
    print(f"  {key} {m['label']:15s} {status}", flush=True)


# ============================================================
# Print table
# ============================================================
var_names = ['Lead 2', 'Lead 1', 'Contemporaneous', 'Lag 1', 'Lag 2', 'Lag 3', 'AR(1)']

W = 16  # column width

print()
print('=' * 150)
print('TABLE: Cell-Level Displacement — Full Distributed Lag')
print('Dependent variable: d(AIS z-score). Offshore cells only (>100 km from shore).')
print('Cell fixed effects absorbed by within-cell demeaning. EEZ-clustered SEs unless noted.')
print('=' * 150)

# Header
hdr1 = f'{"":20s}'
hdr2 = f'{"":20s}'
for key in spec_keys:
    m = spec_meta[key]
    hdr1 += f'{key:>{W}s}'
    hdr2 += f'{m["label"]:>{W}s}'
print(hdr1)
print(hdr2)
print('-' * 150)

# Coefficients
for i, vn in enumerate(var_names):
    # Beta row
    line_b = f'{vn:20s}'
    line_se = f'{"":20s}'
    for key in spec_keys:
        r = results[key]
        if r is None:
            line_b += f'{"---":>{W}s}'
            line_se += f'{"":>{W}s}'
        else:
            b, se, t = r['beta'][i], r['se'][i], r['t'][i]
            stars = sig(t)
            line_b += f'{b:>+{W-6}.4f}{stars}   '
            line_se += f'{"(" + f"{se:.4f}" + ")":>{W-3}s}   '
    print(line_b)
    print(line_se)
    # Extra spacing after groups
    if vn == 'Contemporaneous' or vn == 'Lag 3':
        print()

# Footer
print('-' * 150)
for label_fn, fn in [
    ('Observations', lambda r: f'{r["n"]:>,}' if r else '---'),
    ('Cells', lambda r: '---'),  # placeholder
    ('EEZ clusters', lambda r: f'{r["G"]:>d}' if r else '---'),
    ('R-squared', lambda r: f'{r["r2"]:.4f}' if r else '---'),
]:
    line = f'{label_fn:20s}'
    for key in spec_keys:
        r = results[key]
        line += f'{fn(r):>{W}s}'
    print(line)

print()
# Feature rows
for feat_name, feat_key in [
    ('Cell FE', None),
    ('Month FE', 'mofe'),
    ('Treatment', 'type'),
    ('Surge percentile', 'pctile'),
    ('DFI measure', 'dfi'),
    ('SE clustering', 'cluster'),
]:
    line = f'{feat_name:20s}'
    for key in spec_keys:
        if feat_name == 'Cell FE':
            line += f'{"Y":>{W}s}'
        else:
            line += f'{spec_meta[key][feat_key]:>{W}s}'
    print(line)

# ---- Save all coefficients to parquet ----
rows = []
for key in spec_keys:
    r = results[key]
    if r is None:
        continue
    m = spec_meta[key]
    for i, vn in enumerate(var_names):
        rows.append({
            'spec': key,
            'spec_label': m['label'],
            'variable': vn,
            'coef_idx': i,
            'beta': float(r['beta'][i]),
            'se': float(r['se'][i]),
            't': float(r['t'][i]),
            'n': r['n'],
            'G': r['G'],
            'r2': r['r2'],
            'treatment_type': m['type'],
            'surge_pctile': m['pctile'],
            'dfi_measure': m['dfi'],
            'se_clustering': m['cluster'],
            'month_fe': m['mfe'],
        })

out = pd.DataFrame(rows)
out_path = os.path.join(ROOT, 'analysis', 'output', 'cell_spec_table_v2_full.parquet')
out.to_parquet(out_path, index=False)
print(f'\nSaved: {out_path} ({len(out)} rows)')
print(f'Total time: {time() - t0:.1f}s')
