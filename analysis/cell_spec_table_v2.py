#!/usr/bin/env python3
"""
Cell-level specification table using DFI v2 as treatment.
Caches the assembled panel to disk so re-runs are instant.

Usage:
    python3 analysis/cell_spec_table_v2.py          # full run (loads data + runs specs)
    python3 analysis/cell_spec_table_v2.py --cached  # reuse cached panel (instant)
"""
import numpy as np
import pandas as pd
import os, sys, gc
from time import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'analysis', 'output', 'cell_panel_v2_cache.npz')

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

def ym_lag(ym, lag):
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0: yr -= 1; mo += 12
    while mo > 12: yr += 1; mo -= 12
    return yr * 100 + mo


# ============================================================
# OLS with clustered SEs
# ============================================================
def _cluster_scores(X, resid, codes, n_groups):
    k = X.shape[1]
    scores = np.zeros((n_groups, k))
    for j in range(k):
        scores[:, j] = np.bincount(codes, weights=X[:, j] * resid, minlength=n_groups)
    return scores

def ols_cl(y, X, cluster):
    """OLS with one-way clustered SEs."""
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

def ols_twoway_cl(y, X, cl1, cl2):
    """OLS with two-way clustered SEs (Cameron-Gelbach-Miller)."""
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
    cl_int = np.array([f"{a}_{b}" for a, b in zip(cl1, cl2)])
    V12, _ = _vcov(cl_int)
    V = V1 + V2 - V12
    eigvals = np.linalg.eigvalsh(V)
    if np.min(eigvals) < -1e-10:
        V += (-np.min(eigvals) + 1e-10) * np.eye(k)
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t = beta / np.where(se > 1e-15, se, np.nan)
    sse = float(resid @ resid)
    sst = float(np.sum((y - y.mean())**2))
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': min(G1, G2),
            'r2': 1 - sse/sst if sst > 0 else 0}

def demean_bincount(y, groups):
    """Fast within-group demeaning using bincount."""
    codes = pd.Categorical(groups).codes.astype(np.intp)
    n_groups = codes.max() + 1
    sums = np.bincount(codes, weights=y, minlength=n_groups)
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    counts[counts == 0] = 1.0
    means = sums / counts
    return y - means[codes]


# ============================================================
# DATA LOADING + PANEL ASSEMBLY
# ============================================================
def load_and_assemble():
    """
    Load AIS + DFI data, assemble flat arrays for all treatment variants.
    Cell FE absorbed by within-cell demeaning.
    Returns dict of numpy arrays.
    """
    from index_redux.displacement import load_data
    cell_ais, cell_dfi, cell_eez = load_data(min_months=24, min_cells=50)

    # Indices in cell_dfi tuple: (ym, dfi_v2, z_sar, z_viirs, z_s2, sar_raw)
    V2_IDX, SAR_IDX, VIIRS_IDX, S2_IDX, SARRAW_IDX = 1, 2, 3, 4, 5
    LAGS = [-2, -1, 0, 1, 2, 3]

    pr("Assembling extended cell panel (DFI v2 + all sensors)...")
    t0 = time()

    # Accumulators
    acc = {k: [] for k in ['y', 'ar1', 'ar2', 'level',
                           'v2_50', 'v2_75', 'v2_90', 'v2_z',
                           'sar_50', 'viirs_50', 's2_50', 'sarraw_50',
                           'cell_id', 'eez_id', 'month', 'yyyymm', 'year',
                           'dist_shore']}

    # We need distance_to_shore from cell_indices — load a lookup
    pr("  Building distance-to-shore lookup...")
    idx_dir = os.path.join(ROOT, 'cell_indices_month')
    # Use one file to get shore distances (time-invariant)
    sample_file = sorted(f for f in os.listdir(idx_dir) if f.endswith('.parquet'))[0]
    shore_df = pd.read_parquet(
        os.path.join(idx_dir, sample_file),
        columns=['i_lat', 'i_lon', 'distance_to_shore_km']
    )
    shore_df['cell_key'] = shore_df['i_lat'].values.astype(np.int64) * 10000 + shore_df['i_lon'].values.astype(np.int64)
    shore_lookup = dict(zip(shore_df['cell_key'].values, shore_df['distance_to_shore_km'].values))
    del shore_df

    n_cells = 0
    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi or ck not in cell_eez:
            continue
        ym_ais, d_ais_z, mo_ais, z = ais_data
        eez = cell_eez[ck]
        dist = shore_lookup.get(ck, np.nan)

        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6:
            continue

        # Extract all variants
        dfi_yms = np.array([r[0] for r in records], dtype=int)
        v2_vals = np.array([r[V2_IDX] for r in records])
        sar_vals = np.array([r[SAR_IDX] for r in records])
        viirs_vals = np.array([r[VIIRS_IDX] for r in records])
        s2_vals = np.array([r[S2_IDX] for r in records])
        sarraw_vals = np.array([r[SARRAW_IDX] for r in records])

        # Per-cell thresholds for DFI v2
        fin_v2 = np.isfinite(v2_vals)
        if fin_v2.sum() < 6: continue
        t50_v2 = np.nanpercentile(v2_vals[fin_v2], 50)
        t75_v2 = np.nanpercentile(v2_vals[fin_v2], 75)
        t90_v2 = np.nanpercentile(v2_vals[fin_v2], 90)
        v2_m, v2_s = np.nanmean(v2_vals[fin_v2]), np.nanstd(v2_vals[fin_v2], ddof=1)
        if v2_s < 1e-10: continue

        # Per-cell thresholds for individual sensors
        def _thresh(vals):
            fin = np.isfinite(vals)
            if fin.sum() < 4: return np.nan
            return np.nanpercentile(vals[fin], 50)
        t50_sar = _thresh(sar_vals)
        t50_viirs = _thresh(viirs_vals)
        t50_s2 = _thresh(s2_vals)
        t50_sarraw = _thresh(sarraw_vals)

        # Build lookup: ym -> (v2_surge50, v2_surge75, v2_surge90, v2_z,
        #                       sar_surge50, viirs_surge50, s2_surge50, sarraw_surge50)
        lookup = {}
        for ym_val, v2, sar, viirs, s2, sarraw in zip(dfi_yms, v2_vals, sar_vals, viirs_vals, s2_vals, sarraw_vals):
            if not np.isfinite(v2): continue
            lookup[int(ym_val)] = (
                float(v2 > t50_v2),
                float(v2 > t75_v2),
                float(v2 > t90_v2),
                (v2 - v2_m) / v2_s,
                float(sar > t50_sar) if np.isfinite(sar) and np.isfinite(t50_sar) else np.nan,
                float(viirs > t50_viirs) if np.isfinite(viirs) and np.isfinite(t50_viirs) else np.nan,
                float(s2 > t50_s2) if np.isfinite(s2) and np.isfinite(t50_s2) else np.nan,
                float(sarraw > t50_sarraw) if np.isfinite(sarraw) and np.isfinite(t50_sarraw) else np.nan,
            )

        T = len(d_ais_z)
        # Per-cell accumulators
        cy, car1, car2, clv = [], [], [], []
        cv2_50, cv2_75, cv2_90, cv2_z = [], [], [], []
        csar, cviirs, cs2, csarraw = [], [], [], []
        cmo, cym, cyr = [], [], []

        for t in range(2, T):  # start at 2 to allow AR(2)
            yi = d_ais_z[t]
            xa1 = d_ais_z[t - 1]
            xa2 = d_ais_z[t - 2]
            lv = z[t]
            if not (np.isfinite(yi) and np.isfinite(xa1) and np.isfinite(xa2) and np.isfinite(lv)):
                continue

            # Gather all lag horizons
            ok = True
            r_v2_50, r_v2_75, r_v2_90, r_v2_z = [], [], [], []
            r_sar, r_viirs, r_s2, r_sarraw = [], [], [], []
            for lag_k in LAGS:
                vals = lookup.get(ym_lag(int(ym_ais[t]), lag_k))
                if vals is None:
                    ok = False; break
                r_v2_50.append(vals[0])
                r_v2_75.append(vals[1])
                r_v2_90.append(vals[2])
                r_v2_z.append(vals[3])
                r_sar.append(vals[4])
                r_viirs.append(vals[5])
                r_s2.append(vals[6])
                r_sarraw.append(vals[7])
            if not ok: continue

            cy.append(yi); car1.append(xa1); car2.append(xa2); clv.append(lv)
            cv2_50.append(r_v2_50); cv2_75.append(r_v2_75)
            cv2_90.append(r_v2_90); cv2_z.append(r_v2_z)
            csar.append(r_sar); cviirs.append(r_viirs)
            cs2.append(r_s2); csarraw.append(r_sarraw)
            cmo.append(int(mo_ais[t]))
            cym.append(int(ym_ais[t]))
            cyr.append(int(ym_ais[t]) // 100)

        if len(cy) < 3: continue

        # Within-cell demeaning (absorbs cell FE)
        a_y = np.array(cy);     a_y -= a_y.mean()
        a_ar1 = np.array(car1); a_ar1 -= a_ar1.mean()
        a_ar2 = np.array(car2); a_ar2 -= a_ar2.mean()
        a_lv = np.array(clv);   a_lv -= a_lv.mean()

        a_v2_50 = np.array(cv2_50);     a_v2_50 -= a_v2_50.mean(axis=0)
        a_v2_75 = np.array(cv2_75);     a_v2_75 -= a_v2_75.mean(axis=0)
        a_v2_90 = np.array(cv2_90);     a_v2_90 -= a_v2_90.mean(axis=0)
        a_v2_z  = np.array(cv2_z);      a_v2_z  -= a_v2_z.mean(axis=0)
        a_sar   = np.array(csar);       a_sar   -= np.nanmean(a_sar, axis=0)
        a_viirs = np.array(cviirs);     a_viirs -= np.nanmean(a_viirs, axis=0)
        a_s2    = np.array(cs2);        a_s2    -= np.nanmean(a_s2, axis=0)
        a_sarraw = np.array(csarraw);   a_sarraw -= np.nanmean(a_sarraw, axis=0)

        n = len(a_y)
        acc['y'].append(a_y)
        acc['ar1'].append(a_ar1)
        acc['ar2'].append(a_ar2)
        acc['level'].append(a_lv)
        acc['v2_50'].append(a_v2_50)
        acc['v2_75'].append(a_v2_75)
        acc['v2_90'].append(a_v2_90)
        acc['v2_z'].append(a_v2_z)
        acc['sar_50'].append(a_sar)
        acc['viirs_50'].append(a_viirs)
        acc['s2_50'].append(a_s2)
        acc['sarraw_50'].append(a_sarraw)
        acc['cell_id'].append(np.full(n, ck, dtype=np.int64))
        acc['eez_id'].append(np.full(n, eez, dtype=np.int64))
        acc['month'].append(np.array(cmo, dtype=np.int32))
        acc['yyyymm'].append(np.array(cym, dtype=np.int32))
        acc['year'].append(np.array(cyr, dtype=np.int32))
        acc['dist_shore'].append(np.full(n, dist))
        n_cells += 1

    # Concatenate
    panel = {}
    for k in acc:
        if len(acc[k]) == 0:
            pr(f"  WARNING: no data for {k}")
            return None
        if acc[k][0].ndim == 2:
            panel[k] = np.vstack(acc[k])
        else:
            panel[k] = np.concatenate(acc[k])
    panel['n_cells'] = n_cells
    panel['lags'] = np.array(LAGS)

    pr(f"  Assembled: {len(panel['y']):,} obs, {n_cells:,} cells, "
       f"{len(np.unique(panel['eez_id']))} EEZs ({time()-t0:.0f}s)")

    del cell_ais, cell_dfi, cell_eez; gc.collect()
    return panel


def save_panel(panel, path):
    """Save panel dict as npz."""
    pr(f"Saving panel to {path}...")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path,
        y=panel['y'], ar1=panel['ar1'], ar2=panel['ar2'], level=panel['level'],
        v2_50=panel['v2_50'], v2_75=panel['v2_75'], v2_90=panel['v2_90'], v2_z=panel['v2_z'],
        sar_50=panel['sar_50'], viirs_50=panel['viirs_50'], s2_50=panel['s2_50'],
        sarraw_50=panel['sarraw_50'],
        cell_id=panel['cell_id'], eez_id=panel['eez_id'],
        month=panel['month'], yyyymm=panel['yyyymm'], year=panel['year'],
        dist_shore=panel['dist_shore'],
        lags=panel['lags'],
        n_cells=np.array([panel['n_cells']]),
    )
    sz = os.path.getsize(path) / 1e6
    pr(f"  Saved: {sz:.1f} MB")


def load_panel(path):
    """Load cached panel."""
    pr(f"Loading cached panel from {path}...")
    t0 = time()
    d = np.load(path, allow_pickle=False)
    panel = {k: d[k] for k in d.files}
    panel['n_cells'] = int(panel['n_cells'][0])
    pr(f"  Loaded: {len(panel['y']):,} obs, {panel['n_cells']:,} cells, "
       f"{len(np.unique(panel['eez_id']))} EEZs ({time()-t0:.1f}s)")
    return panel


# ============================================================
# RUN ALL SPECIFICATIONS
# ============================================================
def run_specs(panel):
    """Run the full battery of specifications."""
    lags = panel['lags']
    LAG1_IDX = list(lags).index(1)
    LAG2_IDX = list(lags).index(2)

    eez_cl = panel['eez_id'].astype(str)
    ym_cl = panel['yyyymm'].astype(str)

    def _run(treatment, extra_cols=None, month_fe=False, year_fe=False,
             se_type='eez', mask=None, label=""):
        """
        Run one distributed-lag spec.
        treatment: (N, n_horizons) array
        extra_cols: list of (N,) arrays to add as controls
        mask: boolean array to subset observations
        """
        y = panel['y'].copy()
        ar1 = panel['ar1'].copy()
        treat = treatment.copy()

        if mask is not None:
            y = y[mask]; ar1 = ar1[mask]; treat = treat[mask]
            ec = [panel[c][mask].copy() for c in extra_cols] if extra_cols else []
            cl_eez = eez_cl[mask]
            cl_ym = ym_cl[mask]
            mo = panel['month'][mask]
            yr = panel['year'][mask]
        else:
            ec = [panel[c].copy() for c in extra_cols] if extra_cols else []
            cl_eez = eez_cl
            cl_ym = ym_cl
            mo = panel['month']
            yr = panel['year']

        # Drop rows with NaN in treatment (sensor-specific)
        valid = np.all(np.isfinite(treat), axis=1) & np.isfinite(y) & np.isfinite(ar1)
        for e in ec:
            valid &= np.isfinite(e)
        if valid.sum() < 100:
            return None
        y = y[valid]; ar1 = ar1[valid]; treat = treat[valid]
        ec = [e[valid] for e in ec]
        cl_eez = cl_eez[valid]; cl_ym = cl_ym[valid]
        mo = mo[valid]; yr = yr[valid]

        cols = [treat[:, i] for i in range(treat.shape[1])]
        cols.append(ar1)
        for e in ec:
            cols.append(e)

        if month_fe:
            y = demean_bincount(y, mo)
            cols = [demean_bincount(c, mo) for c in cols]
        if year_fe:
            y = demean_bincount(y, yr)
            cols = [demean_bincount(c, yr) for c in cols]

        X = np.column_stack(cols)

        if se_type == 'twoway':
            r = ols_twoway_cl(y, X, cl_eez, cl_ym)
        else:
            r = ols_cl(y, X, cl_eez)

        if r is None:
            return None
        return {
            'lag1_beta': r['beta'][LAG1_IDX], 'lag1_se': r['se'][LAG1_IDX], 'lag1_t': r['t'][LAG1_IDX],
            'lag2_beta': r['beta'][LAG2_IDX], 'lag2_se': r['se'][LAG2_IDX], 'lag2_t': r['t'][LAG2_IDX],
            'n': r['n'], 'G': r['G'], 'r2': r['r2'],
        }

    # ---- Specification battery ----
    pr("\n" + "=" * 110)
    pr("CELL-LEVEL SPECIFICATION TABLE (DFI v2 TREATMENT, EEZ-CLUSTERED SEs)")
    pr("=" * 110)

    # Masks for subsamples
    offshore = panel['dist_shore'] > 100
    coastal = panel['dist_shore'] <= 100
    n_offshore = offshore.sum()
    n_coastal = coastal.sum()
    pr(f"Offshore (>100km): {n_offshore:,} obs | Coastal (<=100km): {n_coastal:,} obs")

    specs = []

    # --- Panel A: Treatment definition ---
    specs.append(("A. Treatment definition", None, None))
    specs.append(("  (1) DFI v2, p50 baseline",
                  _run(panel['v2_50'])))
    specs.append(("  (2) DFI v2, p75 threshold",
                  _run(panel['v2_75'])))
    specs.append(("  (3) DFI v2, p90 threshold",
                  _run(panel['v2_90'])))
    specs.append(("  (4) DFI v2, continuous",
                  _run(panel['v2_z'])))
    specs.append(("  (5) SAR z-score, p50",
                  _run(panel['sar_50'])))
    specs.append(("  (6) VIIRS z-score, p50",
                  _run(panel['viirs_50'])))
    specs.append(("  (7) S2 z-score, p50",
                  _run(panel['s2_50'])))
    specs.append(("  (8) SAR rate (raw), p50",
                  _run(panel['sarraw_50'])))

    # --- Panel B: Controls and FE ---
    specs.append(("B. Controls & FE", None, None))
    specs.append(("  (9)  + Month FE",
                  _run(panel['v2_50'], month_fe=True)))
    specs.append(("  (10) + Year FE",
                  _run(panel['v2_50'], year_fe=True)))
    specs.append(("  (11) + Month + Year FE",
                  _run(panel['v2_50'], month_fe=True, year_fe=True)))
    specs.append(("  (12) + Mean reversion",
                  _run(panel['v2_50'], extra_cols=['level'])))
    specs.append(("  (13) + AR(2) control",
                  _run(panel['v2_50'], extra_cols=['ar2'])))
    specs.append(("  (14) + Mean rev + Month FE",
                  _run(panel['v2_50'], extra_cols=['level'], month_fe=True)))

    # --- Panel C: Inference ---
    specs.append(("C. Inference", None, None))
    specs.append(("  (15) Two-way cluster (EEZ×mo)",
                  _run(panel['v2_50'], se_type='twoway')))

    # --- Panel D: Subsamples ---
    specs.append(("D. Subsamples", None, None))
    specs.append(("  (16) Offshore only (>100km)",
                  _run(panel['v2_50'], mask=offshore)))
    specs.append(("  (17) Coastal only (<=100km)",
                  _run(panel['v2_50'], mask=coastal)))

    # Dose-response with continuous treatment on subsamples
    specs.append(("  (18) Continuous, offshore",
                  _run(panel['v2_z'], mask=offshore)))
    specs.append(("  (19) Continuous, coastal",
                  _run(panel['v2_z'], mask=coastal)))

    # --- Panel E: Sensor + threshold interactions ---
    specs.append(("E. Sensor robustness (+ mean rev)", None, None))
    specs.append(("  (20) SAR p50 + mean rev",
                  _run(panel['sar_50'], extra_cols=['level'])))
    specs.append(("  (21) VIIRS p50 + mean rev",
                  _run(panel['viirs_50'], extra_cols=['level'])))
    specs.append(("  (22) S2 p50 + mean rev",
                  _run(panel['s2_50'], extra_cols=['level'])))
    specs.append(("  (23) DFI v2 p75 + mean rev",
                  _run(panel['v2_75'], extra_cols=['level'])))

    # --- Print results ---
    pr(f"\n{'Specification':38s}  {'Lag 1 β':>9s} {'(SE)':>9s} {'t':>7s}  "
       f"{'Lag 2 β':>9s} {'(SE)':>9s} {'t':>7s}  {'N':>10s} {'G':>5s} {'R²':>6s}")
    pr("-" * 120)

    results_rows = []
    for name, r, *_ in specs:
        if r is None and len(_) == 0 and not name.startswith(" "):
            # Section header
            pr(f"\n{name}")
            pr("-" * 120)
            continue
        if r is None:
            pr(f"{name:38s}  {'---':>9s}")
            continue
        pr(f"{name:38s}  "
           f"{r['lag1_beta']:+9.5f} ({r['lag1_se']:.5f}){sig(r['lag1_t']):3s}  "
           f"{r['lag2_beta']:+9.5f} ({r['lag2_se']:.5f}){sig(r['lag2_t']):3s}  "
           f"{r['n']:10,} {r['G']:5d} {r['r2']:.4f}")
        results_rows.append({
            'spec': name.strip(),
            'lag1_beta': r['lag1_beta'], 'lag1_se': r['lag1_se'], 'lag1_t': r['lag1_t'],
            'lag2_beta': r['lag2_beta'], 'lag2_se': r['lag2_se'], 'lag2_t': r['lag2_t'],
            'n': r['n'], 'G': r['G'], 'r2': r['r2'],
        })

    # Save results
    if results_rows:
        out = pd.DataFrame(results_rows)
        out_path = os.path.join(ROOT, 'analysis', 'output', 'cell_spec_table_v2.parquet')
        out.to_parquet(out_path, index=False)
        pr(f"\nSaved results: {out_path}")

        # Also print a compact summary
        pr("\n" + "=" * 80)
        pr("COMPACT SUMMARY: All lag-2 coefficients")
        pr("=" * 80)
        for _, row in out.iterrows():
            pr(f"  {row['spec']:36s}  β₂={row['lag2_beta']:+.5f}  t={row['lag2_t']:+.2f}{sig(row['lag2_t']):3s}")

    return specs


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    t_start = time()
    os.makedirs(os.path.join(ROOT, 'analysis', 'output'), exist_ok=True)

    use_cache = '--cached' in sys.argv

    if use_cache and os.path.exists(CACHE):
        panel = load_panel(CACHE)
    else:
        panel = load_and_assemble()
        if panel is None:
            pr("FAILED: Could not assemble panel")
            sys.exit(1)
        save_panel(panel, CACHE)

    run_specs(panel)
    pr(f"\nTotal time: {time()-t_start:.0f}s")
