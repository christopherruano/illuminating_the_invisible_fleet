#!/usr/bin/env python3
"""
Run displacement ocean-controls regressions on the FULL 191-EEZ sample
(same panel as the main spec table), not the 33-EEZ restricted sample.

Specs:
  (1) Baseline distributed lag (same as Table 1 col 1)
  (2) Baseline + CHL anomaly
  (3) Baseline + lagged AIS level (mean reversion)
  (4) Baseline + CHL anomaly + lagged AIS level

All on the offshore (>100km) sample with EEZ-clustered SEs.
CHL anomaly = cell-month CHL - cell time-mean CHL (within-cell demeaned).
Baseline rerun on the CHL-available subsample for direct comparability.
"""
import numpy as np
import pandas as pd
import os, sys, gc
from time import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'analysis', 'output', 'cell_panel_v2_cache.npz')
CHL_DIR = os.path.join(ROOT, 'chl_monthly_grid')

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


def ols_cl(y, X, cluster):
    """OLS with one-way EEZ-clustered SEs."""
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    try:
        bread = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None
    codes = pd.Categorical(cluster).codes.astype(np.intp)
    G = codes.max() + 1
    scores = np.zeros((G, k))
    for j in range(k):
        scores[:, j] = np.bincount(codes, weights=X[:, j] * resid, minlength=G)
    meat = scores.T @ scores
    dfc = (G / (G - 1)) * ((n - 1) / (n - k))
    V = dfc * bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(V), 0))
    t = beta / np.where(se > 1e-15, se, np.nan)
    sse = float(resid @ resid)
    sst = float(np.sum((y - y.mean())**2))
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'G': int(G),
            'r2': 1 - sse/sst if sst > 0 else 0}


def main():
    t0 = time()

    # ── Load cached panel ────────────────────────────────────────────
    pr("Loading cached panel...")
    d = np.load(CACHE, allow_pickle=False)
    panel = {k: d[k] for k in d.files}
    panel['n_cells'] = int(panel['n_cells'][0])

    # Offshore mask
    offshore = panel['dist_shore'] > 100
    pr(f"  Full panel: {len(panel['y']):,} obs, {panel['n_cells']:,} cells, "
       f"{len(np.unique(panel['eez_id']))} EEZs")
    pr(f"  Offshore: {offshore.sum():,} obs, "
       f"{len(np.unique(panel['cell_id'][offshore])):,} cells, "
       f"{len(np.unique(panel['eez_id'][offshore]))} EEZs")

    # Apply offshore filter
    y = panel['y'][offshore]
    ar1 = panel['ar1'][offshore]
    level = panel['level'][offshore]  # demeaned z[t]
    v2_50 = panel['v2_50'][offshore]  # (N, 6) for 6 horizons
    cell_id = panel['cell_id'][offshore]
    eez_id = panel['eez_id'][offshore]
    yyyymm = panel['yyyymm'][offshore]

    N = len(y)
    pr(f"  Working with {N:,} offshore obs")

    # ── Construct lagged AIS level (mean-reversion control) ──────────
    # level_dm = z[t] - z_bar, y_dm = Δz[t] - Δz_bar
    # So level_dm - y_dm = z[t-1] - z_bar + Δz_bar
    # Re-demeaning within cell removes the constant Δz_bar → z[t-1] - mean(z[t-1])
    pr("Computing lagged AIS level (mean-reversion control)...")
    lagged_level_raw = level - y  # z[t-1] up to a cell-constant offset
    # Re-demean within cell
    cell_codes = pd.Categorical(cell_id).codes.astype(np.intp)
    n_cells = cell_codes.max() + 1
    sums = np.bincount(cell_codes, weights=lagged_level_raw, minlength=n_cells)
    counts = np.bincount(cell_codes, minlength=n_cells).astype(float)
    counts[counts == 0] = 1.0
    means = sums / counts
    lagged_level_dm = lagged_level_raw - means[cell_codes]
    pr(f"  Lagged level: mean={lagged_level_dm.mean():.6f}, "
       f"SD={lagged_level_dm.std():.4f}")

    # ── Load CHL and merge ───────────────────────────────────────────
    pr("Loading CHL monthly data...")
    unique_cells = set(cell_id)
    unique_yms = set(yyyymm)
    pr(f"  Need CHL for {len(unique_cells):,} cells × {len(unique_yms)} months")

    # Build lookup: (cell_key, yyyymm) -> chl_mean
    chl_dict = {}
    n_files = 0
    for ym in sorted(unique_yms):
        fpath = os.path.join(CHL_DIR, f"chl_cell_month_{ym}.parquet")
        if not os.path.exists(fpath):
            continue
        df = pd.read_parquet(fpath, columns=['i_lat', 'i_lon', 'chl_mean'])
        ck = (df['i_lat'].values.astype(np.int64) * 10000
              + df['i_lon'].values.astype(np.int64))
        mask = np.isin(ck, np.array(list(unique_cells)))
        for c, v in zip(ck[mask], df['chl_mean'].values[mask]):
            if np.isfinite(v):
                chl_dict[(int(c), int(ym))] = v
        n_files += 1
        if n_files % 24 == 0:
            pr(f"  {n_files} CHL files loaded ({time()-t0:.0f}s)")

    pr(f"  CHL dict: {len(chl_dict):,} entries from {n_files} files ({time()-t0:.0f}s)")

    # Vectorized lookup
    pr("Matching CHL to panel...")
    chl_raw = np.full(N, np.nan)
    for i in range(N):
        val = chl_dict.get((int(cell_id[i]), int(yyyymm[i])))
        if val is not None:
            chl_raw[i] = val

    chl_match = np.isfinite(chl_raw).sum()
    pr(f"  CHL matched: {chl_match:,} / {N:,} ({chl_match/N*100:.1f}%)")

    # Free memory
    del chl_dict; gc.collect()

    # CHL anomaly: deviation from cell time-mean
    pr("Computing CHL anomalies...")
    chl_sums = np.zeros(n_cells)
    chl_counts = np.zeros(n_cells)
    finite_chl = np.isfinite(chl_raw)
    np.add.at(chl_sums, cell_codes[finite_chl], chl_raw[finite_chl])
    np.add.at(chl_counts, cell_codes[finite_chl], 1)
    chl_cell_mean = np.where(chl_counts > 0, chl_sums / chl_counts, np.nan)
    chl_anom = chl_raw - chl_cell_mean[cell_codes]
    # Within-cell demean (redundant for anomalies by construction, but be safe)
    anom_sums = np.zeros(n_cells)
    anom_counts = np.zeros(n_cells)
    fin_anom = np.isfinite(chl_anom)
    np.add.at(anom_sums, cell_codes[fin_anom], chl_anom[fin_anom])
    np.add.at(anom_counts, cell_codes[fin_anom], 1)
    anom_means = np.where(anom_counts > 0, anom_sums / anom_counts, 0)
    chl_anom_dm = chl_anom - anom_means[cell_codes]

    pr(f"  CHL anomaly: mean={np.nanmean(chl_anom_dm):.6f}, "
       f"SD={np.nanstd(chl_anom_dm):.4f}, "
       f"non-null={np.isfinite(chl_anom_dm).sum():,}")

    # ── Run regressions ──────────────────────────────────────────────
    pr("\n" + "=" * 80)
    pr("FULL DISTRIBUTED LAG: Lead 2 through Lag 3")
    pr("Full 191-EEZ offshore sample with ocean controls")
    pr("=" * 80)

    horizon_names = ["Lead 2", "Lead 1", "Surge", "Lag 1", "Lag 2", "Lag 3"]
    eez_cl = eez_id.astype(str)

    # Sample masks
    chl_avail = np.isfinite(chl_anom_dm)
    all_avail = chl_avail  # CHL is the binding constraint

    pr(f"\n  Full offshore sample: {N:,} obs")
    pr(f"  CHL-available sample: {all_avail.sum():,} obs "
       f"({all_avail.sum()/N*100:.1f}%), "
       f"{len(np.unique(cell_id[all_avail])):,} cells, "
       f"{len(np.unique(eez_id[all_avail]))} EEZs")

    specs = []

    # (0) Baseline on FULL sample (for reference)
    pr("\n── (0) Baseline — full offshore sample ──")
    X0 = np.column_stack([v2_50, ar1])  # 6 horizons + AR(1)
    res0 = ols_cl(y, X0, eez_cl)

    # (1) Baseline on CHL-restricted sample
    pr("── (1) Baseline — CHL-available sample ──")
    X1 = np.column_stack([v2_50[all_avail], ar1[all_avail]])
    res1 = ols_cl(y[all_avail], X1, eez_cl[all_avail])

    # (2) + CHL anomaly
    pr("── (2) + CHL anomaly ──")
    X2 = np.column_stack([v2_50[all_avail], ar1[all_avail], chl_anom_dm[all_avail]])
    res2 = ols_cl(y[all_avail], X2, eez_cl[all_avail])

    # (3) + Lagged AIS level (mean reversion)
    pr("── (3) + Lagged AIS level ──")
    X3 = np.column_stack([v2_50[all_avail], ar1[all_avail], lagged_level_dm[all_avail]])
    res3 = ols_cl(y[all_avail], X3, eez_cl[all_avail])

    # (4) + CHL anomaly + Lagged AIS level
    pr("── (4) + CHL anomaly + Lagged AIS level ──")
    X4 = np.column_stack([v2_50[all_avail], ar1[all_avail],
                          chl_anom_dm[all_avail], lagged_level_dm[all_avail]])
    res4 = ols_cl(y[all_avail], X4, eez_cl[all_avail])

    all_res = [
        ("(0) Full baseline", res0),
        ("(1) CHL-sample baseline", res1),
        ("(2) + CHL anomaly", res2),
        ("(3) + Lagged AIS level", res3),
        ("(4) + CHL + AIS level", res4),
    ]

    # ── Print results ────────────────────────────────────────────────
    for spec_name, res in all_res:
        if res is None:
            pr(f"\n  {spec_name}: FAILED")
            continue

        pr(f"\n  {spec_name}")
        pr(f"  N = {res['n']:,}, G = {res['G']}, R² = {res['r2']:.4f}")
        pr(f"  {'Horizon':>15} {'β':>10} {'SE':>8} {'t':>8} {'sig':>4}")
        pr("  " + "-" * 46)

        for h in range(6):
            b = res['beta'][h]
            se = res['se'][h]
            t = res['t'][h]
            s = sig(t)
            pr(f"  {horizon_names[h]:>15} {b:>+10.5f} {se:>8.5f} {t:>+8.2f} {s:>4}")

        # AR(1)
        j = 6
        pr(f"  {'AR(1)':>15} {res['beta'][j]:>+10.5f} {res['se'][j]:>8.5f} "
           f"{res['t'][j]:>+8.2f} {sig(res['t'][j]):>4}")

        # Extra controls
        extra_names = []
        if res['n'] == res1['n'] if res1 else False:
            pass  # baseline
        k = X0.shape[1] if spec_name.startswith("(0)") else 7
        n_extra = len(res['beta']) - 7
        extra_labels = {
            "(2) + CHL anomaly": ["CHL anomaly"],
            "(3) + Lagged AIS level": ["Lagged AIS level"],
            "(4) + CHL + AIS level": ["CHL anomaly", "Lagged AIS level"],
        }
        for label_list in [extra_labels.get(spec_name, [])]:
            for idx, lbl in enumerate(label_list):
                j = 7 + idx
                if j < len(res['beta']):
                    pr(f"  {lbl:>15} {res['beta'][j]:>+10.5f} {res['se'][j]:>8.5f} "
                       f"{res['t'][j]:>+8.2f} {sig(res['t'][j]):>4}")

    # ── Summary comparison ───────────────────────────────────────────
    pr("\n" + "=" * 80)
    pr("SUMMARY: Lag 1 and Surge coefficients across specifications")
    pr("=" * 80)

    pr(f"\n  {'Spec':>30} {'β(Surge)':>10} {'t':>8} {'β(Lag1)':>10} {'t':>8} "
       f"{'N':>12} {'EEZs':>5}")
    pr("  " + "-" * 85)

    for spec_name, res in all_res:
        if res is None: continue
        pr(f"  {spec_name:>30} "
           f"{res['beta'][2]:>+10.5f} {res['t'][2]:>+8.2f} "
           f"{res['beta'][3]:>+10.5f} {res['t'][3]:>+8.2f} "
           f"{res['n']:>12,} {res['G']:>5}")

    pr(f"\n  Total runtime: {time()-t0:.0f}s")


if __name__ == '__main__':
    main()
