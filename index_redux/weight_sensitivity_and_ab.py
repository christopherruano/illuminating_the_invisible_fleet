#!/usr/bin/env python3
"""
Two robustness checks:
  1. DFI v2 weight sensitivity — sweep over weight vectors
  2. Arellano-Bond GMM check — instrument ΔAIS_z(t-1) with deeper lags

Uses displacement.py's load_data() which stores per-sensor z-scores.
"""
import os, sys, gc, warnings
from time import time
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.displacement import load_data, ols, ym_lag, sig, pr

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, 'figures')

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# WEIGHT SENSITIVITY
# ============================================================
def run_weighted_regression(cell_ais, cell_dfi, w_sar, w_viirs, w_s2,
                            lag_k=2, pct=50):
    """
    Run displacement regression with custom DFI weights.

    Combines per-sensor z-scores on the fly:
      DFI_custom = (w_sar*z_sar + w_viirs*z_viirs + w_s2*z_s2) / sum(w_i * observed_i)

    cell_dfi records: (ym, dfi_v2, z_sar, z_viirs, z_s2, sar_raw)
    """
    accum_y, accum_xs, accum_xa = [], [], []

    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi:
            continue
        ym_ais, d_ais_z, mo_ais = ais_data
        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6:
            continue

        # Recompute DFI with custom weights
        dfi_yms = []
        dfi_vals = []
        for rec in records:
            ym_val = rec[0]
            z_sar_val = rec[2]
            z_viirs_val = rec[3]
            z_s2_val = rec[4]

            # Weighted combination (handling missing sensors)
            num = 0.0
            denom = 0.0
            if np.isfinite(z_sar_val) and w_sar > 0:
                num += w_sar * z_sar_val
                denom += w_sar
            if np.isfinite(z_viirs_val) and w_viirs > 0:
                num += w_viirs * z_viirs_val
                denom += w_viirs
            if np.isfinite(z_s2_val) and w_s2 > 0:
                num += w_s2 * z_s2_val
                denom += w_s2

            if denom > 0:
                dfi_yms.append(ym_val)
                dfi_vals.append(num / denom)
            else:
                dfi_yms.append(ym_val)
                dfi_vals.append(np.nan)

        dfi_yms = np.array(dfi_yms, dtype=int)
        dfi_vals = np.array(dfi_vals)
        fin = np.isfinite(dfi_vals)
        if fin.sum() < 6:
            continue

        thresh = np.nanpercentile(dfi_vals[fin], pct)
        surge = np.where(fin, (dfi_vals > thresh).astype(float), np.nan)
        lookup = dict(zip(dfi_yms, surge))

        T = len(d_ais_z)
        for t in range(max(1, lag_k), T):
            yi = d_ais_z[t]
            lag_ym_val = ym_lag(int(ym_ais[t]), lag_k)
            sv = lookup.get(lag_ym_val, np.nan)
            xa = d_ais_z[t - 1] if t > 0 else np.nan
            if np.isfinite(yi) and np.isfinite(sv) and np.isfinite(xa):
                accum_y.append(yi)
                accum_xs.append(sv)
                accum_xa.append(xa)

    if len(accum_y) < 100:
        return None
    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xaa = np.array(accum_xa); xaa -= xaa.mean()
    X = np.column_stack([xsa, xaa])
    return ols(ya, X)


def weight_sensitivity(cell_ais, cell_dfi):
    """Sweep over weight vectors and report displacement coefficient."""
    pr("\n" + "=" * 80)
    pr("DFI v2 WEIGHT SENSITIVITY — Displacement at Lag 2 (p50 threshold)")
    pr("=" * 80)

    weight_vectors = [
        ("Baseline (0.5/0.3/0.2)", 0.5, 0.3, 0.2),
        ("Uniform (0.33/0.33/0.33)", 1/3, 1/3, 1/3),
        ("SAR-heavy (0.6/0.2/0.2)", 0.6, 0.2, 0.2),
        ("S2-heavy (0.2/0.2/0.6)", 0.2, 0.2, 0.6),
        ("VIIRS-heavy (0.2/0.6/0.2)", 0.2, 0.6, 0.2),
        ("SAR only (1/0/0)", 1.0, 0.0, 0.0),
        ("S2 only (0/0/1)", 0.0, 0.0, 1.0),
        ("VIIRS only (0/1/0)", 0.0, 1.0, 0.0),
        ("SAR+S2 (0.5/0/0.5)", 0.5, 0.0, 0.5),
        ("SAR+VIIRS (0.5/0.5/0)", 0.5, 0.5, 0.0),
        ("Inverse (0.2/0.3/0.5)", 0.2, 0.3, 0.5),
    ]

    results = []
    pr(f"\n  {'Weights':>35} {'β':>10} {'t':>10} {'N':>12} {'R²':>8}")
    pr("  " + "-" * 80)

    for label, w_sar, w_viirs, w_s2 in weight_vectors:
        t0 = time()
        res = run_weighted_regression(cell_ais, cell_dfi, w_sar, w_viirs, w_s2,
                                      lag_k=2, pct=50)
        dt = time() - t0
        if res is None:
            pr(f"  {label:>35}  {'FAILED':>10}")
            continue

        beta = res['beta'][0]
        t_stat = res['t'][0]
        n = res['n']
        r2 = res['r2']

        results.append({
            'label': label, 'w_sar': w_sar, 'w_viirs': w_viirs, 'w_s2': w_s2,
            'beta': beta, 't': t_stat, 'n': n, 'r2': r2
        })
        pr(f"  {label:>35} {beta:>+10.4f} {t_stat:>+10.2f}{sig(t_stat):3s} "
           f"{n:>12,} {r2:>8.4f}  ({dt:.0f}s)")

    # Summary
    betas = [r['beta'] for r in results]
    pr(f"\n  β range: [{min(betas):.4f}, {max(betas):.4f}]")
    pr(f"  All negative: {all(b < 0 for b in betas)}")
    pr(f"  All significant (|t|>1.96): {all(abs(r['t']) > 1.96 for r in results)}")

    res_df = pd.DataFrame(results)
    out_path = os.path.join(OUT_DIR, 'weight_sensitivity_displacement.parquet')
    res_df.to_parquet(out_path, index=False)
    pr(f"\n  Saved: {out_path}")
    return res_df


# ============================================================
# ARELLANO-BOND GMM CHECK
# ============================================================
def arellano_bond_check(cell_ais, cell_dfi, lag_k=2, pct=50):
    """
    Arellano-Bond check: instrument ΔAIS_z(t-1) with ΔAIS_z(t-3).

    The headline regression is:
      ΔAIS_z(t) = β₁·surge(t-k) + β₂·ΔAIS_z(t-1) + ε(t)

    Concern: if AIS hours are stationary, first-differencing introduces MA(1)
    correlation between ΔAIS_z(t-1) and ε(t), biasing β₂ and potentially β₁.
    With T=96, Nickell bias is O(1/T) ≈ 1%, but we verify empirically.

    AB approach: 2SLS using ΔAIS_z(t-3) as instrument for ΔAIS_z(t-1).
    ΔAIS_z(t-3) is correlated with ΔAIS_z(t-1) through persistence but
    uncorrelated with ε(t) under the assumption that shocks are serially
    uncorrelated after cell + month demeaning.
    """
    pr("\n" + "=" * 80)
    pr("ARELLANO-BOND GMM CHECK — 2SLS with ΔAIS_z(t-3) as instrument")
    pr("=" * 80)

    # Collect observations with deeper lags available
    accum_y, accum_xs, accum_xa1, accum_xa3 = [], [], [], []

    for ck, ais_data in cell_ais.items():
        if ck not in cell_dfi:
            continue
        ym_ais, d_ais_z, mo_ais = ais_data
        records = sorted(cell_dfi[ck], key=lambda r: r[0])
        if len(records) < 6:
            continue

        dfi_yms = np.array([r[0] for r in records], dtype=int)
        dfi_vals = np.array([r[1] for r in records])  # DFI v2 (baseline weights)
        fin = np.isfinite(dfi_vals)
        if fin.sum() < 6:
            continue

        thresh = np.nanpercentile(dfi_vals[fin], pct)
        surge = np.where(fin, (dfi_vals > thresh).astype(float), np.nan)
        lookup = dict(zip(dfi_yms, surge))

        T = len(d_ais_z)
        for t in range(max(3, lag_k), T):
            yi = d_ais_z[t]
            lag_ym_val = ym_lag(int(ym_ais[t]), lag_k)
            sv = lookup.get(lag_ym_val, np.nan)
            xa1 = d_ais_z[t - 1] if t >= 1 else np.nan
            xa3 = d_ais_z[t - 3] if t >= 3 else np.nan
            if (np.isfinite(yi) and np.isfinite(sv) and
                    np.isfinite(xa1) and np.isfinite(xa3)):
                accum_y.append(yi)
                accum_xs.append(sv)
                accum_xa1.append(xa1)
                accum_xa3.append(xa3)

    ya = np.array(accum_y); ya -= ya.mean()
    xsa = np.array(accum_xs); xsa -= xsa.mean()
    xa1a = np.array(accum_xa1); xa1a -= xa1a.mean()
    xa3a = np.array(accum_xa3); xa3a -= xa3a.mean()
    n = len(ya)
    pr(f"\n  Observations with t-3 available: {n:,}")

    # --- OLS (baseline, on this sample) ---
    X_ols = np.column_stack([xsa, xa1a])
    ols_res = ols(ya, X_ols)
    beta_ols = ols_res['beta'][0]
    t_ols = ols_res['t'][0]
    pr(f"\n  OLS (same sample):  β₁ = {beta_ols:+.5f}, t = {t_ols:+.2f}{sig(t_ols)}")
    pr(f"                      β₂ = {ols_res['beta'][1]:+.5f} (AR1 coeff)")

    # --- 2SLS: First stage ---
    # Regress ΔAIS_z(t-1) on surge(t-k) + ΔAIS_z(t-3)
    Z = np.column_stack([xsa, xa3a])
    fs = ols(xa1a, Z)
    pr(f"\n  First stage: ΔAIS_z(t-1) ~ surge(t-k) + ΔAIS_z(t-3)")
    pr(f"    F-stat for instrument: {fs['t'][1]**2:.1f}")
    pr(f"    γ(surge) = {fs['beta'][0]:+.5f}, γ(ΔAIS_z(t-3)) = {fs['beta'][1]:+.5f}")

    # Predicted values
    xa1_hat = Z @ fs['beta']

    # --- 2SLS: Second stage ---
    X_2sls = np.column_stack([xsa, xa1_hat])
    ss_res = ols(ya, X_2sls)
    beta_2sls = ss_res['beta'][0]

    # Correct SEs: use actual residuals, not second-stage residuals
    resid_2sls = ya - np.column_stack([xsa, xa1a]) @ ss_res['beta']
    s2_corr = (resid_2sls @ resid_2sls) / (n - 2)
    try:
        cov_corr = s2_corr * np.linalg.inv(X_2sls.T @ X_2sls)
        se_corr = np.sqrt(np.diag(cov_corr))
        t_2sls = ss_res['beta'] / se_corr
    except:
        t_2sls = ss_res['t']
        se_corr = ss_res['se']

    pr(f"\n  2SLS (Arellano-Bond):")
    pr(f"    β₁ = {beta_2sls:+.5f}, t = {t_2sls[0]:+.2f}{sig(t_2sls[0])}")
    pr(f"    β₂ = {ss_res['beta'][1]:+.5f} (instrumented AR1)")

    # --- Comparison ---
    diff = beta_2sls - beta_ols
    pct_diff = diff / abs(beta_ols) * 100
    pr(f"\n  OLS β₁:    {beta_ols:+.5f} (t = {t_ols:+.2f})")
    pr(f"  2SLS β₁:   {beta_2sls:+.5f} (t = {t_2sls[0]:+.2f})")
    pr(f"  Difference: {diff:+.5f} ({pct_diff:+.1f}%)")
    pr(f"  Nickell bias (theoretical): O(1/T) = O(1/{96}) ≈ {1/96*100:.1f}%")

    if abs(pct_diff) < 10:
        pr(f"\n  CONCLUSION: Nickell bias is negligible ({pct_diff:+.1f}%).")
        pr(f"  OLS and 2SLS produce essentially identical displacement coefficients.")
    else:
        pr(f"\n  NOTE: {pct_diff:+.1f}% difference — larger than expected.")

    results = {
        'ols_beta': beta_ols, 'ols_t': t_ols, 'ols_n': n,
        'twosls_beta': beta_2sls, 'twosls_t': float(t_2sls[0]),
        'diff': diff, 'pct_diff': pct_diff,
        'fs_F': float(fs['t'][1]**2),
        'ols_ar1': float(ols_res['beta'][1]),
        'twosls_ar1': float(ss_res['beta'][1]),
    }

    out_path = os.path.join(OUT_DIR, 'arellano_bond_check.parquet')
    pd.DataFrame([results]).to_parquet(out_path, index=False)
    pr(f"\n  Saved: {out_path}")
    return results


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    t_start = time()
    cell_ais, cell_dfi = load_data()

    # 1. Weight sensitivity
    ws_df = weight_sensitivity(cell_ais, cell_dfi)

    # 2. Arellano-Bond
    ab_results = arellano_bond_check(cell_ais, cell_dfi)

    pr(f"\nAll done. Total wall time: {time()-t_start:.0f}s")
