#!/usr/bin/env python3
"""
Displacement regression with cell-month CHL and SST anomalies as controls.

Critique: the positive Lead 1 could reflect endogenous treatment timing — both
dark and legal fleets target the same biological productivity cycle. If local
ocean conditions drive both dark entry and legal exit, the displacement effect
could be mean reversion rather than causal. This script adds time-varying
cell-level chlorophyll and SST anomalies as controls and shows whether the
displacement coefficient survives.

Approach:
  1. Load cell_ais_dfi_merged.parquet (5.1M rows, 33 EEZs)
  2. Merge cell-month CHL and SST from monthly grid files
  3. Compute anomalies: cell mean subtracted (within-cell demeaned)
  4. Re-run displacement regressions with and without ocean controls
  5. Report side-by-side: baseline vs. +CHL vs. +SST vs. +both

Also adds the mean reversion control (lagged AIS level) for completeness.
"""
import os, sys, warnings, gc
from time import time
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
SST_DIR = os.path.join(ROOT, "sst_monthly_grid")

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""


# ============================================================
# OLS WITH EEZ-CLUSTERED STANDARD ERRORS
# ============================================================
def ols_clustered(y, X, clusters):
    """OLS with cluster-robust (CR1) standard errors."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None

    # OLS
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    beta = XtX_inv @ (Xv.T @ yv)
    resid = yv - Xv @ beta

    # Cluster-robust variance (CR1)
    unique_cl = np.unique(cv)
    G = len(unique_cl)
    meat = np.zeros((k, k))
    for cl in unique_cl:
        mask = cv == cl
        Xi = Xv[mask]
        ei = resid[mask]
        score = Xi.T @ ei  # k×1
        meat += np.outer(score, score)

    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se

    ss_tot = np.sum((yv - yv.mean())**2)
    ss_res = resid @ resid
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return {"beta": beta, "se": se, "t": t, "n": n, "k": k,
            "r2": r2, "G": G}


# ============================================================
# LOAD CHL/SST AND COMPUTE ANOMALIES
# ============================================================
def load_ocean_data(cell_keys_set, months_needed):
    """Load CHL and SST for the cells and months we need.

    Args:
        cell_keys_set: set of (i_lat, i_lon) tuples
        months_needed: set of (year, month) tuples

    Returns:
        chl_dict: {(i_lat, i_lon, year, month): chl_mean}
        sst_dict: {(i_lat, i_lon, year, month): sst_mean}
    """
    pr("Loading CHL data...")
    t0 = time()
    chl_records = []

    for year, month in sorted(months_needed):
        ym = f"{year}{month:02d}"
        fpath = os.path.join(CHL_DIR, f"chl_cell_month_{ym}.parquet")
        if not os.path.exists(fpath):
            continue
        df = pd.read_parquet(fpath, columns=["i_lat", "i_lon", "chl_mean"])
        # Filter to our cells
        ck = list(zip(df["i_lat"].values, df["i_lon"].values))
        mask = [k in cell_keys_set for k in ck]
        df = df[mask].copy()
        df["year"] = year
        df["month"] = month
        chl_records.append(df[["i_lat", "i_lon", "year", "month", "chl_mean"]])
        if len(chl_records) % 24 == 0:
            pr(f"  CHL: {len(chl_records)} months loaded ({time()-t0:.0f}s)")

    chl_df = pd.concat(chl_records, ignore_index=True) if chl_records else pd.DataFrame()
    pr(f"  CHL: {len(chl_df):,} cell-months in {time()-t0:.0f}s")

    pr("Loading SST data...")
    t1 = time()
    sst_records = []

    for year, month in sorted(months_needed):
        ym = f"{year}{month:02d}"
        fpath = os.path.join(SST_DIR, f"sst_cell_month_{ym}.parquet")
        if not os.path.exists(fpath):
            continue
        df = pd.read_parquet(fpath, columns=["i_lat", "i_lon", "sst_mean"])
        ck = list(zip(df["i_lat"].values, df["i_lon"].values))
        mask = [k in cell_keys_set for k in ck]
        df = df[mask].copy()
        df["year"] = year
        df["month"] = month
        sst_records.append(df[["i_lat", "i_lon", "year", "month", "sst_mean"]])
        if len(sst_records) % 24 == 0:
            pr(f"  SST: {len(sst_records)} months loaded ({time()-t1:.0f}s)")

    sst_df = pd.concat(sst_records, ignore_index=True) if sst_records else pd.DataFrame()
    pr(f"  SST: {len(sst_df):,} cell-months in {time()-t1:.0f}s")

    return chl_df, sst_df


def main():
    t0 = time()

    # ── Load displacement data ──────────────────────────────────────────
    pr("Loading cell_ais_dfi_merged.parquet...")
    df = pd.read_parquet(os.path.join(ROOT, "cell_ais_dfi_merged.parquet"))
    pr(f"  {len(df):,} rows, {df['eez_id'].nunique()} EEZs, "
       f"{df[['i_lat','i_lon']].drop_duplicates().shape[0]:,} cells")

    # Cell keys for filtering ocean data
    cell_keys_set = set(zip(df["i_lat"].values, df["i_lon"].values))
    months_needed = set(zip(df["year"].values, df["month"].values))
    pr(f"  {len(cell_keys_set):,} unique cells, {len(months_needed)} months")

    # ── Load and merge ocean data ───────────────────────────────────────
    chl_df, sst_df = load_ocean_data(cell_keys_set, months_needed)

    pr("Merging CHL...")
    if len(chl_df) > 0:
        df = df.merge(chl_df, on=["i_lat", "i_lon", "year", "month"], how="left")
        chl_match = df["chl_mean"].notna().sum()
        pr(f"  CHL matched: {chl_match:,} / {len(df):,} ({chl_match/len(df)*100:.1f}%)")
    else:
        df["chl_mean"] = np.nan
    del chl_df; gc.collect()

    pr("Merging SST...")
    if len(sst_df) > 0:
        df = df.merge(sst_df, on=["i_lat", "i_lon", "year", "month"], how="left")
        sst_match = df["sst_mean"].notna().sum()
        pr(f"  SST matched: {sst_match:,} / {len(df):,} ({sst_match/len(df)*100:.1f}%)")
    else:
        df["sst_mean"] = np.nan
    del sst_df; gc.collect()

    # ── Compute anomalies (within-cell demeaning) ───────────────────────
    pr("Computing cell-level anomalies...")
    cell_key = (df["i_lat"].values.astype(np.int64) * 100000
                + df["i_lon"].values.astype(np.int64))
    df["cell_key"] = cell_key

    # CHL anomaly: deviation from cell's own time-mean
    df["chl_anom"] = df["chl_mean"] - df.groupby("cell_key")["chl_mean"].transform("mean")

    # SST anomaly: deviation from cell's own time-mean
    df["sst_anom"] = df["sst_mean"] - df.groupby("cell_key")["sst_mean"].transform("mean")

    # Also compute seasonal anomalies (deviation from cell × month-of-year mean)
    df["chl_anom_deseas"] = (df["chl_mean"]
                             - df.groupby(["cell_key", "month"])["chl_mean"].transform("mean"))
    df["sst_anom_deseas"] = (df["sst_mean"]
                             - df.groupby(["cell_key", "month"])["sst_mean"].transform("mean"))

    # Lagged AIS level (for mean reversion control)
    df = df.sort_values(["cell_key", "year", "month"])
    df["ais_z_lag1"] = df.groupby("cell_key")["ais_z_deseas"].shift(1)

    pr(f"  CHL anomaly: mean={df['chl_anom'].mean():.6f}, "
       f"SD={df['chl_anom'].std():.4f}, non-null={df['chl_anom'].notna().sum():,}")
    pr(f"  SST anomaly: mean={df['sst_anom'].mean():.6f}, "
       f"SD={df['sst_anom'].std():.4f}, non-null={df['sst_anom'].notna().sum():,}")

    # ── Within-cell demeaning (absorb cell FE) ──────────────────────────
    pr("Absorbing cell fixed effects...")
    for col in ["d_ais_z", "d_ais_z_lag1", "chl_anom", "sst_anom",
                "chl_anom_deseas", "sst_anom_deseas", "ais_z_lag1"]:
        if col in df.columns:
            df[f"{col}_dm"] = df[col] - df.groupby("cell_key")[col].transform("mean")

    # Surge lags are already demeaned by construction (binary, within-cell median)
    # but let's demean them too for consistency
    for lag_col in ["surge", "surge_lag1", "surge_lag2", "surge_lag3"]:
        if lag_col in df.columns:
            df[f"{lag_col}_dm"] = df[lag_col] - df.groupby("cell_key")[lag_col].transform("mean")

    # ── Run regressions ─────────────────────────────────────────────────
    pr("\n" + "=" * 80)
    pr("DISPLACEMENT REGRESSIONS: Surge(t-2) → Δ AIS_z")
    pr("=" * 80)

    # Focus on lag 2 (the headline displacement coefficient)
    # But also report lag 1 and the full distributed lag

    eez_arr = df["eez_id"].values.astype(float)

    specs = [
        ("(1) Baseline", ["surge_lag2_dm", "d_ais_z_lag1_dm"]),
        ("(2) + CHL anomaly", ["surge_lag2_dm", "d_ais_z_lag1_dm", "chl_anom_dm"]),
        ("(3) + SST anomaly", ["surge_lag2_dm", "d_ais_z_lag1_dm", "sst_anom_dm"]),
        ("(4) + CHL + SST", ["surge_lag2_dm", "d_ais_z_lag1_dm", "chl_anom_dm", "sst_anom_dm"]),
        ("(5) + CHL + SST + AIS level", ["surge_lag2_dm", "d_ais_z_lag1_dm",
                                          "chl_anom_dm", "sst_anom_dm", "ais_z_lag1_dm"]),
        ("(6) Deseasonalized CHL/SST", ["surge_lag2_dm", "d_ais_z_lag1_dm",
                                         "chl_anom_deseas_dm", "sst_anom_deseas_dm"]),
    ]

    pr(f"\n  {'Spec':>35} {'β(surge)':>10} {'SE':>8} {'t':>8} {'sig':>4} "
       f"{'N':>12} {'G':>5} {'R²':>6}")
    pr("  " + "-" * 95)

    results = []
    y = df["d_ais_z_dm"].values

    for spec_name, x_cols in specs:
        # Check all columns exist
        missing = [c for c in x_cols if c not in df.columns]
        if missing:
            pr(f"  {spec_name:>35} SKIPPED (missing: {missing})")
            continue

        X = df[x_cols].values
        res = ols_clustered(y, X, eez_arr)
        if res is None:
            pr(f"  {spec_name:>35} FAILED (insufficient data)")
            continue

        b = res["beta"][0]
        se = res["se"][0]
        t = res["t"][0]
        s = sig(t)
        pr(f"  {spec_name:>35} {b:>+10.5f} {se:>8.5f} {t:>+8.2f} {s:>4} "
           f"{res['n']:>12,} {res['G']:>5} {res['r2']:>6.4f}")

        results.append({
            "spec": spec_name,
            "beta_surge": b, "se_surge": se, "t_surge": t,
            "n": res["n"], "G": res["G"], "r2": res["r2"],
            "controls": ", ".join(x_cols[1:]),  # everything after surge
        })

    # ── Full distributed lag with ocean controls ────────────────────────
    pr("\n" + "=" * 80)
    pr("FULL DISTRIBUTED LAG: Lead 2 through Lag 3")
    pr("=" * 80)

    # Need all surge lead/lag dummies
    # Create lead dummies from the surge column
    pr("Creating lead dummies...")
    df = df.sort_values(["cell_key", "year", "month"])
    df["surge_lead1"] = df.groupby("cell_key")["surge"].shift(-1)
    df["surge_lead2"] = df.groupby("cell_key")["surge"].shift(-2)
    for col in ["surge_lead1", "surge_lead2"]:
        df[f"{col}_dm"] = df[col] - df.groupby("cell_key")[col].transform("mean")

    distributed_specs = [
        ("(A) Baseline (no ocean)", [
            "surge_lead2_dm", "surge_lead1_dm", "surge_dm",
            "surge_lag1_dm", "surge_lag2_dm", "surge_lag3_dm",
            "d_ais_z_lag1_dm"
        ]),
        ("(B) + CHL + SST anomalies", [
            "surge_lead2_dm", "surge_lead1_dm", "surge_dm",
            "surge_lag1_dm", "surge_lag2_dm", "surge_lag3_dm",
            "d_ais_z_lag1_dm", "chl_anom_dm", "sst_anom_dm"
        ]),
        ("(C) + CHL + SST + AIS level", [
            "surge_lead2_dm", "surge_lead1_dm", "surge_dm",
            "surge_lag1_dm", "surge_lag2_dm", "surge_lag3_dm",
            "d_ais_z_lag1_dm", "chl_anom_dm", "sst_anom_dm", "ais_z_lag1_dm"
        ]),
    ]

    horizon_names = ["Lead 2", "Lead 1", "Surge", "Lag 1", "Lag 2", "Lag 3"]

    for spec_name, x_cols in distributed_specs:
        missing = [c for c in x_cols if c not in df.columns]
        if missing:
            pr(f"\n  {spec_name}: SKIPPED (missing: {missing})")
            continue

        X = df[x_cols].values
        res = ols_clustered(y, X, eez_arr)
        if res is None:
            pr(f"\n  {spec_name}: FAILED")
            continue

        pr(f"\n  {spec_name}")
        pr(f"  N = {res['n']:,}, G = {res['G']}, R² = {res['r2']:.4f}")
        pr(f"  {'Horizon':>10} {'β':>10} {'SE':>8} {'t':>8} {'sig':>4}")
        pr("  " + "-" * 42)

        for h in range(6):
            b = res["beta"][h]
            se = res["se"][h]
            t = res["t"][h]
            s = sig(t)
            pr(f"  {horizon_names[h]:>10} {b:>+10.5f} {se:>8.5f} {t:>+8.2f} {s:>4}")

        # Also report controls
        if len(x_cols) > 7:
            pr(f"  {'AR(1)':>10} {res['beta'][6]:>+10.5f} {res['se'][6]:>8.5f} "
               f"{res['t'][6]:>+8.2f} {sig(res['t'][6]):>4}")
            for j, col in enumerate(x_cols[7:], start=7):
                short = col.replace("_dm", "").replace("_anom", "")
                pr(f"  {short:>10} {res['beta'][j]:>+10.5f} {res['se'][j]:>8.5f} "
                   f"{res['t'][j]:>+8.2f} {sig(res['t'][j]):>4}")

        results.append({
            "spec": spec_name,
            "type": "distributed_lag",
            "n": res["n"], "G": res["G"], "r2": res["r2"],
            **{f"beta_{horizon_names[h]}": res["beta"][h] for h in range(6)},
            **{f"t_{horizon_names[h]}": res["t"][h] for h in range(6)},
        })

    # ── Save results ────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    out_path = os.path.join(ROOT, "analysis", "output",
                            "displacement_ocean_controls.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results_df.to_parquet(out_path, index=False)
    pr(f"\nResults saved to {out_path}")
    pr(f"Total runtime: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
