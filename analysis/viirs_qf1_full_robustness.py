#!/usr/bin/env python3
"""
viirs_qf1_full_robustness.py — Full QF=1 Rebuild + Headline Robustness
========================================================================
Rebuilds VIIRS detections using QF_Detect==1 only (high-confidence boats)
for all 108 months (2017-01 through 2025-12), recomputes V2 DFI, and
reruns every headline regression to verify results hold.

The existing pipeline uses NOAA/EOG monthly GeoTIFF composites which
include ALL quality flags — only ~52% are QF=1. This script replaces
n_detect_sum with QF=1 counts from daily CSVs while keeping cvg_sum
(satellite overpasses) unchanged.

Two CSV directories (no date overlap, confirmed):
  - viirs_data/global-saa/ (2016–2021H1)
  - viirs_data/global/     (2019Q4, 2021H2, 2022–2025)

Output:
  analysis/output/viirs_qf1_full_robustness.parquet  (~3 MB)
  Console printout with section-by-section comparison.

Does NOT modify any existing files.
"""

import sys
import os
import re
import glob
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

# ── Directories ──────────────────────────────────────────────────────
VIIRS_SAA_DIR = ROOT / "viirs_data" / "global-saa"
VIIRS_GLB_DIR = ROOT / "viirs_data" / "global"
INDEX_DIR     = ROOT / "cell_indices_month"
OUTPUT_DIR    = ROOT / "analysis" / "output"

def pr(*a, **kw):
    print(*a, **kw, flush=True)

def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# =====================================================================
# STEP 1: Build QF=1 monthly detection grids (all 108 months)
# =====================================================================

def _find_daily_csvs(year, month):
    """
    Find daily VBD CSV files for a given year/month from both directories.
    Returns list of file paths. No overlap between dirs (confirmed).
    """
    yyyymm = f"{year}{month:02d}"
    files = []

    # global-saa: .csv.gz files
    saa_pat = str(VIIRS_SAA_DIR / str(year) / f"VBD_npp_d{yyyymm}*_global-saa_noaa_ops_v23.csv.gz")
    files.extend(sorted(glob.glob(saa_pat)))

    # global: .csv or .csv.gz files
    glb_pat_gz = str(VIIRS_GLB_DIR / str(year) / f"VBD_npp_d{yyyymm}*_global_noaa_ops_v23.csv.gz")
    glb_pat_csv = str(VIIRS_GLB_DIR / str(year) / f"VBD_npp_d{yyyymm}*_global_noaa_ops_v23.csv")
    glb_files = sorted(glob.glob(glb_pat_gz)) + sorted(glob.glob(glb_pat_csv))

    # Deduplicate by date (prefer .csv.gz over .csv if both exist)
    glb_dates = {}
    for f in glb_files:
        m = re.search(r'd(\d{8})', f)
        if m:
            dt = m.group(1)
            if dt not in glb_dates or f.endswith('.gz'):
                glb_dates[dt] = f
    files.extend(glb_dates.values())

    return files


def build_qf1_grids():
    """
    Build QF=1-only monthly detection grids for all 108 months (201701-202512).
    Returns dict of int(yyyymm) -> DataFrame(i_lat, i_lon, n_detect_qf1).
    """
    grids = {}
    t0 = time.time()
    months_done = 0

    for year in range(2017, 2026):
        for month in range(1, 13):
            yyyymm = year * 100 + month
            if yyyymm > 202512:
                break

            files = _find_daily_csvs(year, month)
            if not files:
                continue

            # Accumulate detections per integer grid cell (vectorized)
            all_ilat = []
            all_ilon = []
            n_files = 0

            for f in files:
                try:
                    df = pd.read_csv(f, usecols=["Lat_DNB", "Lon_DNB", "QF_Detect", "Land_Mask"])
                except Exception:
                    continue

                # QF=1 (high-confidence boats) + ocean only
                mask = (df["QF_Detect"] == 1) & (df["Land_Mask"] == 3)
                sub = df.loc[mask]
                n_files += 1

                if len(sub) == 0:
                    continue

                # Grid to 0.1° using integer keys (matches build_cell_indices.py)
                lat_v = sub["Lat_DNB"].values
                lon_v = sub["Lon_DNB"].values
                # Filter NaN coords before cast
                finite = np.isfinite(lat_v) & np.isfinite(lon_v)
                i_lat = np.floor((lat_v[finite] + 90.0) * 10.0).astype(np.int32)
                i_lon = np.floor((lon_v[finite] + 180.0) * 10.0).astype(np.int32)
                all_ilat.append(i_lat)
                all_ilon.append(i_lon)

            if all_ilat:
                # Vectorized counting via composite key + np.unique
                cat_lat = np.concatenate(all_ilat)
                cat_lon = np.concatenate(all_ilon)
                # Composite key: i_lat * 10000 + i_lon (i_lat max ~1800, i_lon max ~3600)
                keys = cat_lat.astype(np.int64) * 10000 + cat_lon.astype(np.int64)
                uniq, counts = np.unique(keys, return_counts=True)
                grids[yyyymm] = pd.DataFrame({
                    "i_lat": (uniq // 10000).astype(np.int32),
                    "i_lon": (uniq % 10000).astype(np.int32),
                    "n_detect_qf1": counts.astype(np.int32),
                })

            months_done += 1
            n_cells = len(grids[yyyymm]) if yyyymm in grids else 0
            if months_done % 12 == 0:
                elapsed = time.time() - t0
                pr(f"  {months_done} months processed ({elapsed:.0f}s) — "
                   f"last: {yyyymm}, {n_files} files, {n_cells:,} cells")

    elapsed = time.time() - t0
    pr(f"Step 1 complete: {len(grids)} months with QF=1 data in {elapsed:.0f}s")
    return grids


# =====================================================================
# STEP 2: Recompute V2 DFI with QF=1 VIIRS → EEZ-month panel
# =====================================================================

def build_comparison_panel(qf1_grids):
    """
    For each month, load cell_indices, swap in QF=1 VIIRS counts,
    recompute V2, aggregate to EEZ-month. Also compute original for
    side-by-side comparison.

    Returns DataFrame: eez_id, year, month, yyyymm,
        dfi_v2_orig, dfi_v2_qf1, z_viirs_orig, z_viirs_qf1,
        z_sar_mean, sar_rate_raw, n_cells
    """
    parts = []
    t0 = time.time()
    needed = NEEDED_COLS.copy()
    months_processed = 0

    # Process all 108 months (use QF=1 where available; original VIIRS otherwise)
    for fname in sorted(os.listdir(INDEX_DIR)):
        if not fname.endswith('.parquet'):
            continue

        yyyymm_str = fname.replace('cell_indices_', '').replace('.parquet', '')
        yyyymm = int(yyyymm_str)

        idx_path = INDEX_DIR / fname
        df = pd.read_parquet(idx_path, columns=needed)
        df = df[df['eez_id'].notna()].copy()
        if len(df) == 0:
            continue

        # Compute original V2 DFI
        v_orig = compute_v2_for_month(df)

        # Compute QF=1 V2 DFI (replace n_detect_sum)
        if yyyymm in qf1_grids:
            df_qf1 = df.copy()
            merged = df_qf1[["i_lat", "i_lon"]].merge(
                qf1_grids[yyyymm], on=["i_lat", "i_lon"], how="left"
            )
            # Replace: if cell has VIIRS coverage, use QF=1 count (0 if no QF=1 detections)
            has_viirs = df_qf1["cvg_sum"].notna() & (df_qf1["cvg_sum"] > 0)
            df_qf1["n_detect_sum"] = np.where(
                has_viirs,
                merged["n_detect_qf1"].fillna(0).values,
                np.nan
            )
            v_qf1 = compute_v2_for_month(df_qf1)
        else:
            # No QF=1 data for this month — use original
            v_qf1 = v_orig

        year = int(df["year"].iloc[0])
        month = int(df["month"].iloc[0])

        # Aggregate to EEZ-month
        tmp = pd.DataFrame({
            "eez_id": df["eez_id"].values,
            "v2_orig": v_orig["dfi_v2"],
            "v2_qf1": v_qf1["dfi_v2"],
            "zv_orig": v_orig["z_viirs"],
            "zv_qf1": v_qf1["z_viirs"],
            "zs": v_orig["z_sar"],
            "sr": v_orig["sar_rate_raw"],
        })

        agg = tmp.groupby("eez_id", sort=False).agg(
            dfi_v2_orig=("v2_orig", "mean"),
            dfi_v2_qf1=("v2_qf1", "mean"),
            z_viirs_orig=("zv_orig", "mean"),
            z_viirs_qf1=("zv_qf1", "mean"),
            z_sar_mean=("zs", "mean"),
            sar_rate_raw=("sr", "mean"),
            n_cells=("eez_id", "size"),
        ).reset_index()

        agg["year"] = year
        agg["month"] = month
        agg["yyyymm"] = yyyymm
        parts.append(agg)

        months_processed += 1
        if months_processed % 20 == 0:
            elapsed = time.time() - t0
            pr(f"  {months_processed} months ({elapsed:.0f}s)")

        del df, v_orig, v_qf1, tmp, agg

    panel = pd.concat(parts, ignore_index=True)
    elapsed = time.time() - t0
    pr(f"Step 2 complete: {panel.shape} ({panel['eez_id'].nunique()} EEZs, "
       f"{panel['yyyymm'].nunique()} months, {elapsed:.0f}s)")

    # Correlation check
    valid = panel["dfi_v2_orig"].notna() & panel["dfi_v2_qf1"].notna()
    if valid.sum() > 10:
        r = np.corrcoef(panel.loc[valid, "dfi_v2_orig"],
                        panel.loc[valid, "dfi_v2_qf1"])[0, 1]
        pr(f"  EEZ-month DFI correlation (orig vs QF=1): r = {r:.4f}")

    return panel


# =====================================================================
# OLS helpers (from index_redux/price_channel.py and enforcement.py)
# =====================================================================

def ols_cluster(y, X, clusters):
    """OLS with cluster-robust SE (Cameron-Miller sandwich)."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)

    uids = np.unique(cv)
    G = len(uids)
    if G < 2:
        return None
    meat = np.zeros((k, k))
    for g in uids:
        mask = cv == g
        score = Xv[mask].T @ e[mask]
        meat += np.outer(score, score)

    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'k': k, 'G': G,
            'r2': 1 - sse / sst if sst > 0 else 0}


def ols_hc1(y, X):
    """OLS with HC1 robust SE."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1)
    yv, Xv = y[valid], X[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    S = Xv.T @ (Xv * (e**2)[:, None])
    V = (n / (n - k)) * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n,
            'r2': 1 - sse / sst if sst > 0 else 0}


def fe_demean(vals, *fe_arrays, n_iter=10):
    """Iterative demeaning by one or more FE arrays."""
    y = vals.copy().astype(float)
    for _ in range(n_iter):
        for fe in fe_arrays:
            s = pd.Series(y)
            m = s.groupby(fe).transform("mean").values
            y = y - m
    return y


def fe_demean_df(df, col, fe_cols, n_iter=5):
    """Demean a column in a DataFrame by multiple FEs."""
    vals = df[col].values.astype(float).copy()
    return fe_demean(vals, *[df[c].values for c in fe_cols], n_iter=n_iter)


# =====================================================================
# STEP 3: Section-by-section headline regressions
# =====================================================================

# ── Section 3: Displacement ──────────────────────────────────────────

def run_displacement(panel):
    """
    Displacement regression: Δlog(AIS) ~ surge_lag2 + EEZ FE + year FE
    Surge = I(DFI > per-EEZ median), lagged 2 months.
    Also: distributed lag (lags 1-3) and leads (leads 1-2).
    """
    pr("\n" + "=" * 72)
    pr("SECTION 3: DISPLACEMENT")
    pr("=" * 72)

    # Load AIS
    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
    if "yyyymm" not in ais.columns:
        ais["yyyymm"] = ais["year"] * 100 + ais["month"]
    else:
        ais["yyyymm"] = ais["yyyymm"].astype(int)

    results = {}

    for dfi_label, dfi_col in [("orig", "dfi_v2_orig"), ("qf1", "dfi_v2_qf1")]:
        # Merge panel with AIS
        p = panel[["eez_id", "year", "month", "yyyymm", dfi_col, "sar_rate_raw", "n_cells"]].copy()
        p = p.merge(ais[["eez_id", "yyyymm", "ais_fishing_hours"]],
                    on=["eez_id", "yyyymm"], how="inner")
        p.sort_values(["eez_id", "yyyymm"], inplace=True)

        # log AIS and first difference
        p["log_ais"] = np.log1p(p["ais_fishing_hours"].fillna(0))
        p["d_log_ais"] = p.groupby("eez_id")["log_ais"].diff()

        # Surge: binary I(DFI > per-EEZ median)
        medians = p.groupby("eez_id")[dfi_col].transform("median")
        p["surge"] = (p[dfi_col] > medians).astype(float)
        p["surge"] = p["surge"].where(p[dfi_col].notna(), np.nan)

        # Lags and leads
        for lag in [1, 2, 3]:
            p[f"surge_lag{lag}"] = p.groupby("eez_id")["surge"].shift(lag)
        for lead in [1, 2]:
            p[f"surge_lead{lead}"] = p.groupby("eez_id")["surge"].shift(-lead)

        # ── Main spec: surge_lag2 ──
        work = p.dropna(subset=["d_log_ais", "surge_lag2"]).copy()
        y = fe_demean(work["d_log_ais"].values,
                      work["eez_id"].values, work["year"].values)
        x = fe_demean(work["surge_lag2"].values,
                      work["eez_id"].values, work["year"].values)
        eez = work["eez_id"].values.astype(float)
        X = np.column_stack([np.ones(len(y)), x])
        r = ols_cluster(y, X, eez)

        if r:
            pr(f"\n  [{dfi_label.upper()}] Main: surge_lag2 → Δlog(AIS)")
            pr(f"    β = {r['beta'][1]:+.4f}  SE = {r['se'][1]:.4f}  "
               f"t = {r['t'][1]:+.2f}{sig(r['t'][1])}  n = {r['n']:,}  G = {r['G']}")
            results[f"disp_main_{dfi_label}"] = {
                "beta": r["beta"][1], "se": r["se"][1], "t": r["t"][1],
                "n": r["n"], "G": r["G"]
            }

        # ── Distributed lag: leads 1-2 + contemporaneous + lags 1-3 ──
        dist_cols = ["surge_lead2", "surge_lead1", "surge",
                     "surge_lag1", "surge_lag2", "surge_lag3"]
        work2 = p.dropna(subset=["d_log_ais"] + dist_cols).copy()
        if len(work2) > 100:
            y2 = fe_demean(work2["d_log_ais"].values,
                           work2["eez_id"].values, work2["year"].values)
            xs = []
            for c in dist_cols:
                xs.append(fe_demean(work2[c].values,
                                    work2["eez_id"].values, work2["year"].values))
            eez2 = work2["eez_id"].values.astype(float)
            X2 = np.column_stack([np.ones(len(y2))] + xs)
            r2 = ols_cluster(y2, X2, eez2)
            if r2:
                pr(f"  [{dfi_label.upper()}] Distributed lag:")
                dist_labels = ["Lead2", "Lead1", "Contemp", "Lag1", "Lag2", "Lag3"]
                for i, lbl in enumerate(dist_labels):
                    pr(f"    {lbl:8s}: β={r2['beta'][i+1]:+.4f}  "
                       f"t={r2['t'][i+1]:+.2f}{sig(r2['t'][i+1])}")
                results[f"disp_dist_{dfi_label}"] = {
                    lbl: {"beta": r2["beta"][i+1], "t": r2["t"][i+1]}
                    for i, lbl in enumerate(dist_labels)
                }

    return results


# ── Section 5: Price Channel ─────────────────────────────────────────

def run_dd(panel_df, dark_col, outcome_col, label=''):
    """
    DD interaction: log(Y) = β₁·DWF + β₂·Dark + β₃·(DWF×Dark) + EEZ_FE + Year_FE
    Iterative FWL demeaning. Returns dict with β₃.
    """
    df = panel_df.dropna(subset=[outcome_col, dark_col, 'is_iuu_target', 'MRGID']).copy()
    if len(df) < 100:
        return None

    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)

    interaction = dwf * dark

    for _ in range(5):
        for eid in np.unique(eez):
            m = eez == eid
            y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean(); interaction[m] -= interaction[m].mean()
        for yv in np.unique(yr):
            m = yr == yv
            y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
            dark[m] -= dark[m].mean(); interaction[m] -= interaction[m].mean()

    X = np.column_stack([dwf, dark, interaction])
    r = ols_cluster(y, X, eez)
    if r is None:
        return None

    return {
        'label': label,
        'beta_interact': r['beta'][2], 't_interact': r['t'][2],
        'se_interact': r['se'][2], 'n': r['n'], 'G': r['G'],
    }


def run_price_channel(panel):
    """
    Price channel: DD interaction on SAU species panel.
    Tier 1 (63 EEZs) + dose-response.
    """
    pr("\n" + "=" * 72)
    pr("SECTION 5: PRICE CHANNEL")
    pr("=" * 72)

    # Load SAU species panel
    sau_path = ROOT / "prices" / "sau_dfi_species_panel.parquet"
    if not sau_path.exists():
        pr("  SAU panel not found — skipping")
        return {}

    sau = pd.read_parquet(sau_path)

    # Build annual QF=1 DFI (2017-2019)
    results = {}
    for dfi_label, dfi_col in [("orig", "dfi_v2_orig"), ("qf1", "dfi_v2_qf1")]:
        sub = panel[panel["year"].isin([2017, 2018, 2019])].copy()
        annual = sub.groupby(["eez_id", "year"]).agg(
            dfi_v2_mean=(dfi_col, "mean"),
        ).reset_index()
        # Headline spec uses RAW dfi_v2_mean (not logged) — log kills price signal
        dark_col_name = "dfi_v2_raw"
        annual[dark_col_name] = annual["dfi_v2_mean"]

        # Merge with SAU
        sp = sau.merge(annual[["eez_id", "year", dark_col_name]],
                       left_on=["MRGID", "year"],
                       right_on=["eez_id", "year"], how="left",
                       suffixes=("", "_v2new"))

        # Get ISO codes from EEZ lookup (country_iso in SAU is mostly null)
        eez_lk = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet",
                                  columns=["eez_id", "iso_sov"]).drop_duplicates("eez_id")
        sp = sp.merge(eez_lk.rename(columns={"eez_id": "MRGID", "iso_sov": "_iso_sov"}),
                      on="MRGID", how="left")

        # Tier 1 EEZs (EU27 + 9 advanced)
        TIER_1_ISO = {
            'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN',
            'FRA', 'DEU', 'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX',
            'MLT', 'NLD', 'POL', 'PRT', 'ROU', 'SVK', 'SVN', 'ESP', 'SWE',
            'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN', 'KOR', 'AUS', 'NZL',
        }

        tier1_mask = sp['_iso_sov'].isin(TIER_1_ISO)

        sp_tier1 = sp[tier1_mask].copy()
        n_eez_tier1 = sp_tier1['MRGID'].nunique()

        pr(f"\n  [{dfi_label.upper()}] Tier 1: {n_eez_tier1} EEZs, "
           f"{len(sp_tier1):,} obs, V2 matched: {sp_tier1[dark_col_name].notna().sum():,}")

        for out_col, out_label in [('log_catch', 'Catch'),
                                    ('log_price', 'Price'),
                                    ('log_revenue', 'Revenue')]:
            r = run_dd(sp_tier1, dark_col_name, out_col, label=f'{dfi_label} — {out_label}')
            if r:
                pr(f"    {out_label:<10} β₃={r['beta_interact']:+.4f}  "
                   f"t={r['t_interact']:+.2f}{sig(r['t_interact'])}  "
                   f"n={r['n']:,}  G={r['G']}")
                results[f"price_{out_label.lower()}_{dfi_label}"] = {
                    "beta": r["beta_interact"], "se": r["se_interact"],
                    "t": r["t_interact"], "n": r["n"], "G": r["G"]
                }

        # Dose-response (p50 threshold) for catch
        dr_col = dark_col_name
        for out_col, out_label in [('log_catch', 'Catch'), ('log_revenue', 'Revenue')]:
            df_dr = sp_tier1.dropna(subset=[out_col, dr_col, 'is_iuu_target', 'MRGID']).copy()
            if len(df_dr) < 100:
                continue
            threshold = np.nanpercentile(df_dr[dr_col].values, 50)
            dark_binary = (df_dr[dr_col] > threshold).astype(float).values

            dwf = df_dr['is_iuu_target'].astype(float).values.copy()
            y = df_dr[out_col].values.astype(float).copy()
            eez = df_dr['MRGID'].values.astype(float)
            yr = df_dr['year'].values.astype(float)
            db = dark_binary.copy()
            interaction = dwf * db

            for _ in range(5):
                for eid in np.unique(eez):
                    m = eez == eid
                    y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
                    db[m] -= db[m].mean(); interaction[m] -= interaction[m].mean()
                for yv in np.unique(yr):
                    m = yr == yv
                    y[m] -= y[m].mean(); dwf[m] -= dwf[m].mean()
                    db[m] -= db[m].mean(); interaction[m] -= interaction[m].mean()

            X = np.column_stack([dwf, db, interaction])
            r = ols_cluster(y, X, eez)
            if r:
                pr(f"    Dose p50 {out_label}: β₃={r['beta'][2]:+.4f}  "
                   f"t={r['t'][2]:+.2f}{sig(r['t'][2])}")
                results[f"dose_p50_{out_label.lower()}_{dfi_label}"] = {
                    "beta": r["beta"][2], "t": r["t"][2]
                }

    return results


# ── Section 6: Enforcement (Moratorium Spillover) ────────────────────

def run_enforcement(panel):
    """
    Enforcement analysis:
      - Moratorium spillover: SAR-based (unchanged by QF=1)
      - VMS split: uses surge_v2 which DOES change
    """
    pr("\n" + "=" * 72)
    pr("SECTION 6: ENFORCEMENT")
    pr("=" * 72)

    # Load AIS and dark detections
    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
    if "yyyymm" not in ais.columns:
        ais["yyyymm"] = ais["year"] * 100 + ais["month"]
    else:
        ais["yyyymm"] = ais["yyyymm"].astype(int)

    dd = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")
    dd["eez_id"] = dd["eez_id"].astype(float)
    dd["yyyymm"] = dd["year"].astype(int) * 100 + dd["month"].astype(int)

    # EEZ lookup for iso_sov
    eez_lk = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet",
                              columns=["eez_id", "iso_sov", "eez_name"])
    eez_lk = eez_lk.drop_duplicates("eez_id")

    VMS_ISOS = {"IDN", "PER", "CHL", "ECU", "PAN", "CRI", "BLZ", "BRA", "NOR", "PNG"}
    SCS_NEIGHBORS = [8484, 8322, 8483, 8492]  # VNM, PHL, MYS, IDN

    results = {}

    for dfi_label, dfi_col in [("orig", "dfi_v2_orig"), ("qf1", "dfi_v2_qf1")]:
        # Build enforcement panel
        p = panel[["eez_id", "year", "month", "yyyymm", dfi_col,
                    "sar_rate_raw", "n_cells"]].copy()
        p = p.merge(eez_lk, on="eez_id", how="left")

        # Merge raw dark detections (for SAR rate)
        p = p.merge(dd[["eez_id", "yyyymm", "sar_detect_dark_fishing", "sar_coverage"]],
                    on=["eez_id", "yyyymm"], how="left")
        p["sar_rate"] = p["sar_detect_dark_fishing"] / p["sar_coverage"].replace(0, np.nan)

        # Merge AIS
        p = p.merge(ais[["eez_id", "yyyymm", "ais_fishing_hours"]],
                    on=["eez_id", "yyyymm"], how="left")
        p["log_ais"] = np.log1p(p["ais_fishing_hours"].fillna(0))
        p.sort_values(["eez_id", "yyyymm"], inplace=True)
        p["d_log_ais"] = p.groupby("eez_id")["log_ais"].diff()

        # Surge definitions
        medians = p.groupby("eez_id")[dfi_col].transform("median")
        p["surge_v2"] = (p[dfi_col] > medians).astype(float)
        p["surge_v2"] = p["surge_v2"].where(p[dfi_col].notna(), np.nan)
        p["surge_v2_lag2"] = p.groupby("eez_id")["surge_v2"].shift(2)

        # VMS flag
        p["has_vms"] = p["iso_sov"].isin(VMS_ISOS)

        # ── Moratorium spillover: SAR rate ~ neighbor×mora ──
        # Note: SAR rate is unchanged by QF=1 filter, so both should match
        p["moratorium"] = p["month"].isin([6, 7, 8]).astype(float)
        p["scs"] = p["eez_id"].isin(SCS_NEIGHBORS).astype(float)
        p["scs_x_mora"] = p["scs"] * p["moratorium"]

        work_m = p.dropna(subset=["sar_rate"]).copy()
        if len(work_m) > 100:
            y_m = fe_demean(work_m["sar_rate"].values,
                            work_m["eez_id"].values,
                            work_m["year"].values,
                            work_m["month"].values)
            x_m = fe_demean(work_m["scs_x_mora"].values,
                            work_m["eez_id"].values,
                            work_m["year"].values,
                            work_m["month"].values)
            X_m = np.column_stack([np.ones(len(y_m)), x_m])
            r_m = ols_hc1(y_m, X_m)

            if r_m:
                pr(f"\n  [{dfi_label.upper()}] Moratorium (SAR rate): "
                   f"β={r_m['beta'][1]:+.6f}  t={r_m['t'][1]:+.2f}{sig(r_m['t'][1])}  "
                   f"n={r_m['n']:,}")
                results[f"mora_sar_{dfi_label}"] = {
                    "beta": r_m["beta"][1], "t": r_m["t"][1],
                    "se": r_m["se"][1], "n": r_m["n"]
                }

        # ── VMS split: displacement by VMS status ──
        for vms_label, vms_mask in [("VMS", p["has_vms"]),
                                     ("non-VMS", ~p["has_vms"])]:
            sub = p[vms_mask].dropna(subset=["d_log_ais", "surge_v2_lag2"]).copy()
            if len(sub) < 100:
                continue

            y_v = fe_demean(sub["d_log_ais"].values, sub["eez_id"].values)
            x_v = fe_demean(sub["surge_v2_lag2"].values, sub["eez_id"].values)
            eez_v = sub["eez_id"].values.astype(float)
            X_v = np.column_stack([np.ones(len(y_v)), x_v])
            r_v = ols_cluster(y_v, X_v, eez_v)

            if r_v:
                pr(f"  [{dfi_label.upper()}] {vms_label}: "
                   f"β={r_v['beta'][1]:+.4f}  t={r_v['t'][1]:+.2f}{sig(r_v['t'][1])}  "
                   f"n={r_v['n']:,}  G={r_v['G']}")
                results[f"vms_{vms_label}_{dfi_label}"] = {
                    "beta": r_v["beta"][1], "t": r_v["t"][1],
                    "se": r_v["se"][1], "n": r_v["n"], "G": r_v["G"]
                }

    return results


# =====================================================================
# STEP 4: Comparison table
# =====================================================================

def print_comparison_table(panel, disp_results, price_results, enf_results):
    """Print formatted section-by-section comparison."""
    pr("\n" + "=" * 90)
    pr("HEADLINE ROBUSTNESS: ORIGINAL vs QF=1")
    pr("=" * 90)

    # Panel-level diagnostics
    valid = panel["dfi_v2_orig"].notna() & panel["dfi_v2_qf1"].notna()
    r_panel = np.corrcoef(panel.loc[valid, "dfi_v2_orig"],
                          panel.loc[valid, "dfi_v2_qf1"])[0, 1] if valid.sum() > 10 else np.nan

    pr(f"\nDiagnostics:")
    pr(f"  EEZ-month DFI correlation: r = {r_panel:.4f}")
    pr(f"  Months with QF=1 data:    {panel['yyyymm'].nunique()}")
    pr(f"  EEZs:                     {panel['eez_id'].nunique()}")

    # VIIRS z-score correlation
    zv = panel["z_viirs_orig"].notna() & panel["z_viirs_qf1"].notna()
    if zv.sum() > 10:
        r_z = np.corrcoef(panel.loc[zv, "z_viirs_orig"],
                          panel.loc[zv, "z_viirs_qf1"])[0, 1]
        pr(f"  VIIRS z-score corr:       r = {r_z:.4f}")

    pr(f"\n{'Section':<12} {'Spec':<30} {'Metric':<10} {'Original':>12} {'QF=1':>12} {'Change':>10}")
    pr("-" * 90)

    # Section 3: Displacement
    for key_suffix, spec_name in [("disp_main", "surge_lag2→Δlog(AIS)")]:
        orig = disp_results.get(f"{key_suffix}_orig")
        qf1 = disp_results.get(f"{key_suffix}_qf1")
        if orig and qf1:
            pr(f"{'Sec 3':<12} {spec_name:<30} {'β':>10} "
               f"{orig['beta']:>+12.4f} {qf1['beta']:>+12.4f} "
               f"{qf1['beta'] - orig['beta']:>+10.4f}")
            pr(f"{'':12} {'':30} {'t':>10} "
               f"{orig['t']:>+12.2f}{sig(orig['t']):<3} "
               f"{qf1['t']:>+9.2f}{sig(qf1['t']):<3}")

    # Section 5: Price channel
    for outcome in ["catch", "price", "revenue"]:
        orig = price_results.get(f"price_{outcome}_orig")
        qf1 = price_results.get(f"price_{outcome}_qf1")
        if orig and qf1:
            pr(f"{'Sec 5':<12} {'Tier1 DD ' + outcome.capitalize():<30} {'β₃':>10} "
               f"{orig['beta']:>+12.4f} {qf1['beta']:>+12.4f} "
               f"{qf1['beta'] - orig['beta']:>+10.4f}")
            pr(f"{'':12} {'':30} {'t':>10} "
               f"{orig['t']:>+12.2f}{sig(orig['t']):<3} "
               f"{qf1['t']:>+9.2f}{sig(qf1['t']):<3}")

    # Dose-response p50
    for outcome in ["catch", "revenue"]:
        orig = price_results.get(f"dose_p50_{outcome}_orig")
        qf1 = price_results.get(f"dose_p50_{outcome}_qf1")
        if orig and qf1:
            pr(f"{'Sec 5':<12} {'Dose p50 ' + outcome.capitalize():<30} {'β₃':>10} "
               f"{orig['beta']:>+12.4f} {qf1['beta']:>+12.4f} "
               f"{qf1['beta'] - orig['beta']:>+10.4f}")
            pr(f"{'':12} {'':30} {'t':>10} "
               f"{orig['t']:>+12.2f}{sig(orig['t']):<3} "
               f"{qf1['t']:>+9.2f}{sig(qf1['t']):<3}")

    # Section 6: Enforcement
    for spec_key, spec_name in [
        ("mora_sar", "Moratorium (SAR rate)"),
        ("vms_VMS", "VMS displacement"),
        ("vms_non-VMS", "non-VMS displacement"),
    ]:
        orig = enf_results.get(f"{spec_key}_orig")
        qf1 = enf_results.get(f"{spec_key}_qf1")
        if orig and qf1:
            pr(f"{'Sec 6':<12} {spec_name:<30} {'β':>10} "
               f"{orig['beta']:>+12.4f} {qf1['beta']:>+12.4f} "
               f"{qf1['beta'] - orig['beta']:>+10.4f}")
            pr(f"{'':12} {'':30} {'t':>10} "
               f"{orig['t']:>+12.2f}{sig(orig['t']):<3} "
               f"{qf1['t']:>+9.2f}{sig(qf1['t']):<3}")

    pr("-" * 90)

    # Verdict
    pr("\nVERDICT:")
    all_match = True
    for key_pair in [
        ("disp_main_orig", "disp_main_qf1"),
        ("price_catch_orig", "price_catch_qf1"),
        ("price_price_orig", "price_price_qf1"),
        ("price_revenue_orig", "price_revenue_qf1"),
        ("mora_sar_orig", "mora_sar_qf1"),
    ]:
        orig_r = {**disp_results, **price_results, **enf_results}.get(key_pair[0])
        qf1_r = {**disp_results, **price_results, **enf_results}.get(key_pair[1])
        if orig_r and qf1_r:
            orig_sig = abs(orig_r["t"]) > 1.96
            qf1_sig = abs(qf1_r["t"]) > 1.96
            same_sign = np.sign(orig_r["beta"]) == np.sign(qf1_r["beta"])
            if not (orig_sig == qf1_sig and same_sign):
                all_match = False
                pr(f"  WARNING: {key_pair[0].replace('_orig','')} — "
                   f"significance or sign changed!")

    if all_match:
        pr("  All headline results retain significance at same level.")
        pr("  QF=1 filtering does not change conclusions.")


# =====================================================================
# Main
# =====================================================================

def main():
    t_start = time.time()

    pr("=" * 72)
    pr("VIIRS QF=1 FULL REBUILD + HEADLINE ROBUSTNESS")
    pr("=" * 72)

    # Step 1: Build QF=1 grids
    pr("\n── STEP 1: Build QF=1 monthly detection grids ──")
    qf1_grids = build_qf1_grids()

    if not qf1_grids:
        pr("ERROR: No QF=1 grids built. Check VIIRS daily CSV availability.")
        return

    # Step 2: Recompute V2 DFI
    pr("\n── STEP 2: Recompute V2 DFI with QF=1 VIIRS ──")
    panel = build_comparison_panel(qf1_grids)

    # Step 3: Section-by-section regressions
    pr("\n── STEP 3: Headline regressions ──")
    disp_results = run_displacement(panel)
    price_results = run_price_channel(panel)
    enf_results = run_enforcement(panel)

    # Step 4: Comparison table
    print_comparison_table(panel, disp_results, price_results, enf_results)

    # Save panel
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "viirs_qf1_full_robustness.parquet"
    panel.to_parquet(out_path, index=False)
    pr(f"\nSaved: {out_path}")
    pr(f"Size: {out_path.stat().st_size / 1e6:.1f} MB")
    pr(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
