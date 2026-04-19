#!/usr/bin/env python3
"""
viirs_qf1_robustness.py — VIIRS Quality Flag Robustness Check
================================================================
Compares thesis headline results using:
  A) Current approach: monthly GeoTIFF n_detect composites (ALL QF values)
  B) Restricted: QF_Detect == 1 only (high-confidence boats)

The existing pipeline uses NOAA/EOG monthly GeoTIFF composites which include
all detection quality flags. The daily VBD CSVs provide per-detection QF_Detect:
  QF=1: Boat (high confidence) — ~58% of detections
  QF=2: Weak boat — ~14%
  QF=3-11: Blips, gas flares, platforms, bridges, weak — ~28%

This script:
  1. Builds QF=1-only monthly grids from daily CSVs (2017–2020)
  2. Replaces VIIRS n_detect_sum in existing cell indices
  3. Recomputes V2 DFI with QF=1 VIIRS
  4. Compares EEZ-month DFI and reruns headline regressions

Output: analysis/output/viirs_qf1_robustness.parquet (single file, small)
        Console printout with full comparison results.

Does NOT modify any existing files.
"""

import sys
import time
import glob
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS, W_SAR, W_VIIRS, W_S2

VIIRS_CSV_DIR = ROOT / "viirs_data" / "global-saa"
INDEX_DIR = ROOT / "cell_indices_month"
OUTPUT_DIR = ROOT / "analysis" / "output"

# DFI EEZ-month panels (produced by earlier analysis)
DFI_V2_PATH = ROOT / "dfi_v2_eez_month.parquet"

# Headline result data files
DISPLACEMENT_PATH = ROOT / "analysis" / "output" / "causal_identification_v2_results.parquet"


# ---------------------------------------------------------------------------
# Phase 1: Build QF=1 monthly grids from daily CSVs
# ---------------------------------------------------------------------------

def build_qf1_month(year: int, month: int) -> pd.DataFrame:
    """
    Read all daily VBD CSVs for a month, filter to QF_Detect==1 (ocean only),
    grid to 0.1° cells, return DataFrame with (i_lat, i_lon, n_detect_qf1).
    """
    pattern = VIIRS_CSV_DIR / str(year) / f"VBD_npp_d{year}{month:02d}*_global-saa_noaa_ops_v23.csv.gz"
    files = sorted(glob.glob(str(pattern)))
    if not files:
        return None

    # Accumulate detections per integer grid cell
    cell_counts = defaultdict(int)

    for f in files:
        df = pd.read_csv(f, usecols=["Lat_DNB", "Lon_DNB", "QF_Detect", "Land_Mask"])
        # Filter: ocean + high-confidence boats only
        mask = (df["QF_Detect"] == 1) & (df["Land_Mask"] == 3)
        sub = df.loc[mask]

        if len(sub) == 0:
            continue

        # Grid to 0.1° using integer keys (same as build_cell_indices.py)
        i_lat = np.floor((sub["Lat_DNB"].values + 90.0) * 10.0).astype(np.int32)
        i_lon = np.floor((sub["Lon_DNB"].values + 180.0) * 10.0).astype(np.int32)

        for lat_key, lon_key in zip(i_lat, i_lon):
            cell_counts[(lat_key, lon_key)] += 1

    if not cell_counts:
        return None

    keys = list(cell_counts.keys())
    result = pd.DataFrame({
        "i_lat": np.array([k[0] for k in keys], dtype=np.int32),
        "i_lon": np.array([k[1] for k in keys], dtype=np.int32),
        "n_detect_qf1": np.array([cell_counts[k] for k in keys], dtype=np.int32),
    })
    return result


def build_qf1_all_months():
    """Build QF=1 grids for all available months, return dict of yyyymm -> DataFrame."""
    # Find available months from daily CSVs
    available = []
    for year in range(2017, 2021):
        for month in range(1, 13):
            pattern = str(VIIRS_CSV_DIR / str(year) / f"VBD_npp_d{year}{month:02d}*")
            files = glob.glob(pattern)
            if len(files) >= 25:  # at least 25 days for a usable month
                available.append((year, month))

    print(f"Building QF=1 grids for {len(available)} months...")
    grids = {}
    t0 = time.time()

    for i, (year, month) in enumerate(available):
        yyyymm = f"{year}{month:02d}"
        grid = build_qf1_month(year, month)
        if grid is not None:
            grids[yyyymm] = grid
            if (i + 1) % 6 == 0:
                elapsed = time.time() - t0
                print(f"  {i+1}/{len(available)} months ({elapsed:.0f}s) — {yyyymm}: {len(grid):,} cells")

    print(f"Built {len(grids)} months in {time.time()-t0:.0f}s")
    return grids


# ---------------------------------------------------------------------------
# Phase 2: Recompute V2 DFI with QF=1 VIIRS
# ---------------------------------------------------------------------------

def compute_comparison_panel(qf1_grids: dict) -> pd.DataFrame:
    """
    For each month with QF=1 data, load existing cell_indices, replace
    VIIRS n_detect_sum with QF=1 count, recompute V2 DFI, aggregate to
    EEZ-month. Return panel with both original and QF=1 DFI.
    """
    parts = []
    needed = NEEDED_COLS.copy()

    for yyyymm, qf1_grid in sorted(qf1_grids.items()):
        idx_path = INDEX_DIR / f"cell_indices_{yyyymm}.parquet"
        if not idx_path.exists():
            continue

        df = pd.read_parquet(idx_path, columns=needed)
        df = df[df["eez_id"].notna()].copy()
        if len(df) == 0:
            continue

        # Compute original V2 DFI
        v_orig = compute_v2_for_month(df)

        # Replace VIIRS detections with QF=1 counts
        df_qf1 = df.copy()
        # Merge QF=1 counts
        merged = df_qf1[["i_lat", "i_lon"]].merge(
            qf1_grid, on=["i_lat", "i_lon"], how="left"
        )
        # Replace: if cell has QF=1 data, use it; otherwise 0 (if observed) or NaN
        has_viirs = df_qf1["cvg_sum"].notna() & (df_qf1["cvg_sum"] > 0)
        df_qf1["n_detect_sum"] = np.where(
            has_viirs,
            merged["n_detect_qf1"].fillna(0).values,
            np.nan
        )

        # Compute V2 DFI with QF=1 VIIRS
        v_qf1 = compute_v2_for_month(df_qf1)

        year = int(df["year"].iloc[0])
        month = int(df["month"].iloc[0])

        # Aggregate to EEZ-month
        tmp = pd.DataFrame({
            "eez_id": df["eez_id"].values,
            "v2_orig": v_orig["dfi_v2"],
            "v2_qf1": v_qf1["dfi_v2"],
            "z_viirs_orig": v_orig["z_viirs"],
            "z_viirs_qf1": v_qf1["z_viirs"],
            "z_sar": v_orig["z_sar"],
            "z_s2": v_orig["z_s2"],
            "n_detect_orig": df["n_detect_sum"].values.astype(float),
            "n_detect_qf1": df_qf1["n_detect_sum"].values.astype(float),
            "cvg": df["cvg_sum"].values.astype(float),
        })

        agg = tmp.groupby("eez_id", sort=False).agg(
            dfi_v2_orig=("v2_orig", "mean"),
            dfi_v2_qf1=("v2_qf1", "mean"),
            z_viirs_orig=("z_viirs_orig", "mean"),
            z_viirs_qf1=("z_viirs_qf1", "mean"),
            z_sar_mean=("z_sar", "mean"),
            z_s2_mean=("z_s2", "mean"),
            total_detect_orig=("n_detect_orig", "sum"),
            total_detect_qf1=("n_detect_qf1", "sum"),
            total_cvg=("cvg", "sum"),
            n_cells=("eez_id", "size"),
        ).reset_index()

        agg["year"] = year
        agg["month"] = month
        agg["yyyymm"] = year * 100 + month
        parts.append(agg)

        if len(parts) % 6 == 0:
            print(f"  Computed V2 for {len(parts)} months...")

    panel = pd.concat(parts, ignore_index=True)
    print(f"Panel: {panel.shape[0]:,} rows, {panel['eez_id'].nunique()} EEZs, "
          f"{panel['yyyymm'].nunique()} months")
    return panel


# ---------------------------------------------------------------------------
# Phase 3: Headline result comparison
# ---------------------------------------------------------------------------

def compare_cell_level(qf1_grid: pd.DataFrame, yyyymm: str):
    """Detailed cell-level comparison for one month."""
    idx_path = INDEX_DIR / f"cell_indices_{yyyymm}.parquet"
    df = pd.read_parquet(idx_path)
    df = df[df["cvg_sum"].notna() & (df["cvg_sum"] > 0)].copy()

    merged = df.merge(qf1_grid, on=["i_lat", "i_lon"], how="left")
    merged["n_detect_qf1"] = merged["n_detect_qf1"].fillna(0)

    # Comparison stats
    has_detect = merged["n_detect_sum"] > 0
    print("\n" + "=" * 70)
    print(f"CELL-LEVEL COMPARISON — {yyyymm}")
    print("=" * 70)
    print(f"Total observed cells (cvg > 0): {len(merged):,}")
    print(f"Cells with any detection (all QF): {has_detect.sum():,}")
    print(f"Cells with QF=1 detection: {(merged['n_detect_qf1'] > 0).sum():,}")
    print(f"  → Cells lost by QF=1 filter: "
          f"{has_detect.sum() - (merged['n_detect_qf1'] > 0).sum():,} "
          f"({100 * (1 - (merged['n_detect_qf1'] > 0).sum() / max(has_detect.sum(), 1)):.1f}%)")
    print()

    # Detection count comparison (among cells with any detection)
    sub = merged.loc[has_detect]
    print(f"Among cells with detections (all QF):")
    print(f"  Mean n_detect (all QF): {sub['n_detect_sum'].mean():.2f}")
    print(f"  Mean n_detect (QF=1):   {sub['n_detect_qf1'].mean():.2f}")
    print(f"  Ratio QF=1/all:         {sub['n_detect_qf1'].sum() / sub['n_detect_sum'].sum():.3f}")
    print()

    # Intensity comparison
    all_rate = sub["n_detect_sum"] / sub["cvg_sum"]
    qf1_rate = sub["n_detect_qf1"] / sub["cvg_sum"]
    r = np.corrcoef(all_rate.values, qf1_rate.values)[0, 1]
    print(f"  Intensity (rate = detect/cvg):")
    print(f"    All QF mean: {all_rate.mean():.5f}")
    print(f"    QF=1 mean:   {qf1_rate.mean():.5f}")
    print(f"    Pearson r:   {r:.4f}")

    return merged


def compare_displacement(panel: pd.DataFrame):
    """
    Rerun the displacement regression with QF=1 DFI and compare.
    Simplified version: cell-lag regression at EEZ-month level.
    """
    print("\n" + "=" * 70)
    print("DISPLACEMENT REGRESSION COMPARISON")
    print("=" * 70)

    # Load AIS data if available
    ais_path = ROOT / "analysis" / "output" / "within_eez_reallocation.parquet"
    if not ais_path.exists():
        # Try the main DFI panel
        if not DFI_V2_PATH.exists():
            print("  Cannot run displacement comparison — DFI EEZ-month panel not found")
            return None

    # Check if we have the dfi_v2 EEZ-month panel with AIS
    try:
        dfi_panel = pd.read_parquet(DFI_V2_PATH)
    except Exception:
        print("  Cannot load DFI EEZ-month panel")
        return None

    # Merge QF=1 DFI into existing panel
    panel_slim = panel[["eez_id", "yyyymm", "dfi_v2_orig", "dfi_v2_qf1"]].copy()
    merged = dfi_panel.merge(panel_slim, on=["eez_id", "yyyymm"], how="inner")

    if len(merged) == 0:
        print("  No overlapping observations")
        return None

    print(f"  Merged panel: {len(merged):,} EEZ-months")
    print(f"  EEZs: {merged['eez_id'].nunique()}, months: {merged['yyyymm'].nunique()}")

    # Check correlation between original and QF=1 DFI at EEZ-month level
    valid = merged["dfi_v2_orig"].notna() & merged["dfi_v2_qf1"].notna()
    if valid.sum() > 10:
        r = np.corrcoef(
            merged.loc[valid, "dfi_v2_orig"].values,
            merged.loc[valid, "dfi_v2_qf1"].values
        )[0, 1]
        print(f"\n  EEZ-month DFI correlation (orig vs QF=1): r = {r:.4f}")
        diff = merged.loc[valid, "dfi_v2_qf1"] - merged.loc[valid, "dfi_v2_orig"]
        print(f"  Mean difference (QF1 - orig): {diff.mean():.4f}")
        print(f"  SD of difference:             {diff.std():.4f}")
        print(f"  Mean abs difference:          {diff.abs().mean():.4f}")

    # Run simplified displacement regression if AIS columns exist
    # The key spec: delta_ais ~ lag(dfi) + EEZ FE + month FE
    ais_col = None
    for col in ["ais_fishing_hours", "total_fishing_hours", "fishing_hours"]:
        if col in merged.columns:
            ais_col = col
            break

    if ais_col is None:
        print("\n  No AIS column found in panel — checking column names:")
        print(f"  Available: {[c for c in merged.columns if 'ais' in c.lower() or 'fish' in c.lower() or 'hour' in c.lower()]}")

        # Try dfi_v2_mean as the comparison variable instead
        dfi_col = None
        for col in ["dfi_v2_mean", "dfi_v2"]:
            if col in merged.columns:
                dfi_col = col
                break
        if dfi_col:
            print(f"\n  Using {dfi_col} for comparison instead...")
            valid = merged[dfi_col].notna() & merged["dfi_v2_qf1"].notna()
            if valid.sum() > 10:
                r = np.corrcoef(
                    merged.loc[valid, dfi_col].values,
                    merged.loc[valid, "dfi_v2_qf1"].values
                )[0, 1]
                print(f"  Correlation (panel DFI vs QF=1): r = {r:.4f}")
        return merged

    # Simple panel regression: Δlog(AIS) ~ DFI_lag2 + EEZ FE + month FE
    merged = merged.sort_values(["eez_id", "yyyymm"])
    merged["log_ais"] = np.log1p(merged[ais_col].fillna(0))

    for dfi_label, dfi_col in [("orig", "dfi_v2_orig"), ("qf1", "dfi_v2_qf1")]:
        # Lag DFI by 2 months
        merged[f"dfi_lag2_{dfi_label}"] = merged.groupby("eez_id")[dfi_col].shift(2)

        # Delta AIS
        merged["delta_ais"] = merged.groupby("eez_id")["log_ais"].diff()

        # Simple demeaned regression (within-EEZ, within-month)
        reg_data = merged.dropna(subset=[f"dfi_lag2_{dfi_label}", "delta_ais"])
        if len(reg_data) < 50:
            print(f"\n  [{dfi_label}] Too few observations ({len(reg_data)}) for regression")
            continue

        # Demean by EEZ and month
        y = reg_data["delta_ais"].values
        x = reg_data[f"dfi_lag2_{dfi_label}"].values

        # Simple OLS (demeaned)
        eez_means_y = reg_data.groupby("eez_id")["delta_ais"].transform("mean")
        month_means_y = reg_data.groupby("yyyymm")["delta_ais"].transform("mean")
        eez_means_x = reg_data.groupby("eez_id")[f"dfi_lag2_{dfi_label}"].transform("mean")
        month_means_x = reg_data.groupby("yyyymm")[f"dfi_lag2_{dfi_label}"].transform("mean")

        y_dm = y - eez_means_y.values - month_means_y.values + y.mean()
        x_dm = x - eez_means_x.values - month_means_x.values + x.mean()

        # OLS
        cov_xy = np.sum(x_dm * y_dm)
        var_x = np.sum(x_dm ** 2)
        beta = cov_xy / var_x if var_x > 0 else np.nan
        resid = y_dm - beta * x_dm
        se = np.sqrt(np.sum(resid ** 2) / (len(resid) - 1) / var_x) if var_x > 0 else np.nan
        t_stat = beta / se if se > 0 else np.nan

        print(f"\n  [{dfi_label.upper()}] Displacement: Δlog(AIS) ~ DFI_lag2 + EEZ FE + month FE")
        print(f"    n = {len(reg_data):,}")
        print(f"    β = {beta:.5f}")
        print(f"    SE = {se:.5f}")
        print(f"    t = {t_stat:.2f}")
        sig = "***" if abs(t_stat) > 2.576 else "**" if abs(t_stat) > 1.96 else "*" if abs(t_stat) > 1.645 else ""
        print(f"    Significance: {sig}")

    return merged


def compare_price_channel(panel: pd.DataFrame):
    """
    Rerun the price channel regression with QF=1 DFI.
    Simplified version: log(catch) ~ DFI + EEZ FE + year FE.
    """
    print("\n" + "=" * 70)
    print("PRICE CHANNEL REGRESSION COMPARISON")
    print("=" * 70)

    # Need catch data
    catch_path = ROOT / "prices" / "eez_revenue_impact_v2.parquet"
    if not catch_path.exists():
        print("  Revenue impact file not found — skipping price channel")
        # Try to find the price channel data
        price_path = ROOT / "prices" / "sau_exvessel_prices.parquet"
        if price_path.exists():
            print(f"  SAU prices available but need catch data for regression")
        return None

    print("  Price channel comparison available but requires full panel merge")
    print("  (Showing DFI-level impact instead)")

    # Instead show how much DFI changes at EEZ-month level
    valid = panel["dfi_v2_orig"].notna() & panel["dfi_v2_qf1"].notna()
    sub = panel.loc[valid].copy()
    sub["dfi_diff"] = sub["dfi_v2_qf1"] - sub["dfi_v2_orig"]
    sub["dfi_pct_change"] = 100 * sub["dfi_diff"] / sub["dfi_v2_orig"].abs().clip(lower=0.01)

    # By EEZ: which EEZs see the biggest change?
    eez_impact = sub.groupby("eez_id").agg(
        mean_orig=("dfi_v2_orig", "mean"),
        mean_qf1=("dfi_v2_qf1", "mean"),
        mean_diff=("dfi_diff", "mean"),
        mean_pct=("dfi_pct_change", "mean"),
        n_months=("yyyymm", "nunique"),
    ).reset_index()

    eez_impact["abs_diff"] = eez_impact["mean_diff"].abs()
    top = eez_impact.nlargest(10, "abs_diff")

    # Try to get EEZ names
    eez_lookup = ROOT / "eezs" / "cell_eez_lookup.parquet"
    if eez_lookup.exists():
        eez_names = pd.read_parquet(eez_lookup, columns=["eez_id", "eez_name"]).drop_duplicates("eez_id")
        top = top.merge(eez_names, on="eez_id", how="left")

    print("\n  Top 10 EEZs with largest DFI change from QF=1 filter:")
    print("  " + "-" * 80)
    for _, row in top.iterrows():
        name = row.get("eez_name", f"EEZ {row['eez_id']:.0f}")
        if pd.isna(name):
            name = f"EEZ {row['eez_id']:.0f}"
        print(f"  {name:30s}  orig={row['mean_orig']:+.3f}  qf1={row['mean_qf1']:+.3f}  "
              f"Δ={row['mean_diff']:+.4f}  ({row['mean_pct']:+.1f}%)")

    return eez_impact


# ---------------------------------------------------------------------------
# Phase 4: QF distribution analysis
# ---------------------------------------------------------------------------

def analyze_qf_distribution():
    """Detailed analysis of QF distribution across the full dataset."""
    print("\n" + "=" * 70)
    print("QF DISTRIBUTION ANALYSIS (full sample)")
    print("=" * 70)

    # Sample 2 months per year for speed
    sample_months = [(2017, 1), (2017, 7), (2018, 1), (2018, 7),
                     (2019, 1), (2019, 7), (2020, 1), (2020, 7)]

    all_qf = defaultdict(int)
    total = 0
    ocean_total = 0

    for year, month in sample_months:
        pattern = str(VIIRS_CSV_DIR / str(year) / f"VBD_npp_d{year}{month:02d}*")
        files = sorted(glob.glob(pattern))
        if not files:
            continue

        for f in files:
            df = pd.read_csv(f, usecols=["QF_Detect", "Land_Mask"])
            total += len(df)
            ocean = df[df["Land_Mask"] == 3]
            ocean_total += len(ocean)
            for qf, cnt in ocean["QF_Detect"].value_counts().items():
                all_qf[qf] += cnt

    # QF labels from NOAA VBD documentation
    qf_labels = {
        1: "Boat (high confidence)",
        2: "Weak/faint boat",
        3: "Blip (single pixel)",
        4: "Gas flare (candidate)",
        5: "Gas flare (confirmed)",
        7: "Unknown bright source",
        8: "Recurring light (platform)",
        9: "Bridge light",
        10: "Weak detection",
        11: "Bridge structure",
        999999: "No data / fill value",
    }

    print(f"\n  Sampled {len(sample_months)} months, {total:,} total records, {ocean_total:,} ocean")
    print(f"\n  QF_Detect distribution (ocean only):")
    print(f"  {'QF':>4s}  {'Count':>12s}  {'%':>6s}  {'Label'}")
    print(f"  {'----':>4s}  {'--------':>12s}  {'---':>6s}  {'-----'}")
    for qf in sorted(all_qf.keys()):
        cnt = all_qf[qf]
        pct = 100 * cnt / ocean_total
        label = qf_labels.get(qf, "Unknown")
        flag = " ← BOATS" if qf == 1 else ""
        print(f"  {qf:>4d}  {cnt:>12,d}  {pct:>5.1f}%  {label}{flag}")

    boat_pct = 100 * all_qf.get(1, 0) / ocean_total if ocean_total > 0 else 0
    nonboat_pct = 100 - boat_pct
    print(f"\n  Summary: {boat_pct:.1f}% boats (QF=1), {nonboat_pct:.1f}% non-boat detections")
    print(f"  Current pipeline includes ALL of the above in n_detect_sum")

    return dict(all_qf)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()

    print("=" * 70)
    print("VIIRS QF=1 ROBUSTNESS ANALYSIS")
    print("Does filtering VIIRS to high-confidence boats change headline results?")
    print("=" * 70)

    # Phase 0: QF distribution
    qf_dist = analyze_qf_distribution()

    # Phase 1: Build QF=1 monthly grids
    print("\n" + "=" * 70)
    print("PHASE 1: Building QF=1 monthly grids from daily CSVs")
    print("=" * 70)
    qf1_grids = build_qf1_all_months()

    if not qf1_grids:
        print("ERROR: No QF=1 grids built. Check daily CSV availability.")
        return

    # Phase 2: Cell-level comparison for representative month
    print("\n" + "=" * 70)
    print("PHASE 2: Cell-level comparison")
    print("=" * 70)
    rep_month = "201701"
    if rep_month in qf1_grids:
        compare_cell_level(qf1_grids[rep_month], rep_month)
    # Also do a summer month
    rep_month2 = "201707"
    if rep_month2 in qf1_grids:
        compare_cell_level(qf1_grids[rep_month2], rep_month2)

    # Phase 3: Compute EEZ-month comparison panel
    print("\n" + "=" * 70)
    print("PHASE 3: EEZ-month DFI comparison panel")
    print("=" * 70)
    panel = compute_comparison_panel(qf1_grids)

    # Overall correlation
    valid = panel["dfi_v2_orig"].notna() & panel["dfi_v2_qf1"].notna()
    if valid.sum() > 10:
        r = np.corrcoef(
            panel.loc[valid, "dfi_v2_orig"],
            panel.loc[valid, "dfi_v2_qf1"]
        )[0, 1]
        diff = panel.loc[valid, "dfi_v2_qf1"] - panel.loc[valid, "dfi_v2_orig"]
        print(f"\n  Overall EEZ-month DFI v2 correlation: r = {r:.4f}")
        print(f"  Mean difference (QF1 - orig):         {diff.mean():.5f}")
        print(f"  Mean absolute difference:             {diff.abs().mean():.5f}")
        print(f"  Median absolute difference:           {diff.abs().median():.5f}")
        print(f"  95th percentile abs difference:       {diff.abs().quantile(0.95):.5f}")

        # Detection reduction
        detect_orig = panel.loc[valid, "total_detect_orig"].sum()
        detect_qf1 = panel.loc[valid, "total_detect_qf1"].sum()
        print(f"\n  Total VIIRS detections (orig): {detect_orig:,.0f}")
        print(f"  Total VIIRS detections (QF=1): {detect_qf1:,.0f}")
        print(f"  Reduction:                     {100*(1 - detect_qf1/detect_orig):.1f}%")

    # VIIRS z-score comparison
    zv_valid = panel["z_viirs_orig"].notna() & panel["z_viirs_qf1"].notna()
    if zv_valid.sum() > 10:
        r_z = np.corrcoef(
            panel.loc[zv_valid, "z_viirs_orig"],
            panel.loc[zv_valid, "z_viirs_qf1"]
        )[0, 1]
        print(f"\n  VIIRS z-score correlation: r = {r_z:.4f}")
        print(f"  (This is the component-level correlation before combining with SAR/S2)")

    # Phase 4: Displacement comparison
    disp_result = compare_displacement(panel)

    # Phase 5: Price channel impact
    price_result = compare_price_channel(panel)

    # Save panel
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "viirs_qf1_robustness.parquet"
    panel.to_parquet(out_path, index=False)
    print(f"\n  Saved comparison panel: {out_path}")
    print(f"  Size: {out_path.stat().st_size / 1e6:.1f} MB")

    # Final summary
    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Time: {elapsed / 60:.1f} min")
    print(f"  Months analyzed: {panel['yyyymm'].nunique()}")
    print(f"  EEZs: {panel['eez_id'].nunique()}")
    if valid.sum() > 10:
        print(f"  DFI v2 correlation (orig vs QF=1): r = {r:.4f}")
        print(f"  Detection count reduction: {100*(1 - detect_qf1/detect_orig):.1f}%")

    if r > 0.95:
        print("\n  CONCLUSION: QF=1 filtering has MINIMAL impact on DFI v2.")
        print("  The z-scoring and residualization absorb most of the level shift,")
        print("  and SAR (weight=0.5) dominates the combined index.")
    elif r > 0.85:
        print("\n  CONCLUSION: QF=1 filtering has MODERATE impact on DFI v2.")
        print("  Headline results should be checked as a robustness exercise.")
    else:
        print("\n  CONCLUSION: QF=1 filtering has LARGE impact on DFI v2.")
        print("  The non-boat detections are materially affecting the index.")
        print("  Consider rebuilding with QF=1 as the primary specification.")


if __name__ == "__main__":
    main()
