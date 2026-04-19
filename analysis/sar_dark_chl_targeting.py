"""
SAR dark (unmatched) fishing vessel targeting of high-chlorophyll waters,
stratified by distance to shore.

Tests whether SAR-detected dark vessels preferentially operate in
higher-CHL cells, and whether this targeting varies by distance band.

Approach:
  1. Build cell-level mean CHL across all 108 months.
  2. Extract distance-to-shore from cell_indices (static per cell).
  3. Flag cells with any SAR dark detections across all months.
  4. Compare CHL of detected vs non-detected cells, overall and
     within distance bands. Use Welch t-tests.
  5. Also run a monthly panel version: within each month, compare
     CHL of cells where SAR dark detections > 0 vs those with zero.

Output: analysis/output/sar_chl_targeting_results.parquet
"""

import glob
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/Users/chrisruano/Research/Thesis_redux"
CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
CI_DIR = os.path.join(ROOT, "cell_indices_month")
OUT_DIR = os.path.join(ROOT, "analysis", "output")

# ── 1. Build cell-level mean CHL across all months ──────────────────────

print("=" * 72)
print("STEP 1: Building cell-level mean CHL from 108 monthly files")
print("=" * 72)

chl_files = sorted(glob.glob(os.path.join(CHL_DIR, "chl_cell_month_*.parquet")))
print(f"  Found {len(chl_files)} CHL files")

chl_accum = []
for f in chl_files:
    df = pd.read_parquet(f, columns=["i_lat", "i_lon", "chl_mean", "chl_observed_flag"])
    # Keep only observed cells with valid CHL
    df = df[df["chl_observed_flag"] & df["chl_mean"].notna()].copy()
    chl_accum.append(df[["i_lat", "i_lon", "chl_mean"]])

chl_all = pd.concat(chl_accum, ignore_index=True)
del chl_accum

# Cell-level mean CHL (average across months)
chl_cell = (
    chl_all
    .groupby(["i_lat", "i_lon"], as_index=False)
    .agg(chl_mean_global=("chl_mean", "mean"),
         chl_n_months=("chl_mean", "count"))
)
del chl_all

print(f"  CHL cell-level: {len(chl_cell):,} cells with valid CHL")
print(f"  Mean CHL: {chl_cell['chl_mean_global'].mean():.4f} mg/m³")
print(f"  Median months observed: {chl_cell['chl_n_months'].median():.0f}")
print()

# ── 2. Extract distance-to-shore (static per cell) ──────────────────────

print("=" * 72)
print("STEP 2: Extracting distance-to-shore from cell_indices")
print("=" * 72)

# Load just one month to get the static distance column
# (it's the same in every month file)
ci_sample = pd.read_parquet(
    os.path.join(CI_DIR, "cell_indices_201701.parquet"),
    columns=["i_lat", "i_lon", "distance_to_shore_km"]
)
# distance_to_shore_km can be NaN for cells outside EEZs — keep all
dist_cell = (
    ci_sample
    .dropna(subset=["distance_to_shore_km"])
    .drop_duplicates(subset=["i_lat", "i_lon"])
    [["i_lat", "i_lon", "distance_to_shore_km"]]
)
del ci_sample

print(f"  Distance data for {len(dist_cell):,} cells")
print(f"  Mean dist: {dist_cell['distance_to_shore_km'].mean():.1f} km")
print()

# ── 3. Process cell_indices_month: SAR dark detection flags ──────────────

print("=" * 72)
print("STEP 3: Processing SAR dark detections from 108 cell_indices files")
print("=" * 72)

ci_files = sorted(glob.glob(os.path.join(CI_DIR, "cell_indices_*.parquet")))
print(f"  Found {len(ci_files)} cell_indices files")

sar_accum = []
for f in ci_files:
    df = pd.read_parquet(f, columns=["i_lat", "i_lon", "n_detect_dark_fishing"])
    # Only keep cells where SAR data is present (non-null)
    df = df[df["n_detect_dark_fishing"].notna()].copy()
    sar_accum.append(df)

sar_all = pd.concat(sar_accum, ignore_index=True)
del sar_accum

# Cell-level aggregation
sar_cell = (
    sar_all
    .groupby(["i_lat", "i_lon"], as_index=False)
    .agg(
        total_detections=("n_detect_dark_fishing", "sum"),
        n_months_observed=("n_detect_dark_fishing", "count"),
        n_months_detected=("n_detect_dark_fishing", lambda x: (x > 0).sum()),
    )
)
sar_cell["ever_detected"] = sar_cell["total_detections"] > 0

print(f"  SAR-observed cells: {len(sar_cell):,}")
print(f"  Ever-detected cells: {sar_cell['ever_detected'].sum():,} "
      f"({100 * sar_cell['ever_detected'].mean():.1f}%)")
print(f"  Total dark detections: {sar_cell['total_detections'].sum():,.0f}")
print()

# ── 4. Merge CHL + distance + SAR detection ─────────────────────────────

print("=" * 72)
print("STEP 4: Merging datasets on integer grid keys")
print("=" * 72)

# Merge SAR onto CHL cells (inner: only cells with CHL data)
merged = chl_cell.merge(sar_cell, on=["i_lat", "i_lon"], how="inner")
print(f"  CHL ∩ SAR-observed: {len(merged):,} cells")

# Add distance
merged = merged.merge(dist_cell, on=["i_lat", "i_lon"], how="left")
has_dist = merged["distance_to_shore_km"].notna().sum()
print(f"  With distance data: {has_dist:,} ({100 * has_dist / len(merged):.1f}%)")
print()

# ── 5. Cross-sectional targeting test ────────────────────────────────────

print("=" * 72)
print("STEP 5: CHL targeting — detected vs non-detected cells")
print("=" * 72)

# Define distance bands
BANDS = {
    "All":          (None, None),
    "0-50km":       (0, 50),
    "50-100km":     (50, 100),
    "100-200km":    (100, 200),
    ">200km":       (200, None),
    ">100km":       (100, None),
}

results = []

for band_name, (lo, hi) in BANDS.items():
    if lo is None and hi is None:
        subset = merged
    elif hi is None:
        subset = merged[merged["distance_to_shore_km"] >= lo]
    elif lo is None:
        subset = merged[merged["distance_to_shore_km"] < hi]
    else:
        subset = merged[
            (merged["distance_to_shore_km"] >= lo)
            & (merged["distance_to_shore_km"] < hi)
        ]

    det = subset[subset["ever_detected"]]
    nodet = subset[~subset["ever_detected"]]

    n_det = len(det)
    n_nodet = len(nodet)

    if n_det < 10 or n_nodet < 10:
        print(f"  {band_name}: insufficient cells (det={n_det}, nodet={n_nodet})")
        continue

    chl_det = det["chl_mean_global"].values
    chl_nodet = nodet["chl_mean_global"].values

    mean_det = np.nanmean(chl_det)
    mean_nodet = np.nanmean(chl_nodet)
    ratio = mean_det / mean_nodet if mean_nodet > 0 else np.nan

    # Welch t-test
    t_stat, p_val = stats.ttest_ind(chl_det, chl_nodet, equal_var=False, nan_policy="omit")

    # Median comparison
    med_det = np.nanmedian(chl_det)
    med_nodet = np.nanmedian(chl_nodet)
    med_ratio = med_det / med_nodet if med_nodet > 0 else np.nan

    stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""

    print(f"\n  ── {band_name} ──")
    print(f"    Detected cells:     {n_det:>8,}   Mean CHL: {mean_det:.4f}   Median: {med_det:.4f}")
    print(f"    Non-detected cells: {n_nodet:>8,}   Mean CHL: {mean_nodet:.4f}   Median: {med_nodet:.4f}")
    print(f"    Ratio (det/nodet):  mean {ratio:.2f}x   median {med_ratio:.2f}x")
    print(f"    Welch t = {t_stat:.2f}, p = {p_val:.2e} {stars}")

    results.append({
        "test": "cross_section",
        "band": band_name,
        "n_detected": n_det,
        "n_non_detected": n_nodet,
        "chl_mean_detected": mean_det,
        "chl_mean_non_detected": mean_nodet,
        "chl_median_detected": med_det,
        "chl_median_non_detected": med_nodet,
        "ratio_mean": ratio,
        "ratio_median": med_ratio,
        "t_stat": t_stat,
        "p_value": p_val,
    })

print()

# ── 6. Monthly panel targeting test ──────────────────────────────────────

print("=" * 72)
print("STEP 6: Monthly panel — CHL in months with vs without SAR dark activity")
print("=" * 72)

# Load monthly CHL + SAR jointly
# For memory efficiency, process in chunks
monthly_results_accum = {band: {"det_chl": [], "nodet_chl": []} for band in BANDS}

chl_files_sorted = sorted(glob.glob(os.path.join(CHL_DIR, "chl_cell_month_*.parquet")))
ci_files_sorted = sorted(glob.glob(os.path.join(CI_DIR, "cell_indices_*.parquet")))

# Build a mapping from YYYYMM to file paths
chl_by_ym = {}
for f in chl_files_sorted:
    ym = os.path.basename(f).replace("chl_cell_month_", "").replace(".parquet", "")
    chl_by_ym[ym] = f

ci_by_ym = {}
for f in ci_files_sorted:
    ym = os.path.basename(f).replace("cell_indices_", "").replace(".parquet", "")
    ci_by_ym[ym] = f

common_months = sorted(set(chl_by_ym.keys()) & set(ci_by_ym.keys()))
print(f"  Common months: {len(common_months)}")

for ym in common_months:
    # Load CHL for this month
    chl_m = pd.read_parquet(
        chl_by_ym[ym],
        columns=["i_lat", "i_lon", "chl_mean", "chl_observed_flag"]
    )
    chl_m = chl_m[chl_m["chl_observed_flag"] & chl_m["chl_mean"].notna()]

    # Load SAR detections for this month
    ci_m = pd.read_parquet(
        ci_by_ym[ym],
        columns=["i_lat", "i_lon", "n_detect_dark_fishing", "distance_to_shore_km"]
    )
    ci_m = ci_m[ci_m["n_detect_dark_fishing"].notna()]

    # Merge
    m = chl_m.merge(ci_m, on=["i_lat", "i_lon"], how="inner")
    if len(m) == 0:
        continue

    m["detected"] = m["n_detect_dark_fishing"] > 0

    for band_name, (lo, hi) in BANDS.items():
        if lo is None and hi is None:
            subset = m
        elif hi is None:
            subset = m[m["distance_to_shore_km"] >= lo]
        elif lo is None:
            subset = m[m["distance_to_shore_km"] < hi]
        else:
            subset = m[
                (m["distance_to_shore_km"] >= lo) & (m["distance_to_shore_km"] < hi)
            ]

        det = subset[subset["detected"]]["chl_mean"].values
        nodet = subset[~subset["detected"]]["chl_mean"].values

        if len(det) > 0:
            monthly_results_accum[band_name]["det_chl"].extend(det.tolist())
        if len(nodet) > 0:
            monthly_results_accum[band_name]["nodet_chl"].extend(nodet.tolist())

# Summarize monthly panel results
for band_name in BANDS:
    det_vals = np.array(monthly_results_accum[band_name]["det_chl"])
    nodet_vals = np.array(monthly_results_accum[band_name]["nodet_chl"])

    n_det = len(det_vals)
    n_nodet = len(nodet_vals)

    if n_det < 10 or n_nodet < 10:
        print(f"  {band_name}: insufficient observations (det={n_det}, nodet={n_nodet})")
        continue

    mean_det = np.nanmean(det_vals)
    mean_nodet = np.nanmean(nodet_vals)
    ratio = mean_det / mean_nodet if mean_nodet > 0 else np.nan

    med_det = np.nanmedian(det_vals)
    med_nodet = np.nanmedian(nodet_vals)
    med_ratio = med_det / med_nodet if med_nodet > 0 else np.nan

    t_stat, p_val = stats.ttest_ind(det_vals, nodet_vals, equal_var=False, nan_policy="omit")
    stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""

    print(f"\n  ── {band_name} (monthly panel) ──")
    print(f"    Detected cell-months:     {n_det:>10,}   Mean CHL: {mean_det:.4f}   Median: {med_det:.4f}")
    print(f"    Non-detected cell-months: {n_nodet:>10,}   Mean CHL: {mean_nodet:.4f}   Median: {med_nodet:.4f}")
    print(f"    Ratio (det/nodet):  mean {ratio:.2f}x   median {med_ratio:.2f}x")
    print(f"    Welch t = {t_stat:.2f}, p = {p_val:.2e} {stars}")

    results.append({
        "test": "monthly_panel",
        "band": band_name,
        "n_detected": n_det,
        "n_non_detected": n_nodet,
        "chl_mean_detected": mean_det,
        "chl_mean_non_detected": mean_nodet,
        "chl_median_detected": med_det,
        "chl_median_non_detected": med_nodet,
        "ratio_mean": ratio,
        "ratio_median": med_ratio,
        "t_stat": t_stat,
        "p_value": p_val,
    })

# ── 7. Save results ─────────────────────────────────────────────────────

print()
print("=" * 72)
print("STEP 7: Saving results")
print("=" * 72)

results_df = pd.DataFrame(results)
out_path = os.path.join(OUT_DIR, "sar_chl_targeting_results.parquet")
results_df.to_parquet(out_path, index=False)
print(f"  Saved {len(results_df)} rows to {out_path}")

# Final summary table
print()
print("=" * 72)
print("SUMMARY TABLE")
print("=" * 72)
print()
print(f"{'Test':<16} {'Band':<12} {'N_det':>10} {'N_nodet':>10} "
      f"{'CHL_det':>8} {'CHL_nodet':>10} {'Ratio':>6} {'t':>8} {'p':>12}")
print("-" * 100)
for _, row in results_df.iterrows():
    stars = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else ""
    print(f"{row['test']:<16} {row['band']:<12} {row['n_detected']:>10,} {row['n_non_detected']:>10,} "
          f"{row['chl_mean_detected']:>8.4f} {row['chl_mean_non_detected']:>10.4f} "
          f"{row['ratio_mean']:>5.2f}x {row['t_stat']:>8.2f} {row['p_value']:>10.2e} {stars}")

print()
print("Done.")
