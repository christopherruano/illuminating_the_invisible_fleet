#!/usr/bin/env python3
"""
rebuild_viirs_qf1.py — Replace VIIRS detection counts with QF=1-only
=====================================================================
Overwrites viirs_monthly_grid/viirs_cell_month_YYYYMM.parquet files
with QF_Detect==1 (high-confidence boat) counts from daily VBD CSVs,
while preserving GeoTIFF-based coverage counts (cvg_sum) unchanged.

NOAA/EOG quality flags:
  QF=1: High-confidence boat detection
  QF=2-11: Gas flares, platforms, bridges, blips, weak detections

The GeoTIFF monthly composites include ALL quality flags — only ~52%
are QF=1. This script filters to QF=1 only, removing non-boat
contamination. The Bayesian smoothing and z-scoring downstream absorb
the level shift (EEZ-month DFI correlation r=0.993 vs all-QF).

Two CSV directories (no date overlap, confirmed):
  - viirs_data/global-saa/ (2016-2021H1)
  - viirs_data/global/     (2019Q4, 2021H2, 2022-2025)

Months without daily CSVs (201812, 202107, 202511, 202512) are
left unchanged — GeoTIFF-based counts are the only option.

Usage:
    python3 src/rebuild_viirs_qf1.py
    python3 src/rebuild_viirs_qf1.py --dry-run
    python3 src/rebuild_viirs_qf1.py --months 201901 201902
"""

import argparse
import glob
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIIRS_SAA_DIR = PROJECT_ROOT / "viirs_data" / "global-saa"
VIIRS_GLB_DIR = PROJECT_ROOT / "viirs_data" / "global"
OUTPUT_DIR = PROJECT_ROOT / "viirs_monthly_grid"


def pr(*a, **kw):
    print(*a, **kw, flush=True)


# ── CSV discovery (reused from viirs_qf1_full_robustness.py) ────────

def _find_daily_csvs(year, month):
    """
    Find daily VBD CSV files for a given year/month from both directories.
    Returns list of file paths. No overlap between dirs (confirmed).
    """
    yyyymm = f"{year}{month:02d}"
    files = []

    # global-saa: .csv.gz files
    saa_pat = str(VIIRS_SAA_DIR / str(year) /
                  f"VBD_npp_d{yyyymm}*_global-saa_noaa_ops_v23.csv.gz")
    files.extend(sorted(glob.glob(saa_pat)))

    # global: .csv or .csv.gz files
    glb_pat_gz = str(VIIRS_GLB_DIR / str(year) /
                     f"VBD_npp_d{yyyymm}*_global_noaa_ops_v23.csv.gz")
    glb_pat_csv = str(VIIRS_GLB_DIR / str(year) /
                      f"VBD_npp_d{yyyymm}*_global_noaa_ops_v23.csv")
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


# ── QF=1 grid construction ──────────────────────────────────────────

def build_qf1_grid(year, month):
    """
    Build QF=1-only detection grid for one month.
    Returns DataFrame(i_lat, i_lon, n_detect_qf1) or None if no CSVs.
    """
    files = _find_daily_csvs(year, month)
    if not files:
        return None

    all_ilat = []
    all_ilon = []
    n_files = 0

    for f in files:
        try:
            df = pd.read_csv(f, usecols=["Lat_DNB", "Lon_DNB",
                                          "QF_Detect", "Land_Mask"])
        except Exception:
            continue

        # QF=1 (high-confidence boats) + ocean only (Land_Mask=3)
        mask = (df["QF_Detect"] == 1) & (df["Land_Mask"] == 3)
        sub = df.loc[mask]
        n_files += 1

        if len(sub) == 0:
            continue

        # Grid to 0.1° using integer keys (matches build_cell_indices.py)
        lat_v = sub["Lat_DNB"].values
        lon_v = sub["Lon_DNB"].values
        finite = np.isfinite(lat_v) & np.isfinite(lon_v)
        i_lat = np.floor((lat_v[finite] + 90.0) * 10.0).astype(np.int32)
        i_lon = np.floor((lon_v[finite] + 180.0) * 10.0).astype(np.int32)
        all_ilat.append(i_lat)
        all_ilon.append(i_lon)

    if not all_ilat:
        # Files existed but no QF=1 detections — return empty grid
        return pd.DataFrame({"i_lat": pd.array([], dtype="int32"),
                              "i_lon": pd.array([], dtype="int32"),
                              "n_detect_qf1": pd.array([], dtype="int32")})

    # Vectorized counting via composite key + np.unique
    cat_lat = np.concatenate(all_ilat)
    cat_lon = np.concatenate(all_ilon)
    keys = cat_lat.astype(np.int64) * 10000 + cat_lon.astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)

    return pd.DataFrame({
        "i_lat": (uniq // 10000).astype(np.int32),
        "i_lon": (uniq % 10000).astype(np.int32),
        "n_detect_qf1": counts.astype(np.int32),
    })


# ── Parquet overwrite ───────────────────────────────────────────────

def rebuild_month(year, month, dry_run=False):
    """
    Rebuild one month's VIIRS parquet with QF=1 counts.
    Returns (path_or_None, status_message).
    """
    yyyymm = f"{year}{month:02d}"
    parquet_path = OUTPUT_DIR / f"viirs_cell_month_{yyyymm}.parquet"

    if not parquet_path.exists():
        return None, "no_parquet"

    qf1 = build_qf1_grid(year, month)
    if qf1 is None:
        return None, "no_csvs"

    if dry_run:
        return None, f"would update ({len(qf1)} QF=1 cells)"

    # Load existing parquet (has cvg_sum from GeoTIFF composites)
    existing = pd.read_parquet(parquet_path)
    old_total = int(existing["n_detect_sum"].sum())

    # Add integer grid keys for joining
    existing["i_lat"] = np.floor(
        (existing["cell_ll_lat"].values + 90.0) * 10.0).astype(np.int32)
    existing["i_lon"] = np.floor(
        (existing["cell_ll_lon"].values + 180.0) * 10.0).astype(np.int32)

    # Left join with QF=1 counts
    merged = existing.merge(qf1, on=["i_lat", "i_lon"], how="left")

    # Replace n_detect_sum: QF=1 count where cell has coverage, else unchanged
    has_cvg = merged["cvg_sum"] > 0
    merged["n_detect_sum"] = np.where(
        has_cvg,
        merged["n_detect_qf1"].fillna(0).values.astype(np.int32),
        merged["n_detect_sum"].values,
    )

    # Recompute viirs_intensity = detections / overpasses
    merged["viirs_intensity"] = np.where(
        merged["cvg_sum"] > 0,
        merged["n_detect_sum"] / merged["cvg_sum"],
        np.nan,
    )

    # Drop helper columns before saving
    merged.drop(columns=["i_lat", "i_lon", "n_detect_qf1"], inplace=True)

    new_total = int(merged["n_detect_sum"].sum())
    pct_change = ((new_total - old_total) / old_total * 100
                  if old_total > 0 else 0)

    # Overwrite in place
    merged.to_parquet(parquet_path, index=False, engine="pyarrow")

    return parquet_path, f"{old_total:,} → {new_total:,} ({pct_change:+.1f}%)"


# ── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Replace VIIRS detection counts with QF=1-only "
                    "from daily VBD CSVs"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be processed without modifying files")
    parser.add_argument(
        "--months", nargs="+", default=None,
        help="Process specific months (YYYYMM)")
    args = parser.parse_args()

    t0 = time.time()
    pr("=" * 70)
    pr("VIIRS QF=1 PIPELINE REBUILD")
    pr("Replacing n_detect_sum with QF_Detect==1 counts from daily CSVs")
    pr("Coverage (cvg_sum) unchanged — from GeoTIFF composites")
    if args.dry_run:
        pr("[DRY RUN — no files will be modified]")
    pr("=" * 70)

    if args.months:
        months = [(int(m[:4]), int(m[4:])) for m in args.months]
    else:
        months = [(y, m) for y in range(2017, 2026) for m in range(1, 13)
                  if y * 100 + m <= 202512]

    updated = 0
    skipped_no_csv = 0
    skipped_no_parquet = 0

    for year, month in months:
        result, msg = rebuild_month(year, month, dry_run=args.dry_run)
        label = f"{year}-{month:02d}"

        if msg == "no_parquet":
            skipped_no_parquet += 1
        elif msg == "no_csvs":
            skipped_no_csv += 1
            pr(f"  {label}: skipped (no daily CSVs — "
               f"GeoTIFF counts preserved)")
        else:
            updated += 1
            pr(f"  {label}: {msg}")

    elapsed = time.time() - t0
    pr(f"\nDone in {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    pr(f"  Updated: {updated} months")
    pr(f"  Skipped (no CSVs): {skipped_no_csv} months")
    pr(f"  Skipped (no parquet): {skipped_no_parquet} months")
    if args.dry_run:
        pr("  [DRY RUN — no files modified]")


if __name__ == "__main__":
    main()
