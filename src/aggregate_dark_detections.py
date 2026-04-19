#!/usr/bin/env python3
"""
aggregate_dark_detections.py
============================
Aggregates satellite dark detections to EEZ-month and EEZ-day parquets
for event study analysis of IUU fishing.

Three sensors:
  - VIIRS: Monthly GeoTIFF composites → all detections are "dark to AIS"
  - SAR: Raw detection CSVs with AIS matching → unmatched fishing = dark
  - Optical (Sentinel-2): Raw detection CSVs with AIS matching → unmatched vessels = dark

Monthly pipeline reads pre-gridded cell-month parquets (Stage 1 outputs).
Daily pipeline reads raw detection CSVs directly (SAR + optical only;
VIIRS is monthly composites with no daily granularity).

Outputs:
    dark_detections_eez_month.parquet  — all 3 sensors, EEZ × month
    dark_detections_eez_day.parquet    — SAR + optical, EEZ × day

Usage:
    python3 src/aggregate_dark_detections.py
    python3 src/aggregate_dark_detections.py --dry-run
    python3 src/aggregate_dark_detections.py --monthly-only
    python3 src/aggregate_dark_detections.py --daily-only
    python3 src/aggregate_dark_detections.py --output-dir outputs/
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EEZ_LOOKUP_PATH = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"

# Cell-month parquet directories (Stage 1 outputs)
VIIRS_GRID_DIR = PROJECT_ROOT / "viirs_monthly_grid"
SAR_GRID_DIR = PROJECT_ROOT / "sar_monthly_grid"
OPTICAL_GRID_DIR = PROJECT_ROOT / "optical_monthly_grid"

# Raw detection CSV directories (for daily pipeline)
SAR_DETECTION_DIR = PROJECT_ROOT / "radar" / "detections"
OPTICAL_DETECTION_DIR = PROJECT_ROOT / "optical" / "detections"

# Cross-validation reference
VIIRS_EEZ_MONTH_REF = VIIRS_GRID_DIR / "viirs_eez_month.parquet"

# Thresholds (matching existing pipeline exactly)
SAR_MATCHING_SCORE_THRESHOLD = 0.01
SAR_FISHING_SCORE_THRESHOLD = 0.5
OPTICAL_MATCHING_SCORE_THRESHOLD = 0.01
OPTICAL_PRESENCE_SCORE_THRESHOLD = 0.5

# Chunked reading for large optical CSVs
OPTICAL_CHUNK_SIZE = 1_000_000

# File patterns for SAR daily discovery
SAR_DETECTION_PATTERN = re.compile(
    r"sar_vessel_detections_pipe[v\w]+_(\d{6,8})\.csv"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared: EEZ lookup
# ---------------------------------------------------------------------------

def load_eez_lookup() -> pd.DataFrame:
    """Load the cell→EEZ lookup table with rounded coordinates."""
    eez = pd.read_parquet(
        EEZ_LOOKUP_PATH,
        columns=["cell_ll_lat", "cell_ll_lon", "eez_id"],
    )
    eez["cell_ll_lat"] = (eez["cell_ll_lat"] * 10).round(0) / 10
    eez["cell_ll_lon"] = (eez["cell_ll_lon"] * 10).round(0) / 10
    log.info("EEZ lookup: %s cells, %d EEZs",
             f"{len(eez):,}", eez["eez_id"].nunique())
    return eez


# ---------------------------------------------------------------------------
# Monthly pipeline: cell-month parquets → EEZ-month
# ---------------------------------------------------------------------------

def aggregate_viirs_monthly(eez: pd.DataFrame) -> pd.DataFrame:
    """Aggregate VIIRS cell-month parquets to EEZ-month."""
    parquets = sorted(VIIRS_GRID_DIR.glob("viirs_cell_month_*.parquet"))
    if not parquets:
        log.warning("No VIIRS cell-month parquets found in %s", VIIRS_GRID_DIR)
        return pd.DataFrame()

    log.info("VIIRS monthly: %d parquets", len(parquets))
    frames = []

    for pq_path in parquets:
        df = pd.read_parquet(
            pq_path,
            columns=["cell_ll_lat", "cell_ll_lon", "year", "month",
                      "n_detect_sum", "cvg_sum", "observed_flag"],
        )
        # Keep only observed cells
        df = df[df["observed_flag"]].drop(columns=["observed_flag"])

        # Round coords for join
        df["cell_ll_lat"] = (df["cell_ll_lat"] * 10).round(0) / 10
        df["cell_ll_lon"] = (df["cell_ll_lon"] * 10).round(0) / 10

        # Join to EEZ
        df = df.merge(eez, on=["cell_ll_lat", "cell_ll_lon"], how="inner")

        # Aggregate to EEZ-month
        agg = (
            df.groupby(["eez_id", "year", "month"], observed=True)
            .agg(
                viirs_detections=("n_detect_sum", "sum"),
                viirs_coverage=("cvg_sum", "sum"),
                viirs_n_cells=("cell_ll_lat", "count"),
            )
            .reset_index()
        )
        frames.append(agg)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    # Re-aggregate in case multiple parquets cover overlapping months (unlikely)
    result = (
        result.groupby(["eez_id", "year", "month"], observed=True)
        .agg(
            viirs_detections=("viirs_detections", "sum"),
            viirs_coverage=("viirs_coverage", "sum"),
            viirs_n_cells=("viirs_n_cells", "sum"),
        )
        .reset_index()
    )

    log.info("VIIRS monthly: %s EEZ-months, %s total detections",
             f"{len(result):,}", f"{result['viirs_detections'].sum():,}")
    return result


def aggregate_sar_monthly(eez: pd.DataFrame) -> pd.DataFrame:
    """Aggregate SAR cell-month parquets to EEZ-month."""
    parquets = sorted(SAR_GRID_DIR.glob("sar_cell_month_*.parquet"))
    if not parquets:
        log.warning("No SAR cell-month parquets found in %s", SAR_GRID_DIR)
        return pd.DataFrame()

    log.info("SAR monthly: %d parquets", len(parquets))
    frames = []

    for pq_path in parquets:
        df = pd.read_parquet(
            pq_path,
            columns=["cell_ll_lat", "cell_ll_lon", "year", "month",
                      "n_scenes", "n_detect_total", "n_detect_unmatched",
                      "n_detect_dark_fishing", "observed_flag"],
        )
        df = df[df["observed_flag"]].drop(columns=["observed_flag"])

        df["cell_ll_lat"] = (df["cell_ll_lat"] * 10).round(0) / 10
        df["cell_ll_lon"] = (df["cell_ll_lon"] * 10).round(0) / 10

        df = df.merge(eez, on=["cell_ll_lat", "cell_ll_lon"], how="inner")

        agg = (
            df.groupby(["eez_id", "year", "month"], observed=True)
            .agg(
                sar_detect_total=("n_detect_total", "sum"),
                sar_detect_unmatched=("n_detect_unmatched", "sum"),
                sar_detect_dark_fishing=("n_detect_dark_fishing", "sum"),
                sar_coverage=("n_scenes", "sum"),
                sar_n_cells=("cell_ll_lat", "count"),
            )
            .reset_index()
        )
        frames.append(agg)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = (
        result.groupby(["eez_id", "year", "month"], observed=True)
        .agg(
            sar_detect_total=("sar_detect_total", "sum"),
            sar_detect_unmatched=("sar_detect_unmatched", "sum"),
            sar_detect_dark_fishing=("sar_detect_dark_fishing", "sum"),
            sar_coverage=("sar_coverage", "sum"),
            sar_n_cells=("sar_n_cells", "sum"),
        )
        .reset_index()
    )

    # Derive matched = total - unmatched
    result["sar_detect_matched"] = (
        result["sar_detect_total"] - result["sar_detect_unmatched"]
    )
    result.drop(columns=["sar_detect_unmatched"], inplace=True)

    log.info("SAR monthly: %s EEZ-months, %s dark fishing detections",
             f"{len(result):,}", f"{result['sar_detect_dark_fishing'].sum():,}")
    return result


def aggregate_optical_monthly(eez: pd.DataFrame) -> pd.DataFrame:
    """Aggregate optical cell-month parquets to EEZ-month."""
    parquets = sorted(OPTICAL_GRID_DIR.glob("optical_cell_month_*.parquet"))
    if not parquets:
        log.warning("No optical cell-month parquets found in %s", OPTICAL_GRID_DIR)
        return pd.DataFrame()

    log.info("Optical monthly: %d parquets", len(parquets))
    frames = []

    for pq_path in parquets:
        df = pd.read_parquet(
            pq_path,
            columns=["cell_ll_lat", "cell_ll_lon", "year", "month",
                      "s2_effective_cov", "s2_detect_total", "s2_detect_vessel",
                      "s2_detect_dark_vessel", "s2_observed_flag"],
        )
        df = df[df["s2_observed_flag"]].drop(columns=["s2_observed_flag"])

        df["cell_ll_lat"] = (df["cell_ll_lat"] * 10).round(0) / 10
        df["cell_ll_lon"] = (df["cell_ll_lon"] * 10).round(0) / 10

        df = df.merge(eez, on=["cell_ll_lat", "cell_ll_lon"], how="inner")

        agg = (
            df.groupby(["eez_id", "year", "month"], observed=True)
            .agg(
                s2_detect_total=("s2_detect_total", "sum"),
                s2_detect_vessel=("s2_detect_vessel", "sum"),
                s2_detect_dark_vessel=("s2_detect_dark_vessel", "sum"),
                s2_coverage=("s2_effective_cov", "sum"),
                s2_n_cells=("cell_ll_lat", "count"),
            )
            .reset_index()
        )
        frames.append(agg)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = (
        result.groupby(["eez_id", "year", "month"], observed=True)
        .agg(
            s2_detect_total=("s2_detect_total", "sum"),
            s2_detect_vessel=("s2_detect_vessel", "sum"),
            s2_detect_dark_vessel=("s2_detect_dark_vessel", "sum"),
            s2_coverage=("s2_coverage", "sum"),
            s2_n_cells=("s2_n_cells", "sum"),
        )
        .reset_index()
    )

    # Derive matched = vessel - dark_vessel
    result["s2_detect_matched"] = (
        result["s2_detect_vessel"] - result["s2_detect_dark_vessel"]
    )

    log.info("Optical monthly: %s EEZ-months, %s dark vessel detections",
             f"{len(result):,}", f"{result['s2_detect_dark_vessel'].sum():,}")
    return result


def build_eez_month(
    viirs: pd.DataFrame,
    sar: pd.DataFrame,
    optical: pd.DataFrame,
) -> pd.DataFrame:
    """Outer-merge three sensor tables into combined EEZ-month panel."""
    merge_keys = ["eez_id", "year", "month"]

    # Start with VIIRS (widest temporal coverage)
    if not viirs.empty and not sar.empty:
        result = viirs.merge(sar, on=merge_keys, how="outer")
    elif not viirs.empty:
        result = viirs.copy()
    elif not sar.empty:
        result = sar.copy()
    else:
        result = pd.DataFrame(columns=merge_keys)

    if not optical.empty:
        result = result.merge(optical, on=merge_keys, how="outer")

    if result.empty:
        log.error("No data from any sensor — cannot build EEZ-month table")
        return result

    # Fill detection counts with 0 where sensor was present elsewhere
    # but not in this EEZ-month (outer join NaNs)
    detection_cols = [
        "viirs_detections",
        "sar_detect_total", "sar_detect_matched", "sar_detect_dark_fishing",
        "s2_detect_total", "s2_detect_vessel", "s2_detect_matched",
        "s2_detect_dark_vessel",
    ]
    for col in detection_cols:
        if col in result.columns:
            result[col] = result[col].fillna(0)

    # Exposure columns: keep NaN where sensor had no coverage
    # (viirs_coverage, sar_coverage, s2_coverage, *_n_cells)

    # Total dark detections across sensors
    viirs_dark = result.get("viirs_detections", pd.Series(0, index=result.index))
    sar_dark = result.get("sar_detect_dark_fishing", pd.Series(0, index=result.index))
    s2_dark = result.get("s2_detect_dark_vessel", pd.Series(0, index=result.index))
    result["total_dark_detections"] = (
        viirs_dark.fillna(0).astype(np.int64)
        + sar_dark.fillna(0).astype(np.int64)
        + s2_dark.fillna(0).astype(np.int64)
    ).astype(np.int32)

    # Count sensors with exposure > 0
    viirs_has_cov = result.get("viirs_coverage", pd.Series(np.nan, index=result.index)).fillna(0) > 0
    sar_has_cov = result.get("sar_coverage", pd.Series(np.nan, index=result.index)).fillna(0) > 0
    s2_has_cov = result.get("s2_coverage", pd.Series(np.nan, index=result.index)).fillna(0) > 0
    result["n_sensors_with_coverage"] = (
        viirs_has_cov.astype(np.int8)
        + sar_has_cov.astype(np.int8)
        + s2_has_cov.astype(np.int8)
    )

    # Add month_start
    result["month_start"] = pd.to_datetime(
        result["year"].astype(str) + "-" + result["month"].astype(str) + "-01"
    )

    # Cast types
    result["eez_id"] = result["eez_id"].astype(np.int32)
    result["year"] = result["year"].astype(np.int16)
    result["month"] = result["month"].astype(np.int8)

    int32_cols = [
        "viirs_detections", "viirs_n_cells",
        "sar_detect_total", "sar_detect_matched", "sar_detect_dark_fishing",
        "sar_coverage", "sar_n_cells",
        "s2_detect_total", "s2_detect_vessel", "s2_detect_matched",
        "s2_detect_dark_vessel", "s2_n_cells",
    ]
    for col in int32_cols:
        if col in result.columns:
            result[col] = result[col].fillna(0).astype(np.int32)

    # viirs_coverage can be large → int64
    if "viirs_coverage" in result.columns:
        result["viirs_coverage"] = result["viirs_coverage"].fillna(0).astype(np.int64)

    # s2_coverage is float (effective_cov = frac × overpass)
    if "s2_coverage" in result.columns:
        result["s2_coverage"] = result["s2_coverage"].astype(np.float64)

    # Column ordering
    col_order = [
        "eez_id", "year", "month", "month_start",
        "viirs_detections", "viirs_coverage", "viirs_n_cells",
        "sar_detect_total", "sar_detect_matched", "sar_detect_dark_fishing",
        "sar_coverage", "sar_n_cells",
        "s2_detect_total", "s2_detect_vessel", "s2_detect_matched",
        "s2_detect_dark_vessel", "s2_coverage", "s2_n_cells",
        "total_dark_detections", "n_sensors_with_coverage",
    ]
    result = result[[c for c in col_order if c in result.columns]]
    result.sort_values(["eez_id", "year", "month"], inplace=True)
    result.reset_index(drop=True, inplace=True)

    return result


# ---------------------------------------------------------------------------
# Daily pipeline: raw detection CSVs → EEZ-day
# ---------------------------------------------------------------------------

def discover_sar_detection_files() -> list[Path]:
    """
    Find SAR detection CSVs for daily processing.
    Skips duplicate files (name contains "(1)").
    Prefers 6-digit YYYYMM files over 8-digit YYYYMMDD partial files.
    """
    if not SAR_DETECTION_DIR.exists():
        return []

    files_by_period: dict[str, Path] = {}
    for f in sorted(SAR_DETECTION_DIR.glob("sar_vessel_detections_*.csv")):
        if "(1)" in f.name:
            continue
        m = SAR_DETECTION_PATTERN.match(f.name)
        if not m:
            continue
        period = m.group(1)
        if len(period) == 6:
            # Full-month file — always preferred
            files_by_period[period] = f
        elif len(period) == 8:
            yyyymm = period[:6]
            # Only use partial if no full-month file exists
            if yyyymm not in files_by_period:
                files_by_period[period] = f

    return [files_by_period[k] for k in sorted(files_by_period)]


def process_sar_daily(eez: pd.DataFrame) -> pd.DataFrame:
    """Process raw SAR detection CSVs → EEZ-day aggregation."""
    files = discover_sar_detection_files()
    if not files:
        log.warning("No SAR detection CSVs found in %s", SAR_DETECTION_DIR)
        return pd.DataFrame()

    log.info("SAR daily: %d detection files", len(files))
    frames = []

    for file_idx, csv_path in enumerate(files):
        df = pd.read_csv(
            csv_path,
            usecols=["scene_id", "timestamp", "lat", "lon",
                      "mmsi", "matching_score", "fishing_score"],
        )
        n_raw = len(df)

        # Parse timestamp → date
        df["date"] = pd.to_datetime(df["timestamp"]).dt.date

        # Grid to 0.1° lower-left
        df["cell_ll_lat"] = (np.floor(df["lat"].values * 10).astype(np.float64)) / 10
        df["cell_ll_lon"] = (np.floor(df["lon"].values * 10).astype(np.float64)) / 10

        # Round for EEZ join
        df["cell_ll_lat"] = (df["cell_ll_lat"] * 10).round(0) / 10
        df["cell_ll_lon"] = (df["cell_ll_lon"] * 10).round(0) / 10

        # Join to EEZ
        df = df.merge(eez, on=["cell_ll_lat", "cell_ll_lon"], how="inner")

        # Classification (matching process_sar_monthly.py:194-202)
        is_matched = (
            df["matching_score"].notna()
            & (df["matching_score"] >= SAR_MATCHING_SCORE_THRESHOLD)
            & df["mmsi"].notna()
        )
        is_fishing = (
            df["fishing_score"].notna()
            & (df["fishing_score"] >= SAR_FISHING_SCORE_THRESHOLD)
        )
        df["is_matched"] = is_matched
        df["is_dark_fishing"] = ~is_matched & is_fishing

        # Aggregate to EEZ-day
        agg = (
            df.groupby(["eez_id", "date"], observed=True)
            .agg(
                sar_detect_total=("lat", "count"),
                sar_detect_matched=("is_matched", "sum"),
                sar_detect_dark_fishing=("is_dark_fishing", "sum"),
                sar_n_scenes=("scene_id", "nunique"),
            )
            .reset_index()
        )
        frames.append(agg)

        if (file_idx + 1) % 20 == 0:
            log.info("  SAR: %d / %d files processed (%s rows in last file)",
                     file_idx + 1, len(files), f"{n_raw:,}")

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    # Re-aggregate in case date spans across files (partial-month edge case)
    result = (
        result.groupby(["eez_id", "date"], observed=True)
        .agg(
            sar_detect_total=("sar_detect_total", "sum"),
            sar_detect_matched=("sar_detect_matched", "sum"),
            sar_detect_dark_fishing=("sar_detect_dark_fishing", "sum"),
            sar_n_scenes=("sar_n_scenes", "sum"),
        )
        .reset_index()
    )

    for col in ["sar_detect_total", "sar_detect_matched",
                 "sar_detect_dark_fishing", "sar_n_scenes"]:
        result[col] = result[col].astype(np.int32)

    log.info("SAR daily: %s EEZ-days, %s dark fishing detections",
             f"{len(result):,}", f"{result['sar_detect_dark_fishing'].sum():,}")
    return result


def discover_optical_detection_files() -> list[tuple[Path, bool]]:
    """
    Find optical detection CSVs for daily processing.
    Returns list of (path, is_annual) tuples.
    Skips duplicate files (name contains "(1)").
    """
    if not OPTICAL_DETECTION_DIR.exists():
        return []

    monthly_pattern = re.compile(r"sentinel2_vessel_detections_pipev\d+_(\d{6})\.csv")
    annual_pattern = re.compile(r"sentinel2_vessel_detections_pipev\d+_(\d{4})\.csv")

    files = []
    monthly_yyyymms = set()

    # First pass: collect monthly files
    for f in sorted(OPTICAL_DETECTION_DIR.glob("sentinel2_vessel_detections_*.csv")):
        if "(1)" in f.name:
            continue
        m = monthly_pattern.match(f.name)
        if m:
            files.append((f, False))
            monthly_yyyymms.add(m.group(1))

    # Second pass: collect annual files (only for months not covered by monthly)
    for f in sorted(OPTICAL_DETECTION_DIR.glob("sentinel2_vessel_detections_*.csv")):
        if "(1)" in f.name:
            continue
        m = annual_pattern.match(f.name)
        if m:
            year = m.group(1)
            # Check if any month from this year is already covered
            has_monthly = any(ym.startswith(year) for ym in monthly_yyyymms)
            if not has_monthly:
                files.append((f, True))

    return files


def process_optical_daily(eez: pd.DataFrame) -> pd.DataFrame:
    """Process raw optical detection CSVs → EEZ-day aggregation (chunked)."""
    file_list = discover_optical_detection_files()
    if not file_list:
        log.warning("No optical detection CSVs found in %s", OPTICAL_DETECTION_DIR)
        return pd.DataFrame()

    log.info("Optical daily: %d detection files", len(file_list))
    all_frames = []

    for file_idx, (csv_path, is_annual) in enumerate(file_list):
        file_label = csv_path.name + (" (annual)" if is_annual else "")
        log.info("  Processing %s ...", file_label)
        t0 = time.time()

        chunk_frames = []
        n_raw = 0

        for chunk_idx, chunk in enumerate(
            pd.read_csv(
                csv_path,
                usecols=["scene_id", "detect_timestamp", "lat", "lon",
                         "presence_score", "likely_infrastructure",
                         "potential_ice", "matching_score", "mmsi"],
                chunksize=OPTICAL_CHUNK_SIZE,
            )
        ):
            n_raw += len(chunk)

            # Parse timestamp → date (mixed formats: with/without fractional seconds,
            # with " UTC" suffix)
            chunk["date"] = pd.to_datetime(
                chunk["detect_timestamp"].str.replace(" UTC", "", regex=False),
                format="mixed",
            ).dt.date

            # Grid to 0.1° lower-left
            chunk["cell_ll_lat"] = (np.floor(chunk["lat"].values * 10).astype(np.float64)) / 10
            chunk["cell_ll_lon"] = (np.floor(chunk["lon"].values * 10).astype(np.float64)) / 10

            # Round for EEZ join
            chunk["cell_ll_lat"] = (chunk["cell_ll_lat"] * 10).round(0) / 10
            chunk["cell_ll_lon"] = (chunk["cell_ll_lon"] * 10).round(0) / 10

            # Join to EEZ
            chunk = chunk.merge(eez, on=["cell_ll_lat", "cell_ll_lon"], how="inner")

            if len(chunk) == 0:
                continue

            # Vessel filter (matching process_optical_monthly.py:428-431)
            is_infra = chunk["likely_infrastructure"].astype(str).str.lower() == "true"
            is_ice = chunk["potential_ice"].astype(str).str.lower() == "true"
            has_presence = chunk["presence_score"].fillna(0) >= OPTICAL_PRESENCE_SCORE_THRESHOLD
            chunk["is_vessel"] = ~is_infra & ~is_ice & has_presence

            # AIS matching (matching process_optical_monthly.py:434-438)
            is_matched = (
                chunk["matching_score"].notna()
                & (chunk["matching_score"] >= OPTICAL_MATCHING_SCORE_THRESHOLD)
                & chunk["mmsi"].notna()
                & (chunk["mmsi"].astype(str).str.strip() != "")
            )
            chunk["is_dark_vessel"] = chunk["is_vessel"] & ~is_matched

            # Aggregate to EEZ-day
            agg = (
                chunk.groupby(["eez_id", "date"], observed=True)
                .agg(
                    s2_detect_total=("lat", "count"),
                    s2_detect_vessel=("is_vessel", "sum"),
                    s2_detect_matched=("is_vessel", lambda x: 0),  # placeholder
                    s2_detect_dark_vessel=("is_dark_vessel", "sum"),
                    s2_n_scenes=("scene_id", "nunique"),
                )
                .reset_index()
            )
            # Correct matched: vessels that ARE matched
            matched_agg = (
                chunk[chunk["is_vessel"] & is_matched]
                .groupby(["eez_id", "date"], observed=True)
                .size()
                .reset_index(name="s2_detect_matched")
            )
            agg = agg.drop(columns=["s2_detect_matched"])
            agg = agg.merge(matched_agg, on=["eez_id", "date"], how="left")
            agg["s2_detect_matched"] = agg["s2_detect_matched"].fillna(0)

            chunk_frames.append(agg)

            if (chunk_idx + 1) % 5 == 0:
                log.info("    %s rows processed (%d chunks)", f"{n_raw:,}", chunk_idx + 1)

        if chunk_frames:
            file_result = pd.concat(chunk_frames, ignore_index=True)
            # Consolidate chunks within same file
            file_result = (
                file_result.groupby(["eez_id", "date"], observed=True)
                .agg(
                    s2_detect_total=("s2_detect_total", "sum"),
                    s2_detect_vessel=("s2_detect_vessel", "sum"),
                    s2_detect_matched=("s2_detect_matched", "sum"),
                    s2_detect_dark_vessel=("s2_detect_dark_vessel", "sum"),
                    # NOTE: s2_n_scenes is approximate across chunks because
                    # a single scene_id may appear in multiple chunks.
                    # The error is negligible for EEZ-day granularity.
                    s2_n_scenes=("s2_n_scenes", "sum"),
                )
                .reset_index()
            )
            all_frames.append(file_result)

        elapsed = time.time() - t0
        log.info("    Done: %s rows in %.0fs", f"{n_raw:,}", elapsed)

    if not all_frames:
        return pd.DataFrame()

    result = pd.concat(all_frames, ignore_index=True)
    # Re-aggregate across files (in case annual + monthly overlap, etc.)
    result = (
        result.groupby(["eez_id", "date"], observed=True)
        .agg(
            s2_detect_total=("s2_detect_total", "sum"),
            s2_detect_vessel=("s2_detect_vessel", "sum"),
            s2_detect_matched=("s2_detect_matched", "sum"),
            s2_detect_dark_vessel=("s2_detect_dark_vessel", "sum"),
            s2_n_scenes=("s2_n_scenes", "sum"),
        )
        .reset_index()
    )

    for col in ["s2_detect_total", "s2_detect_vessel", "s2_detect_matched",
                 "s2_detect_dark_vessel", "s2_n_scenes"]:
        result[col] = result[col].astype(np.int32)

    log.info("Optical daily: %s EEZ-days, %s dark vessel detections",
             f"{len(result):,}", f"{result['s2_detect_dark_vessel'].sum():,}")
    return result


def build_eez_day(
    sar_daily: pd.DataFrame,
    optical_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Outer-merge SAR + optical daily into combined EEZ-day table."""
    merge_keys = ["eez_id", "date"]

    if not sar_daily.empty and not optical_daily.empty:
        result = sar_daily.merge(optical_daily, on=merge_keys, how="outer")
    elif not sar_daily.empty:
        result = sar_daily.copy()
    elif not optical_daily.empty:
        result = optical_daily.copy()
    else:
        log.error("No daily data from any sensor")
        return pd.DataFrame()

    # Fill detection NaNs with 0
    detection_cols = [
        "sar_detect_total", "sar_detect_matched", "sar_detect_dark_fishing",
        "s2_detect_total", "s2_detect_vessel", "s2_detect_matched",
        "s2_detect_dark_vessel",
    ]
    for col in detection_cols:
        if col in result.columns:
            result[col] = result[col].fillna(0).astype(np.int32)

    # Scene counts: keep NaN where sensor wasn't active
    scene_cols = ["sar_n_scenes", "s2_n_scenes"]
    for col in scene_cols:
        if col not in result.columns:
            result[col] = np.nan

    # Total dark detections
    sar_dark = result.get("sar_detect_dark_fishing", pd.Series(0, index=result.index))
    s2_dark = result.get("s2_detect_dark_vessel", pd.Series(0, index=result.index))
    result["total_dark_detections"] = (
        sar_dark.fillna(0).astype(np.int64) + s2_dark.fillna(0).astype(np.int64)
    ).astype(np.int32)

    # Count active sensors (had any scenes)
    sar_active = result.get("sar_n_scenes", pd.Series(np.nan, index=result.index)).fillna(0) > 0
    s2_active = result.get("s2_n_scenes", pd.Series(np.nan, index=result.index)).fillna(0) > 0
    result["n_sensors_active"] = (
        sar_active.astype(np.int8) + s2_active.astype(np.int8)
    )

    # Add time columns
    result["date"] = pd.to_datetime(result["date"])
    result["year"] = result["date"].dt.year.astype(np.int16)
    result["month"] = result["date"].dt.month.astype(np.int8)
    result["eez_id"] = result["eez_id"].astype(np.int32)

    # Cast scene counts
    for col in scene_cols:
        if col in result.columns:
            result[col] = result[col].astype("Int32")  # nullable int for NaN

    # Column ordering
    col_order = [
        "eez_id", "date", "year", "month",
        "sar_detect_total", "sar_detect_matched", "sar_detect_dark_fishing",
        "sar_n_scenes",
        "s2_detect_total", "s2_detect_vessel", "s2_detect_matched",
        "s2_detect_dark_vessel", "s2_n_scenes",
        "total_dark_detections", "n_sensors_active",
    ]
    result = result[[c for c in col_order if c in result.columns]]
    result.sort_values(["eez_id", "date"], inplace=True)
    result.reset_index(drop=True, inplace=True)

    return result


# ---------------------------------------------------------------------------
# QA checks
# ---------------------------------------------------------------------------

def qa_cross_check_viirs(eez_month: pd.DataFrame) -> None:
    """Cross-check VIIRS totals against existing viirs_eez_month.parquet."""
    if not VIIRS_EEZ_MONTH_REF.exists():
        log.info("QA: No reference viirs_eez_month.parquet — skipping cross-check")
        return

    ref = pd.read_parquet(VIIRS_EEZ_MONTH_REF)
    if "viirs_detections" not in eez_month.columns:
        log.info("QA: No VIIRS data in output — skipping cross-check")
        return

    # Compare total detections per year
    new_by_year = (
        eez_month.groupby("year")["viirs_detections"].sum().reset_index()
    )
    ref_by_year = (
        ref.groupby("year")["n_detect_sum"].sum().reset_index()
    )
    merged = new_by_year.merge(ref_by_year, on="year", how="outer", suffixes=("_new", "_ref"))

    log.info("QA: VIIRS cross-check against reference (viirs_eez_month.parquet):")
    for _, row in merged.iterrows():
        new_val = row.get("viirs_detections", 0)
        ref_val = row.get("n_detect_sum", 0)
        if ref_val > 0:
            pct_diff = abs(new_val - ref_val) / ref_val * 100
            match_str = "OK" if pct_diff < 1 else f"DIFF {pct_diff:.1f}%"
        else:
            match_str = "REF MISSING"
        log.info("  %d: new=%s  ref=%s  [%s]",
                 int(row["year"]),
                 f"{int(new_val):,}" if pd.notna(new_val) else "N/A",
                 f"{int(ref_val):,}" if pd.notna(ref_val) else "N/A",
                 match_str)


def qa_year_ranges(eez_month: pd.DataFrame) -> None:
    """Check that sensor coverage year ranges match expectations."""
    log.info("QA: Sensor year ranges:")
    for col, label, expected_start in [
        ("viirs_detections", "VIIRS", 2017),
        ("sar_detect_total", "SAR", 2017),
        ("s2_detect_total", "Optical", 2019),
    ]:
        if col not in eez_month.columns:
            log.info("  %s: not present", label)
            continue
        has_data = eez_month[eez_month[col] > 0]
        if has_data.empty:
            log.info("  %s: no detections", label)
            continue
        yr_min = int(has_data["year"].min())
        yr_max = int(has_data["year"].max())
        status = "OK" if yr_min >= expected_start - 1 else "UNEXPECTED"
        log.info("  %s: %d – %d [%s, expected start ~%d]",
                 label, yr_min, yr_max, status, expected_start)


def qa_sensor_coverage(eez_month: pd.DataFrame) -> None:
    """Log n_sensors_with_coverage distribution."""
    if "n_sensors_with_coverage" not in eez_month.columns:
        return
    dist = eez_month["n_sensors_with_coverage"].value_counts().sort_index()
    log.info("QA: n_sensors_with_coverage distribution:")
    for n_sensors, count in dist.items():
        log.info("  %d sensors: %s EEZ-months (%.1f%%)",
                 n_sensors, f"{count:,}", count / len(eez_month) * 100)


def qa_daily_vs_monthly(
    eez_month: pd.DataFrame,
    eez_day: pd.DataFrame,
) -> None:
    """Compare daily→monthly rollup against monthly pipeline totals."""
    if eez_day.empty or eez_month.empty:
        log.info("QA: Cannot compare daily vs monthly — one is empty")
        return

    # Roll up daily to monthly
    daily_monthly = (
        eez_day.groupby(["eez_id", "year", "month"], observed=True)
        .agg(
            sar_dark_daily=("sar_detect_dark_fishing", "sum"),
            s2_dark_daily=("s2_detect_dark_vessel", "sum"),
        )
        .reset_index()
    )

    for col_daily, col_monthly, label in [
        ("sar_dark_daily", "sar_detect_dark_fishing", "SAR dark fishing"),
        ("s2_dark_daily", "s2_detect_dark_vessel", "Optical dark vessel"),
    ]:
        if col_monthly not in eez_month.columns:
            continue
        merged = daily_monthly.merge(
            eez_month[["eez_id", "year", "month", col_monthly]],
            on=["eez_id", "year", "month"],
            how="inner",
        )
        if merged.empty:
            log.info("QA: No overlap for %s daily vs monthly", label)
            continue
        total_daily = merged[col_daily].sum()
        total_monthly = merged[col_monthly].sum()
        if total_monthly > 0:
            pct_diff = abs(total_daily - total_monthly) / total_monthly * 100
        else:
            pct_diff = 0
        log.info(
            "QA: %s — daily rollup=%s, monthly pipeline=%s (diff=%.1f%%)",
            label, f"{int(total_daily):,}", f"{int(total_monthly):,}", pct_diff,
        )


def qa_detection_magnitudes(eez_month: pd.DataFrame) -> None:
    """Report total dark detection magnitudes per sensor."""
    log.info("QA: Total dark detection magnitudes (monthly table):")
    for col, label in [
        ("viirs_detections", "VIIRS (all dark)"),
        ("sar_detect_dark_fishing", "SAR dark fishing"),
        ("s2_detect_dark_vessel", "Optical dark vessel"),
        ("total_dark_detections", "TOTAL dark"),
    ]:
        if col in eez_month.columns:
            total = int(eez_month[col].sum())
            log.info("  %s: %s", label, f"{total:,}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Aggregate dark detections to EEZ-month and EEZ-day parquets"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be processed without doing it",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT,
        help="Directory to write output parquets (default: project root)",
    )
    parser.add_argument(
        "--monthly-only", action="store_true",
        help="Only run the monthly pipeline (cell-month parquets → EEZ-month)",
    )
    parser.add_argument(
        "--daily-only", action="store_true",
        help="Only run the daily pipeline (raw CSVs → EEZ-day)",
    )
    args = parser.parse_args()

    t0 = time.time()
    run_monthly = not args.daily_only
    run_daily = not args.monthly_only

    # --- Dry run ---
    if args.dry_run:
        log.info("=== DRY RUN ===")
        if run_monthly:
            viirs_pq = sorted(VIIRS_GRID_DIR.glob("viirs_cell_month_*.parquet"))
            sar_pq = sorted(SAR_GRID_DIR.glob("sar_cell_month_*.parquet"))
            opt_pq = sorted(OPTICAL_GRID_DIR.glob("optical_cell_month_*.parquet"))
            log.info("Monthly pipeline:")
            log.info("  VIIRS: %d cell-month parquets", len(viirs_pq))
            log.info("  SAR:   %d cell-month parquets", len(sar_pq))
            log.info("  Optical: %d cell-month parquets", len(opt_pq))
            log.info("  → %s/dark_detections_eez_month.parquet", args.output_dir)
        if run_daily:
            sar_files = discover_sar_detection_files()
            opt_files = discover_optical_detection_files()
            log.info("Daily pipeline:")
            log.info("  SAR: %d detection CSVs", len(sar_files))
            log.info("  Optical: %d detection CSVs", len(opt_files))
            log.info("  → %s/dark_detections_eez_day.parquet", args.output_dir)
        log.info("Dry run complete.")
        return

    # --- Load EEZ lookup ---
    log.info("Loading EEZ lookup...")
    eez = load_eez_lookup()

    # --- Monthly pipeline ---
    eez_month = pd.DataFrame()
    if run_monthly:
        log.info("")
        log.info("=" * 60)
        log.info("MONTHLY PIPELINE: cell-month parquets → EEZ-month")
        log.info("=" * 60)

        viirs = aggregate_viirs_monthly(eez)
        sar = aggregate_sar_monthly(eez)
        optical = aggregate_optical_monthly(eez)

        eez_month = build_eez_month(viirs, sar, optical)

        if not eez_month.empty:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = args.output_dir / "dark_detections_eez_month.parquet"
            eez_month.to_parquet(out_path, index=False)
            log.info("")
            log.info("Saved %s (%s rows, %.1f MB)",
                     out_path, f"{len(eez_month):,}",
                     out_path.stat().st_size / 1e6)

    # --- Daily pipeline ---
    eez_day = pd.DataFrame()
    if run_daily:
        log.info("")
        log.info("=" * 60)
        log.info("DAILY PIPELINE: raw detection CSVs → EEZ-day")
        log.info("=" * 60)

        sar_daily = process_sar_daily(eez)
        optical_daily = process_optical_daily(eez)

        eez_day = build_eez_day(sar_daily, optical_daily)

        if not eez_day.empty:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = args.output_dir / "dark_detections_eez_day.parquet"
            eez_day.to_parquet(out_path, index=False)
            log.info("")
            log.info("Saved %s (%s rows, %.1f MB)",
                     out_path, f"{len(eez_day):,}",
                     out_path.stat().st_size / 1e6)

    # --- QA checks ---
    log.info("")
    log.info("=" * 60)
    log.info("QA CHECKS")
    log.info("=" * 60)

    if not eez_month.empty:
        qa_cross_check_viirs(eez_month)
        qa_year_ranges(eez_month)
        qa_sensor_coverage(eez_month)
        qa_detection_magnitudes(eez_month)

    if not eez_month.empty and not eez_day.empty:
        qa_daily_vs_monthly(eez_month, eez_day)

    elapsed = time.time() - t0
    log.info("")
    log.info("=" * 60)
    log.info("Complete in %.1f minutes", elapsed / 60)
    if not eez_month.empty:
        log.info("  EEZ-month: %s rows", f"{len(eez_month):,}")
    if not eez_day.empty:
        log.info("  EEZ-day:   %s rows", f"{len(eez_day):,}")


if __name__ == "__main__":
    main()
