#!/usr/bin/env python3
"""
process_optical_monthly.py
==========================
Dual-denominator Sentinel-2 optical vessel detection pipeline.

Three inputs per month:
  A) Detections CSV — point observations (numerator)
  B) Footprints CSV — scene polygons excluding land/cloud (binary observability + area fraction)
  C) Overpass CSV — H3 revisit counts with cloudiness (opportunity intensity)

The combined denominator is:
  effective_cov = coverage_frac (from footprints) × effective_overpass (from overpass)
  intensity = dark_vessel_count / effective_cov

Footprints are REQUIRED for correct observability (overpass ≠ usable imagery).
Overpass is optional — when missing, falls back to area-only denomination.

Output schema (sentinel2_cell_month):
  cell_id, cell_ll_lat, cell_ll_lon, year, month, month_start,
  s2_coverage_frac, s2_covered_area_km2, s2_observed_flag,
  s2_overpass_count, s2_cloudiness_mean, s2_effective_overpass,
  s2_detect_total, s2_detect_vessel, s2_detect_unmatched, s2_detect_dark_vessel,
  s2_effective_cov, s2_intensity, s2_density_per_area, s2_method_flag

Usage:
    python src/process_optical_monthly.py                          # all months
    python src/process_optical_monthly.py --skip-existing          # skip processed
    python src/process_optical_monthly.py --cleanup                # delete source after
    python src/process_optical_monthly.py --cloud-threshold 30     # stricter cloud filter
    python src/process_optical_monthly.py --dry-run                # preview only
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

try:
    import h3
except ImportError:
    sys.exit("h3 is required. Install with: pip install h3")

try:
    from shapely import from_wkt, make_valid
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from rasterio.enums import MergeAlg
except ImportError:
    sys.exit(
        "Required packages missing. Install with:\n"
        "  pip install shapely rasterio"
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FOOTPRINT_DIR = PROJECT_ROOT / "optical" / "footprints"
OVERPASS_DIR = PROJECT_ROOT / "optical" / "overpass"
DETECTION_DIR = PROJECT_ROOT / "optical" / "detections"
OUTPUT_DIR = PROJECT_ROOT / "optical_monthly_grid"

TARGET_RES = 0.1  # degrees

# Sub-pixel resolution for coverage fraction (5×5 = 25 sub-pixels per 0.1° cell)
SUB_RES = 5
SUB_PIXEL_DEG = TARGET_RES / SUB_RES  # 0.02°
SUB_COLS = int(360 / SUB_PIXEL_DEG)   # 18000
SUB_ROWS = int(180 / SUB_PIXEL_DEG)   # 9000
SUB_TRANSFORM = from_bounds(-180, -90, 180, 90, SUB_COLS, SUB_ROWS)

# Grid dimensions at 0.1°
GRID_COLS = 3600
GRID_ROWS = 1800

# Thresholds
MATCHING_SCORE_THRESHOLD = 0.01
PRESENCE_SCORE_THRESHOLD = 0.5
MIN_COVERAGE_FRAC = 0.05       # below this, mark insufficient_coverage
MIN_EFFECTIVE_OVERPASS = 1.0   # below this, fall back to area-only

# Chunk sizes
FOOTPRINT_CHUNK = 500          # rows per chunk (WKT strings are large)
OVERPASS_CHUNK = 500_000
DETECTION_CHUNK = 500_000

# File patterns
FOOTPRINT_MONTHLY_PATTERN = re.compile(r"sentinel2_detections_footprints_(\d{6})\.csv")
FOOTPRINT_ANNUAL_PATTERN = re.compile(r"sentinel2_detections_footprints_(\d{4})\.csv")
OVERPASS_PATTERN = re.compile(r"sentinel2_overpass_(\d{6})\.csv")
DETECTION_MONTHLY_PATTERN = re.compile(r"sentinel2_vessel_detections_pipev3_(\d{6})\.csv")
DETECTION_ANNUAL_PATTERN = re.compile(r"sentinel2_vessel_detections_pipev3_(\d{4})\.csv")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def _find_file(directory: Path, monthly_glob: str, annual_glob: str,
               monthly_pattern: re.Pattern, annual_pattern: re.Pattern,
               yyyymm: str) -> tuple[Path | None, bool]:
    """Find monthly file (preferred) or fall back to annual. Returns (path, is_annual)."""
    if not directory.exists():
        return None, False
    for f in directory.glob(monthly_glob.format(yyyymm=yyyymm)):
        if "(1)" not in f.name:
            return f, False
    year = yyyymm[:4]
    for f in directory.glob(annual_glob.format(year=year)):
        if "(1)" not in f.name:
            return f, True
    return None, False


def find_footprint_file(yyyymm: str) -> tuple[Path | None, bool]:
    return _find_file(
        FOOTPRINT_DIR,
        "sentinel2_detections_footprints_{yyyymm}.csv",
        "sentinel2_detections_footprints_{year}.csv",
        FOOTPRINT_MONTHLY_PATTERN, FOOTPRINT_ANNUAL_PATTERN, yyyymm,
    )


def find_overpass_file(yyyymm: str) -> Path | None:
    if not OVERPASS_DIR.exists():
        return None
    for f in OVERPASS_DIR.glob(f"sentinel2_overpass_{yyyymm}.csv"):
        if "(1)" not in f.name:
            return f
    return None


def find_detection_file(yyyymm: str) -> tuple[Path | None, bool]:
    return _find_file(
        DETECTION_DIR,
        "sentinel2_vessel_detections_*_{yyyymm}.csv",
        "sentinel2_vessel_detections_*_{year}.csv",
        DETECTION_MONTHLY_PATTERN, DETECTION_ANNUAL_PATTERN, yyyymm,
    )


def discover_months() -> list[str]:
    """Find all YYYYMM strings for which we have footprint or overpass data."""
    months = set()

    # Monthly footprint files
    if FOOTPRINT_DIR.exists():
        for f in FOOTPRINT_DIR.iterdir():
            m = FOOTPRINT_MONTHLY_PATTERN.match(f.name)
            if m:
                months.add(m.group(1))
            # Annual footprint files → expand to 12 months
            m = FOOTPRINT_ANNUAL_PATTERN.match(f.name)
            if m:
                year = m.group(1)
                for mo in range(1, 13):
                    months.add(f"{year}{mo:02d}")

    # Monthly overpass files
    if OVERPASS_DIR.exists():
        for f in OVERPASS_DIR.iterdir():
            m = OVERPASS_PATTERN.match(f.name)
            if m:
                months.add(m.group(1))

    return sorted(months)


# ---------------------------------------------------------------------------
# Cell area at latitude (spherical approximation)
# ---------------------------------------------------------------------------

def cell_area_km2(ll_lats: np.ndarray) -> np.ndarray:
    """Compute area of 0.1° cells in km² given lower-left latitudes."""
    center_lats_rad = np.radians(ll_lats + TARGET_RES / 2)
    # 111.32 km per degree latitude, longitude shrinks by cos(lat)
    return (TARGET_RES * 111.32) * (TARGET_RES * 111.32 * np.cos(center_lats_rad))


# ---------------------------------------------------------------------------
# Footprints → coverage fraction (sub-pixel rasterization)
# ---------------------------------------------------------------------------

def rasterize_footprints(
    footprint_path: Path,
    target_year: int,
    target_month: int,
    is_annual: bool,
) -> pd.DataFrame:
    """
    Rasterize scene footprint polygons at 0.02° sub-pixel resolution,
    then compute coverage fraction per 0.1° cell.

    Returns DataFrame with: cell_ll_lat, cell_ll_lon, s2_coverage_frac, s2_covered_area_km2
    """
    log.info("  Rasterizing footprints from %s ...", footprint_path.name)
    if is_annual:
        log.info("    (annual file — filtering to %d-%02d)", target_year, target_month)

    target_ym = f"{target_year}-{target_month:02d}"

    # Accumulate binary coverage at sub-pixel resolution
    # Using uint8 with MergeAlg.add, then convert to bool at end
    coverage = np.zeros((SUB_ROWS, SUB_COLS), dtype=np.uint8)
    total_scenes = 0
    failed_wkt = 0

    for chunk_idx, chunk in enumerate(
        pd.read_csv(footprint_path, chunksize=FOOTPRINT_CHUNK)
    ):
        if is_annual:
            chunk = chunk[chunk["image_timestamp"].str[:7] == target_ym]
            if len(chunk) == 0:
                continue

        geoms = []
        for wkt_str in chunk["scene_footprint_wkt"]:
            try:
                geom = from_wkt(wkt_str)
                if geom is not None and not geom.is_empty:
                    geom = make_valid(geom)
                    geoms.append(geom)
            except Exception:
                failed_wkt += 1

        if geoms:
            shapes = [(g, 1) for g in geoms]
            rasterize(
                shapes,
                out=coverage,
                transform=SUB_TRANSFORM,
                merge_alg=MergeAlg.add,
            )

        total_scenes += len(chunk)
        if (chunk_idx + 1) % 100 == 0:
            log.info("    %s scenes processed (%d chunks)", f"{total_scenes:,}", chunk_idx + 1)

    log.info(
        "  Footprints: %s scenes, %d failed WKT, %s sub-pixels covered",
        f"{total_scenes:,}", failed_wkt, f"{(coverage > 0).sum():,}",
    )

    if total_scenes == 0:
        return pd.DataFrame(columns=["cell_ll_lat", "cell_ll_lon", "s2_coverage_frac", "s2_covered_area_km2"])

    # Convert to binary coverage, reshape (9000,18000) → (1800,5,3600,5) → sum → fraction
    covered_mask = coverage > 0
    del coverage  # free 162 MB

    covered_subpix = (
        covered_mask
        .reshape(GRID_ROWS, SUB_RES, GRID_COLS, SUB_RES)
        .sum(axis=(1, 3))
        .astype(np.float32)
    )
    del covered_mask

    frac_grid = covered_subpix / (SUB_RES * SUB_RES)
    del covered_subpix

    # Extract cells with coverage > 0
    rows_idx, cols_idx = np.where(frac_grid > 0)
    ll_lons = np.round(-180.0 + cols_idx * TARGET_RES, 1)
    ll_lats = np.round(90.0 - (rows_idx + 1) * TARGET_RES, 1)
    frac_vals = frac_grid[rows_idx, cols_idx]
    del frac_grid

    areas = cell_area_km2(ll_lats)
    covered_areas = frac_vals * areas

    df = pd.DataFrame({
        "cell_ll_lat": ll_lats,
        "cell_ll_lon": ll_lons,
        "s2_coverage_frac": frac_vals.astype(np.float32),
        "s2_covered_area_km2": covered_areas.astype(np.float32),
    })

    log.info(
        "  Done: %s cells with coverage (mean frac=%.3f, median=%.3f)",
        f"{len(df):,}", df["s2_coverage_frac"].mean(), df["s2_coverage_frac"].median(),
    )
    return df


# ---------------------------------------------------------------------------
# Overpass → opportunity metrics (H3 → 0.1° grid)
# ---------------------------------------------------------------------------

def h3_to_grid_coords(h3_ids: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Convert H3 cell IDs to 0.1° lower-left lat/lon coordinates."""
    coords = np.array([h3.cell_to_latlng(h) for h in h3_ids.values])
    ll_lats = np.floor(coords[:, 0] * 10).astype(np.float64) / 10
    ll_lons = np.floor(coords[:, 1] * 10).astype(np.float64) / 10
    return ll_lats, ll_lons


def aggregate_overpass(
    overpass_path: Path,
    cloud_threshold: int = 50,
) -> pd.DataFrame:
    """
    Aggregate H3-level overpass data to 0.1° grid.
    Returns: cell_ll_lat, cell_ll_lon, s2_overpass_count, s2_cloudiness_mean, s2_effective_overpass
    """
    log.info("  Aggregating overpass from %s ...", overpass_path.name)
    cloud_col = f"overpasses_cloud_under_{cloud_threshold}"

    chunk_aggs = []
    total_h3 = 0

    for chunk_idx, chunk in enumerate(
        pd.read_csv(overpass_path, chunksize=OVERPASS_CHUNK)
    ):
        if chunk_idx == 0 and cloud_col not in chunk.columns:
            available = [c for c in chunk.columns if c.startswith("overpasses_cloud")]
            sys.exit(f"Column '{cloud_col}' not found. Available: {available}")

        ll_lats, ll_lons = h3_to_grid_coords(chunk["h3_id"])
        chunk["cell_ll_lat"] = ll_lats
        chunk["cell_ll_lon"] = ll_lons

        # Weighted cloudiness: total overpasses × avg_cloud_score
        chunk["cloud_weighted"] = chunk["overpasses"] * chunk["avg_cloud_score"].fillna(0)

        agg = (
            chunk.groupby(["cell_ll_lat", "cell_ll_lon"], sort=False)
            .agg(
                s2_overpass_count=("overpasses", "sum"),
                s2_effective_overpass=(cloud_col, "sum"),
                cloud_weighted_sum=("cloud_weighted", "sum"),
                overpass_denom=("overpasses", "sum"),
            )
            .reset_index()
        )
        chunk_aggs.append(agg)
        total_h3 += len(chunk)

        if (chunk_idx + 1) % 10 == 0:
            log.info("    %s H3 cells processed (%d chunks)", f"{total_h3:,}", chunk_idx + 1)

    combined = pd.concat(chunk_aggs, ignore_index=True)
    df = (
        combined.groupby(["cell_ll_lat", "cell_ll_lon"], sort=False)
        .agg(
            s2_overpass_count=("s2_overpass_count", "sum"),
            s2_effective_overpass=("s2_effective_overpass", "sum"),
            cloud_weighted_sum=("cloud_weighted_sum", "sum"),
            overpass_denom=("overpass_denom", "sum"),
        )
        .reset_index()
    )

    # Mean cloudiness = weighted sum / total overpasses
    df["s2_cloudiness_mean"] = np.where(
        df["overpass_denom"] > 0,
        df["cloud_weighted_sum"] / df["overpass_denom"],
        np.nan,
    ).astype(np.float32)
    df.drop(columns=["cloud_weighted_sum", "overpass_denom"], inplace=True)

    df["s2_overpass_count"] = df["s2_overpass_count"].astype(np.int32)
    df["s2_effective_overpass"] = df["s2_effective_overpass"].astype(np.int32)

    log.info(
        "  Done: %s H3 → %s grid cells (%s with effective overpasses)",
        f"{total_h3:,}", f"{len(df):,}",
        f"{(df['s2_effective_overpass'] > 0).sum():,}",
    )
    return df


# ---------------------------------------------------------------------------
# Detections → gridded counts
# ---------------------------------------------------------------------------

def grid_detections(
    detection_path: Path,
    target_year: int,
    target_month: int,
    is_annual: bool,
) -> pd.DataFrame:
    """
    Grid Sentinel-2 detections to 0.1° cells, classify by vessel/matched status.
    Returns: cell_ll_lat, cell_ll_lon, s2_detect_total, s2_detect_vessel,
             s2_detect_unmatched, s2_detect_dark_vessel
    """
    log.info("  Gridding detections from %s ...", detection_path.name)
    if is_annual:
        log.info("    (annual file — filtering to %d-%02d)", target_year, target_month)

    target_ym = f"{target_year}-{target_month:02d}"
    chunk_aggs = []
    n_raw = 0
    n_month = 0

    for chunk_idx, chunk in enumerate(
        pd.read_csv(detection_path, chunksize=DETECTION_CHUNK)
    ):
        n_raw += len(chunk)

        if is_annual:
            chunk = chunk[chunk["detect_timestamp"].str[:7] == target_ym].copy()
            if len(chunk) == 0:
                continue

        n_month += len(chunk)

        chunk["cell_ll_lat"] = np.floor(chunk["lat"].values * 10).astype(np.float64) / 10
        chunk["cell_ll_lon"] = np.floor(chunk["lon"].values * 10).astype(np.float64) / 10

        # Vessel filter: not infrastructure, not ice, reasonable presence
        is_infra = chunk["likely_infrastructure"].astype(str).str.lower() == "true"
        is_ice = chunk["potential_ice"].astype(str).str.lower() == "true"
        has_presence = chunk["presence_score"].fillna(0) >= PRESENCE_SCORE_THRESHOLD
        chunk["is_vessel"] = (~is_infra & ~is_ice & has_presence).astype(np.int8)

        # AIS matching
        is_matched = (
            chunk["matching_score"].notna()
            & (chunk["matching_score"] >= MATCHING_SCORE_THRESHOLD)
            & chunk["mmsi"].notna()
            & (chunk["mmsi"].astype(str).str.strip() != "")
        )
        chunk["is_unmatched"] = (~is_matched).astype(np.int8)
        chunk["is_dark_vessel"] = (chunk["is_vessel"] & chunk["is_unmatched"]).astype(np.int8)

        agg = (
            chunk.groupby(["cell_ll_lat", "cell_ll_lon"], sort=False)
            .agg(
                s2_detect_total=("lat", "count"),
                s2_detect_vessel=("is_vessel", "sum"),
                s2_detect_unmatched=("is_unmatched", "sum"),
                s2_detect_dark_vessel=("is_dark_vessel", "sum"),
            )
            .reset_index()
        )
        chunk_aggs.append(agg)

        if (chunk_idx + 1) % 5 == 0:
            log.info("    %s rows, %s in month (%d chunks)", f"{n_raw:,}", f"{n_month:,}", chunk_idx + 1)

    if not chunk_aggs:
        log.warning("  No detections found for %s", target_ym)
        return pd.DataFrame(columns=[
            "cell_ll_lat", "cell_ll_lon", "s2_detect_total",
            "s2_detect_vessel", "s2_detect_unmatched", "s2_detect_dark_vessel",
        ])

    combined = pd.concat(chunk_aggs, ignore_index=True)
    df = (
        combined.groupby(["cell_ll_lat", "cell_ll_lon"], sort=False)
        .agg(
            s2_detect_total=("s2_detect_total", "sum"),
            s2_detect_vessel=("s2_detect_vessel", "sum"),
            s2_detect_unmatched=("s2_detect_unmatched", "sum"),
            s2_detect_dark_vessel=("s2_detect_dark_vessel", "sum"),
        )
        .reset_index()
    )
    for col in ["s2_detect_total", "s2_detect_vessel", "s2_detect_unmatched", "s2_detect_dark_vessel"]:
        df[col] = df[col].astype(np.int32)

    log.info(
        "  Done: %s detections → %s cells (%s vessel, %s dark vessel)",
        f"{n_month:,}", f"{len(df):,}",
        f"{df['s2_detect_vessel'].sum():,}",
        f"{df['s2_detect_dark_vessel'].sum():,}",
    )
    return df


# ---------------------------------------------------------------------------
# Build combined cell-month table
# ---------------------------------------------------------------------------

def build_cell_month(
    footprint_df: pd.DataFrame | None,
    overpass_df: pd.DataFrame | None,
    detection_df: pd.DataFrame | None,
    year: int,
    month: int,
) -> pd.DataFrame:
    """
    Merge footprint coverage, overpass opportunity, and detection counts.
    Compute effective coverage, intensity, density, and method flags.
    """
    # Determine the base grid of observed cells.
    # Footprint data is authoritative; if missing, fall back to overpass.
    if footprint_df is not None and len(footprint_df) > 0:
        df = footprint_df.copy()
        has_footprints = True
    elif overpass_df is not None and len(overpass_df) > 0:
        log.warning("  No footprint data — falling back to overpass-only observability")
        df = overpass_df[["cell_ll_lat", "cell_ll_lon"]].copy()
        df["s2_coverage_frac"] = np.nan
        df["s2_covered_area_km2"] = np.nan
        has_footprints = False
    else:
        log.warning("  No observability data at all — empty output")
        return pd.DataFrame()

    # Merge overpass metrics
    if overpass_df is not None and len(overpass_df) > 0:
        df = df.merge(
            overpass_df, on=["cell_ll_lat", "cell_ll_lon"], how="left",
        )
    for col in ["s2_overpass_count", "s2_effective_overpass"]:
        if col not in df.columns:
            df[col] = np.nan
    if "s2_cloudiness_mean" not in df.columns:
        df["s2_cloudiness_mean"] = np.nan

    # Merge detections
    if detection_df is not None and len(detection_df) > 0:
        df = df.merge(
            detection_df, on=["cell_ll_lat", "cell_ll_lon"], how="left",
        )
        # Safety: if a cell has detections but no coverage, it WAS observed
        det_only = (
            detection_df[["cell_ll_lat", "cell_ll_lon"]]
            .merge(df[["cell_ll_lat", "cell_ll_lon"]], indicator=True, how="left")
        )
        orphan_dets = det_only[det_only["_merge"] == "left_only"]
        if len(orphan_dets) > 0:
            log.info("  %d detection cells outside coverage grid — adding as observed", len(orphan_dets))
            orphan_rows = detection_df.merge(
                orphan_dets[["cell_ll_lat", "cell_ll_lon"]],
                on=["cell_ll_lat", "cell_ll_lon"],
            )
            orphan_rows["s2_coverage_frac"] = np.float32(1.0)
            orphan_rows["s2_covered_area_km2"] = cell_area_km2(orphan_rows["cell_ll_lat"].values).astype(np.float32)
            df = pd.concat([df, orphan_rows], ignore_index=True)

    # Fill NaN detection counts with 0 (observed true zeros)
    for col in ["s2_detect_total", "s2_detect_vessel", "s2_detect_unmatched", "s2_detect_dark_vessel"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(np.int32)

    # --- Identifiers ---
    df.insert(0, "cell_id",
              [f"{la:.1f}|{lo:.1f}" for la, lo in zip(df["cell_ll_lat"], df["cell_ll_lon"])])
    df["year"] = np.int16(year)
    df["month"] = np.int8(month)
    df["month_start"] = pd.Timestamp(year, month, 1)

    # --- Observability ---
    df["s2_observed_flag"] = True  # all rows in this table were observed
    if has_footprints:
        df["s2_observed_flag"] = df["s2_coverage_frac"] > 0

    # --- Combined intensity metrics ---
    cov_frac = df["s2_coverage_frac"].values.astype(np.float64)
    eff_overpass = df["s2_effective_overpass"].values.astype(np.float64)
    dark = df["s2_detect_dark_vessel"].values.astype(np.float64)
    covered_area = df["s2_covered_area_km2"].values.astype(np.float64)

    # Effective coverage = fraction × effective overpass
    df["s2_effective_cov"] = np.where(
        np.isfinite(cov_frac) & np.isfinite(eff_overpass),
        cov_frac * eff_overpass,
        np.nan,
    ).astype(np.float32)

    # Primary intensity: dark vessels / effective coverage
    eff_cov = df["s2_effective_cov"].values.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["s2_intensity"] = np.where(
            np.isfinite(eff_cov) & (eff_cov > 0),
            dark / eff_cov,
            np.nan,
        ).astype(np.float32)

        # Fallback density: dark vessels / observed area (km²)
        df["s2_density_per_area"] = np.where(
            np.isfinite(covered_area) & (covered_area > 0),
            dark / covered_area,
            np.nan,
        ).astype(np.float32)

    # --- Method flag ---
    method = np.full(len(df), "unobserved", dtype=object)

    if has_footprints:
        observed = cov_frac > 0
        has_eff_overpass = np.isfinite(eff_overpass) & (eff_overpass >= MIN_EFFECTIVE_OVERPASS)
        sufficient_cov = cov_frac >= MIN_COVERAGE_FRAC

        # Full: have coverage + overpass + above thresholds
        method[observed & sufficient_cov & has_eff_overpass] = "full"
        # Area-only: have coverage but no/insufficient overpass
        method[observed & sufficient_cov & ~has_eff_overpass] = "area_only"
        # Insufficient: observed but below coverage threshold
        method[observed & ~sufficient_cov] = "insufficient_coverage"
        # Unobserved: coverage_frac == 0
        method[~observed] = "unobserved"
    else:
        # Overpass-only fallback
        has_eff = np.isfinite(eff_overpass) & (eff_overpass >= MIN_EFFECTIVE_OVERPASS)
        method[has_eff] = "overpass_fallback"

    df["s2_method_flag"] = method

    # Null out intensity for unobserved and insufficient cells
    mask_null = np.isin(method, ["unobserved", "insufficient_coverage"])
    df.loc[mask_null, "s2_intensity"] = np.nan
    df.loc[mask_null, "s2_density_per_area"] = np.nan

    # Column order
    col_order = [
        "cell_id", "cell_ll_lat", "cell_ll_lon", "year", "month", "month_start",
        "s2_coverage_frac", "s2_covered_area_km2", "s2_observed_flag",
        "s2_overpass_count", "s2_cloudiness_mean", "s2_effective_overpass",
        "s2_detect_total", "s2_detect_vessel", "s2_detect_unmatched", "s2_detect_dark_vessel",
        "s2_effective_cov", "s2_intensity", "s2_density_per_area", "s2_method_flag",
    ]
    df = df[[c for c in col_order if c in df.columns]]

    return df


# ---------------------------------------------------------------------------
# Process one month
# ---------------------------------------------------------------------------

def process_month(
    yyyymm: str,
    output_dir: Path,
    cloud_threshold: int = 50,
    cleanup: bool = False,
    dry_run: bool = False,
) -> Path | None:
    year = int(yyyymm[:4])
    month = int(yyyymm[4:6])
    label = f"{year}-{month:02d}"
    out_path = output_dir / f"optical_cell_month_{yyyymm}.parquet"

    fp_path, fp_annual = find_footprint_file(yyyymm)
    op_path = find_overpass_file(yyyymm)
    det_path, det_annual = find_detection_file(yyyymm)

    if not fp_path and not op_path:
        log.warning("Skipping %s — no footprint or overpass data", label)
        return None

    if dry_run:
        log.info(
            "[DRY RUN] %s: footprint=%s%s, overpass=%s, detections=%s%s → %s",
            label,
            fp_path.name if fp_path else "NONE", " (annual)" if fp_annual else "",
            op_path.name if op_path else "NONE",
            det_path.name if det_path else "NONE", " (annual)" if det_annual else "",
            out_path.name,
        )
        return None

    log.info("=" * 60)
    log.info("Processing Optical %s ...", label)
    t0 = time.time()

    # Step 1: Footprint coverage fraction
    footprint_df = None
    if fp_path:
        footprint_df = rasterize_footprints(fp_path, year, month, fp_annual)

    # Step 2: Overpass opportunity
    overpass_df = None
    if op_path:
        overpass_df = aggregate_overpass(op_path, cloud_threshold)

    # Step 3: Detections
    detection_df = None
    if det_path:
        detection_df = grid_detections(det_path, year, month, det_annual)
    else:
        log.warning("  No detection file found for %s — zeros for all observed cells", label)

    # Step 4: Combine
    df = build_cell_month(footprint_df, overpass_df, detection_df, year, month)

    if len(df) == 0:
        log.warning("  Empty output for %s — skipping", label)
        return None

    # Step 5: Save
    df.to_parquet(out_path, index=False, engine="pyarrow")

    # Summary stats
    method_counts = df["s2_method_flag"].value_counts().to_dict()
    log.info(
        "  Saved %s (%s rows, %.1f MB, %.0fs)",
        out_path.name, f"{len(df):,}",
        out_path.stat().st_size / 1e6, time.time() - t0,
    )
    log.info("  Method flags: %s", method_counts)
    log.info(
        "  Dark vessel cells: %s, true zeros: %s",
        f"{(df['s2_detect_dark_vessel'] > 0).sum():,}",
        f"{(df['s2_observed_flag'] & (df['s2_detect_total'] == 0)).sum():,}",
    )

    # Step 6: Cleanup large source files
    if cleanup:
        if fp_path and not fp_annual:
            log.info("  Deleting footprint: %s (%.0f MB)", fp_path.name, fp_path.stat().st_size / 1e6)
            fp_path.unlink()
        if op_path:
            log.info("  Deleting overpass: %s (%.0f MB)", op_path.name, op_path.stat().st_size / 1e6)
            op_path.unlink()

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Dual-denominator Sentinel-2 optical → 0.1° grid parquets"
    )
    parser.add_argument(
        "--months", nargs="+", default=None,
        help="Process specific months (YYYYMM), e.g. --months 202001 202002",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--cloud-threshold", type=int, default=50,
        choices=[5, 10, 20, 30, 40, 50, 60, 70, 80, 90],
        help="Cloud %% threshold for clear overpasses (default: 50)",
    )
    parser.add_argument("--cleanup", action="store_true", help="Delete source CSVs after processing")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-processed months")
    parser.add_argument("--dry-run", action="store_true", help="Show plan without executing")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.months:
        months = sorted(args.months)
    else:
        months = discover_months()

    if not months:
        log.warning("No processable months found")
        return

    log.info("Found %d months to process", len(months))
    for yyyymm in months:
        out_path = args.output_dir / f"optical_cell_month_{yyyymm}.parquet"
        if args.skip_existing and out_path.exists():
            log.info("Skipping %s-%s (output exists)", yyyymm[:4], yyyymm[4:])
            continue
        process_month(yyyymm, args.output_dir, args.cloud_threshold, args.cleanup, args.dry_run)

    # Summary
    parquets = sorted(args.output_dir.glob("optical_cell_month_*.parquet"))
    log.info("=" * 60)
    log.info("Done. %d optical monthly parquets in %s", len(parquets), args.output_dir)
    if parquets:
        total_size = sum(p.stat().st_size for p in parquets)
        log.info("Total output size: %.1f MB", total_size / 1e6)


if __name__ == "__main__":
    main()
