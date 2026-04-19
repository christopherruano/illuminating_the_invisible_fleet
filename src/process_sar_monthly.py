#!/usr/bin/env python3
"""
process_sar_monthly.py
======================
Processes SAR detection footprints (coverage) and vessel detections into
0.1° grid cell-month parquets with proper observability normalization.

Coverage footprint CSV → rasterized scene counts per 0.1° cell (denominator)
Detection CSV → gridded vessel counts per 0.1° cell (numerator)

Output schema matches the VIIRS pattern:
  cell_id, cell_ll_lat, cell_ll_lon, year, month, month_start,
  n_scenes (denominator), n_detect_total, n_detect_unmatched,
  n_detect_fishing, n_detect_dark_fishing (unmatched AND fishing),
  sar_dark_intensity (= n_detect_dark_fishing / n_scenes),
  observed_flag

Usage:
    # Process all available months (footprints in radar/coverage/, detections in radar/detections/)
    python src/process_sar_monthly.py

    # Process and delete footprint CSVs after aggregation (detection files are kept)
    python src/process_sar_monthly.py --cleanup

    # Skip months already processed
    python src/process_sar_monthly.py --cleanup --skip-existing

    # Dry run
    python src/process_sar_monthly.py --dry-run
"""

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
    from shapely import from_wkt, make_valid
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from rasterio.enums import MergeAlg
except ImportError:
    sys.exit(
        "Required packages missing. Install with:\n"
        "  pip install geopandas shapely rasterio"
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
COVERAGE_DIR = PROJECT_ROOT / "radar" / "coverage"
DETECTION_DIR = PROJECT_ROOT / "radar" / "detections"
# Also check radar/ root for detection files (legacy location)
DETECTION_DIR_LEGACY = PROJECT_ROOT / "radar"
OUTPUT_DIR = PROJECT_ROOT / "sar_monthly_grid"

TARGET_RES = 0.1  # degrees
GRID_COLS = 3600  # 360 / 0.1
GRID_ROWS = 1800  # 180 / 0.1
TRANSFORM = from_bounds(-180, -90, 180, 90, GRID_COLS, GRID_ROWS)

# Thresholds
MATCHING_SCORE_THRESHOLD = 0.01
FISHING_SCORE_THRESHOLD = 0.5

# Date extraction from filenames
FOOTPRINT_PATTERN = re.compile(r"sar_detections_footprints_(\d{6})\.csv")
DETECTION_PATTERN = re.compile(r"sar_vessel_detections_pipe[v\w]+_(\d{6})\.csv")

CHUNK_SIZE = 500  # rows per chunk for footprint parsing (memory management)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def find_footprint_files(coverage_dir: Path) -> dict[str, Path]:
    """Find footprint CSVs, return dict of YYYYMM → path."""
    result = {}
    if not coverage_dir.exists():
        return result
    for f in coverage_dir.glob("sar_detections_footprints_*.csv"):
        m = FOOTPRINT_PATTERN.match(f.name)
        if m:
            result[m.group(1)] = f
    return dict(sorted(result.items()))


def find_detection_file(yyyymm: str) -> Path | None:
    """Find the detection CSV for a given YYYYMM, checking both directories."""
    for d in [DETECTION_DIR, DETECTION_DIR_LEGACY]:
        if not d.exists():
            continue
        for f in d.glob(f"sar_vessel_detections_*_{yyyymm}.csv"):
            # Skip duplicate files (browser re-downloads)
            if "(1)" in f.name:
                continue
            return f
    return None


# ---------------------------------------------------------------------------
# Footprint → coverage raster
# ---------------------------------------------------------------------------

def rasterize_footprints(footprint_path: Path) -> np.ndarray:
    """
    Read SAR footprint CSV and rasterize to 0.1° grid.
    Returns array of shape (GRID_ROWS, GRID_COLS) with scene counts per cell.
    Processes in chunks to manage memory (WKT strings are very large).
    """
    log.info("  Rasterizing footprints from %s ...", footprint_path.name)
    coverage = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    total_scenes = 0
    failed_wkt = 0

    for chunk_idx, chunk in enumerate(pd.read_csv(footprint_path, chunksize=CHUNK_SIZE)):
        if chunk_idx == 0:
            if "footprint_wkt" in chunk.columns:
                wkt_col = "footprint_wkt"
            else:
                wkt_col = chunk.columns[4]
                log.info("  No header in %s — using column index 4 for WKT", footprint_path.name)

        geoms = []
        for wkt_str in chunk[wkt_col]:
            try:
                geom = from_wkt(wkt_str)
                if geom is not None and not geom.is_empty:
                    geom = make_valid(geom)
                    geoms.append(geom)
            except Exception:
                failed_wkt += 1

        if geoms:
            shapes = [(g, 1) for g in geoms]
            chunk_raster = rasterize(
                shapes,
                out_shape=(GRID_ROWS, GRID_COLS),
                transform=TRANSFORM,
                dtype="int32",
                fill=0,
                merge_alg=MergeAlg.add,
            )
            coverage += chunk_raster

        total_scenes += len(chunk)
        if (chunk_idx + 1) % 5 == 0:
            log.info(
                "    %d scenes processed (%d chunks)",
                total_scenes, chunk_idx + 1,
            )

    log.info(
        "  Done: %d scenes, %d failed WKT, %d cells with coverage",
        total_scenes, failed_wkt, (coverage > 0).sum(),
    )
    return coverage


# ---------------------------------------------------------------------------
# Detections → gridded counts
# ---------------------------------------------------------------------------

def grid_detections(detection_path: Path) -> pd.DataFrame:
    """
    Read SAR detection CSV, grid to 0.1° cells, count by match/fishing status.
    """
    log.info("  Gridding detections from %s ...", detection_path.name)

    df = pd.read_csv(detection_path)
    n_total = len(df)

    # Grid to 0.1° lower-left
    df["cell_ll_lat"] = np.floor(df["lat"] * 10).astype(np.float64) / 10
    df["cell_ll_lon"] = np.floor(df["lon"] * 10).astype(np.float64) / 10

    # Classification flags
    df["is_matched"] = (
        df["matching_score"].notna()
        & (df["matching_score"] >= MATCHING_SCORE_THRESHOLD)
        & df["mmsi"].notna()
    )
    df["is_fishing"] = df["fishing_score"].notna() & (
        df["fishing_score"] >= FISHING_SCORE_THRESHOLD
    )
    df["is_dark_fishing"] = ~df["is_matched"] & df["is_fishing"]

    # Aggregate to cell
    agg = (
        df.groupby(["cell_ll_lat", "cell_ll_lon"])
        .agg(
            n_detect_total=("lat", "count"),
            n_detect_unmatched=("is_matched", lambda x: (~x).sum()),
            n_detect_fishing=("is_fishing", "sum"),
            n_detect_dark_fishing=("is_dark_fishing", "sum"),
        )
        .reset_index()
    )
    agg["n_detect_dark_fishing"] = agg["n_detect_dark_fishing"].astype(np.int32)
    agg["n_detect_fishing"] = agg["n_detect_fishing"].astype(np.int32)
    agg["n_detect_unmatched"] = agg["n_detect_unmatched"].astype(np.int32)

    log.info(
        "  Done: %d detections → %d cells (%d unmatched, %d dark fishing)",
        n_total,
        len(agg),
        agg["n_detect_unmatched"].sum(),
        agg["n_detect_dark_fishing"].sum(),
    )
    return agg


# ---------------------------------------------------------------------------
# Combine coverage + detections
# ---------------------------------------------------------------------------

def build_cell_month(
    coverage: np.ndarray,
    detections: pd.DataFrame | None,
    year: int,
    month: int,
) -> pd.DataFrame:
    """Combine rasterized coverage with gridded detections into cell-month table."""

    # Convert coverage raster to DataFrame (only cells with coverage > 0)
    rows_idx, cols_idx = np.where(coverage > 0)
    ll_lons = np.round(-180.0 + cols_idx * TARGET_RES, 1)
    ll_lats = np.round(90.0 - (rows_idx + 1) * TARGET_RES, 1)

    df = pd.DataFrame({
        "cell_ll_lat": ll_lats,
        "cell_ll_lon": ll_lons,
        "n_scenes": coverage[rows_idx, cols_idx].astype(np.int32),
    })

    # Merge detections if available
    if detections is not None and len(detections) > 0:
        df = df.merge(
            detections,
            on=["cell_ll_lat", "cell_ll_lon"],
            how="left",
        )
    else:
        df["n_detect_total"] = 0
        df["n_detect_unmatched"] = 0
        df["n_detect_fishing"] = 0
        df["n_detect_dark_fishing"] = 0

    # Fill NaN detection counts with 0 (observed but no detections = true zero)
    for col in ["n_detect_total", "n_detect_unmatched", "n_detect_fishing", "n_detect_dark_fishing"]:
        df[col] = df[col].fillna(0).astype(np.int32)

    # Add identifiers and computed columns
    df.insert(0, "cell_id", [f"{la:.1f}|{lo:.1f}" for la, lo in zip(df["cell_ll_lat"], df["cell_ll_lon"])])
    df["year"] = np.int16(year)
    df["month"] = np.int8(month)
    df["month_start"] = pd.Timestamp(year, month, 1)
    df["sar_dark_intensity"] = np.where(
        df["n_scenes"] > 0,
        df["n_detect_dark_fishing"] / df["n_scenes"],
        np.nan,
    )
    df["observed_flag"] = df["n_scenes"] > 0

    return df


# ---------------------------------------------------------------------------
# Process one month
# ---------------------------------------------------------------------------

def process_month(
    yyyymm: str,
    footprint_path: Path,
    output_dir: Path,
    cleanup: bool = False,
    dry_run: bool = False,
) -> Path | None:
    year = int(yyyymm[:4])
    month = int(yyyymm[4:6])
    label = f"{year}-{month:02d}"
    out_path = output_dir / f"sar_cell_month_{yyyymm}.parquet"

    if dry_run:
        det = find_detection_file(yyyymm)
        log.info(
            "[DRY RUN] %s: footprint=%s, detections=%s → %s",
            label, footprint_path.name,
            det.name if det else "MISSING",
            out_path.name,
        )
        return None

    log.info("=" * 60)
    log.info("Processing SAR %s ...", label)
    t0 = time.time()

    # Step 1: Rasterize footprints → coverage
    coverage = rasterize_footprints(footprint_path)

    # Step 2: Grid detections
    det_path = find_detection_file(yyyymm)
    detections = None
    if det_path:
        detections = grid_detections(det_path)
    else:
        log.warning("  No detection file found for %s — coverage-only output", label)

    # Step 3: Combine
    df = build_cell_month(coverage, detections, year, month)

    # Step 4: Save
    df.to_parquet(out_path, index=False, engine="pyarrow")
    log.info(
        "  Saved %s (%s rows, %.1f MB, %s cells with dark fishing, %.0fs)",
        out_path.name,
        f"{len(df):,}",
        out_path.stat().st_size / 1e6,
        f"{(df['n_detect_dark_fishing'] > 0).sum():,}",
        time.time() - t0,
    )

    # Step 5: Cleanup footprint (large file)
    if cleanup:
        log.info(
            "  Deleting footprint: %s (%.0f MB)",
            footprint_path.name, footprint_path.stat().st_size / 1e6,
        )
        footprint_path.unlink()

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Aggregate SAR footprints + detections to 0.1° grid parquets"
    )
    parser.add_argument(
        "--input", type=Path, default=None,
        help="Process a single footprint CSV",
    )
    parser.add_argument(
        "--coverage-dir", type=Path, default=COVERAGE_DIR,
        help=f"Directory with footprint CSVs (default: {COVERAGE_DIR})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument("--cleanup", action="store_true", help="Delete footprint CSVs after processing")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-processed months")
    parser.add_argument("--dry-run", action="store_true", help="Show plan without executing")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        m = FOOTPRINT_PATTERN.match(args.input.name)
        if not m:
            sys.exit(f"Cannot parse YYYYMM from: {args.input.name}")
        process_month(m.group(1), args.input, args.output_dir, args.cleanup, args.dry_run)
        return

    # Batch mode
    footprints = find_footprint_files(args.coverage_dir)
    if not footprints:
        log.warning("No footprint CSVs found in %s", args.coverage_dir)
        return

    log.info("Found %d months of SAR footprints", len(footprints))
    for yyyymm, fp_path in footprints.items():
        out_path = args.output_dir / f"sar_cell_month_{yyyymm}.parquet"
        if args.skip_existing and out_path.exists():
            log.info("Skipping %s-%s (output exists)", yyyymm[:4], yyyymm[4:])
            continue
        process_month(yyyymm, fp_path, args.output_dir, args.cleanup, args.dry_run)

    # Summary
    parquets = sorted(args.output_dir.glob("sar_cell_month_*.parquet"))
    log.info("=" * 60)
    log.info("Done. %d SAR monthly parquets in %s", len(parquets), args.output_dir)
    if parquets:
        total_size = sum(p.stat().st_size for p in parquets)
        log.info("Total output size: %.1f MB", total_size / 1e6)


if __name__ == "__main__":
    main()
