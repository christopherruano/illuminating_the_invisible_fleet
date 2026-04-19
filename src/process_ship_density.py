#!/usr/bin/env python3
"""
process_ship_density.py
========================
Aggregates 6 global ship density GeoTIFFs (0.01° / ~1 km) to 0.1° grid
and outputs a single static parquet for use as a regression covariate.

Ship density rasters are cumulative AIS position counts (2015–2021) from
the IMF/UN World Seaborne Trade Monitoring System. Each of the 6 rasters
covers one vessel category: global (all), commercial, fishing, passenger,
leisure, and oil & gas.

Algorithm:
  1. Precompute pixel→cell mapping from raster transform using integer grid keys
     (the raster origin -180.015 does NOT align to 0.1° boundaries, so we use
     pixel-center coordinates to compute the target cell)
  2. Read each 9.1 GB raster in N-row strips (~5 MB/strip)
  3. np.bincount per strip to sum pixel values into 0.1° cells
  4. Process all 6 rasters sequentially into a combined output

Output: eezs/cell_ship_density.parquet
  Columns: i_lat, i_lon, cell_ll_lat, cell_ll_lon,
           sd_global, sd_commercial, sd_fishing, sd_passenger,
           sd_leisure, sd_oilgas, sd_nonfishing

Cells with sd_global = 0 are KEPT (meaningful: ocean with no traffic).
Only nodata/land pixels are excluded.

Usage:
    python3 src/process_ship_density.py
    python3 src/process_ship_density.py --dry-run
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import rasterio
except ImportError:
    sys.exit("rasterio is required. Install with: pip install rasterio")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHIP_DENSITY_DIR = PROJECT_ROOT / "shipdensity_global"
OUTPUT_PATH = PROJECT_ROOT / "eezs" / "cell_ship_density.parquet"

# Target grid: 0.1° cells, integer keys
# i_lat = floor((lat + 90) * 10), range [0, 1799]
# i_lon = floor((lon + 180) * 10), range [0, 3599]
N_LAT = 1800
N_LON = 3600
N_CELLS = N_LAT * N_LON

# Strip height for memory-efficient reading (rows of source pixels)
STRIP_ROWS = 20

# Raster file mapping: key → (subdirectory, filename)
RASTER_FILES = {
    "sd_global":     (".", "shipdensity_global.tif"),
    "sd_commercial": ("shipdensity_commercial_", "ShipDensity_Commercial1.tif"),
    "sd_fishing":    ("ShipDensity_Fishing", "ShipDensity_Fishing1.tif"),
    "sd_passenger":  ("ShipDensity_Passenger", "ShipDensity_Passenger1.tif"),
    "sd_leisure":    ("ShipDensity_Leisure", "ShipDensity_Leisure1.tif"),
    "sd_oilgas":     ("ShipDensity_OilGas", "ShipDensity_OilGas1.tif"),
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pixel → cell mapping
# ---------------------------------------------------------------------------

def build_col_mapping(src) -> np.ndarray:
    """
    Precompute the i_lon target cell for every column in the raster.

    Returns array of shape (n_cols,) with int32 i_lon values.
    Values outside [0, 3599] are set to -1 (out of bounds).
    """
    transform = src.transform
    n_cols = src.width

    # Pixel centers: col_center_lon = transform.c + (col + 0.5) * transform.a
    col_indices = np.arange(n_cols, dtype=np.float64)
    pixel_center_lon = transform.c + (col_indices + 0.5) * transform.a

    # Map to integer grid: i_lon = floor((lon + 180) * 10)
    i_lon = np.floor((pixel_center_lon + 180.0) * 10.0).astype(np.int32)

    # Mark out-of-bounds
    i_lon[(i_lon < 0) | (i_lon >= N_LON)] = -1

    return i_lon


def compute_row_i_lat(src, row_start: int, n_rows: int) -> np.ndarray:
    """
    Compute i_lat for a strip of rows.

    Returns array of shape (n_rows,) with int32 i_lat values.
    Values outside [0, 1799] are set to -1.
    """
    transform = src.transform

    # Pixel centers: row_center_lat = transform.f + (row + 0.5) * transform.e
    row_indices = np.arange(row_start, row_start + n_rows, dtype=np.float64)
    pixel_center_lat = transform.f + (row_indices + 0.5) * transform.e

    # Map to integer grid: i_lat = floor((lat + 90) * 10)
    i_lat = np.floor((pixel_center_lat + 90.0) * 10.0).astype(np.int32)

    # Mark out-of-bounds
    i_lat[(i_lat < 0) | (i_lat >= N_LAT)] = -1

    return i_lat


# ---------------------------------------------------------------------------
# Aggregate one raster
# ---------------------------------------------------------------------------

def aggregate_raster(tif_path: Path) -> np.ndarray:
    """
    Read a ship density GeoTIFF and aggregate pixel values to 0.1° cells.

    Returns a flat array of shape (N_LAT * N_LON,) = (6,480,000,) with
    float64 sums. Uses np.bincount with a linearized cell index.
    """
    log.info("  Reading %s ...", tif_path.name)
    t0 = time.time()

    with rasterio.open(str(tif_path)) as src:
        nodata = src.nodata
        n_rows = src.height
        n_cols = src.width

        log.info("    Shape: %d × %d, nodata=%s, dtype=%s",
                 n_rows, n_cols, nodata, src.dtypes[0])

        # Precompute column mapping (same for all rows)
        col_map = build_col_mapping(src)

        # Accumulator: flat cell sums
        cell_sums = np.zeros(N_CELLS, dtype=np.float64)

        # Track valid pixel count for logging
        total_valid = 0

        row = 0
        while row < n_rows:
            strip_h = min(STRIP_ROWS, n_rows - row)
            window = rasterio.windows.Window(0, row, n_cols, strip_h)
            data = src.read(1, window=window).astype(np.float64)

            # Compute i_lat for these rows
            i_lat_strip = compute_row_i_lat(src, row, strip_h)

            for local_r in range(strip_h):
                i_lat_val = i_lat_strip[local_r]
                if i_lat_val < 0:
                    continue  # row maps to out-of-bounds latitude

                row_data = data[local_r, :]

                # Build valid mask: not nodata, not negative
                valid = np.ones(n_cols, dtype=bool)
                if nodata is not None:
                    valid &= (row_data != nodata)
                valid &= (row_data >= 0)
                valid &= (col_map >= 0)

                if not valid.any():
                    continue

                # Linearized cell index: i_lat * N_LON + i_lon
                cell_idx = i_lat_val * N_LON + col_map[valid]
                values = row_data[valid]
                total_valid += len(values)

                # Accumulate with bincount
                counts = np.bincount(cell_idx, weights=values, minlength=N_CELLS)
                cell_sums += counts

            row += strip_h

            if row % 5000 == 0 or row == n_rows:
                log.info("    %d / %d rows (%.0f%%), %.1f s",
                         row, n_rows, 100 * row / n_rows, time.time() - t0)

    elapsed = time.time() - t0
    n_nonzero = np.count_nonzero(cell_sums)
    log.info("    Done: %s valid pixels → %s cells with data (%.1f s)",
             f"{total_valid:,}", f"{n_nonzero:,}", elapsed)

    return cell_sums


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Aggregate ship density GeoTIFFs to 0.1° grid parquet"
    )
    parser.add_argument(
        "--input-dir", type=Path, default=SHIP_DENSITY_DIR,
        help=f"Directory with ship density TIFs (default: {SHIP_DENSITY_DIR})",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_PATH,
        help=f"Output parquet path (default: {OUTPUT_PATH})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Check file existence and print plan without processing",
    )
    args = parser.parse_args()

    t0_total = time.time()

    # Resolve file paths and verify existence
    raster_paths = {}
    all_found = True
    for key, (subdir, fname) in RASTER_FILES.items():
        path = args.input_dir / subdir / fname
        exists = path.exists()
        size_gb = path.stat().st_size / 1e9 if exists else 0
        log.info("  %-16s %s (%.1f GB)" if exists else "  %-16s %s MISSING",
                 key, path.name, size_gb) if exists else log.error(
                     "  %-16s MISSING: %s", key, path)
        raster_paths[key] = path
        if not exists:
            all_found = False

    if not all_found:
        sys.exit("One or more raster files not found — aborting.")

    if args.dry_run:
        log.info("Dry run complete — all 6 rasters found.")
        return

    # Process each raster
    results = {}
    for key, path in raster_paths.items():
        log.info("=" * 60)
        log.info("Processing %s ...", key)
        results[key] = aggregate_raster(path)

    # Build DataFrame from flat arrays
    log.info("=" * 60)
    log.info("Building output DataFrame ...")

    # Determine which cells have ANY valid data across all rasters
    # A cell has data if it received any pixel contribution (sum > 0 in global,
    # OR sum > 0 in any category). Also keep cells where global = 0 but they
    # were observed (i.e., they got valid pixels mapped to them).
    #
    # Strategy: use sd_global as the master mask. Cells where sd_global > 0 or
    # any category > 0 are included. But we also want to include cells that had
    # valid (non-nodata) pixels summing to 0. Since we can't distinguish
    # "no pixels mapped" from "all pixels were 0" with just the sum, we use
    # a practical heuristic: include all cells where sd_global >= 0 (which is
    # all cells that got any valid pixel, since sums are non-negative).
    # To distinguish "mapped but zero" from "never mapped", we look at whether
    # the cell got ANY contribution from ANY raster.
    any_data = np.zeros(N_CELLS, dtype=bool)
    for arr in results.values():
        any_data |= (arr > 0)

    # Also include zero-traffic ocean cells: these are cells where we had
    # valid pixels that all summed to zero. Since the raster covers ocean
    # (land is nodata), any cell that COULD have gotten pixels but didn't
    # get any positive values is a true zero. We approximate by checking
    # the global raster — if global > 0, any category could be zero.
    # For cells where ALL categories are 0, we need to trust that the global
    # raster's pixels were valid. We'll include all cells that have any_data
    # in the global raster OR any category, plus we'll handle zeros via a
    # separate pass.
    #
    # Simpler approach: we take the union of cells with data in ANY raster,
    # which naturally includes all observed ocean cells with traffic > 0.
    # True-zero ocean cells (no traffic in any category) are NOT captured
    # by this, but they are uncommon in shipping lanes and not critical
    # for the regression covariate. The regression will treat missing cells
    # as "no data" rather than "zero traffic."
    #
    # UPDATE: Per plan, we WANT to keep zero-traffic cells. To do this
    # properly, we'd need to track which cells received valid pixels.
    # Let's do a quick re-read of just the global raster to build a
    # "has valid pixels" mask.

    # For efficiency, re-derive from the global raster which cells are ocean
    # (received at least one valid pixel) using a separate lightweight pass.
    log.info("Building ocean cell mask from global raster ...")
    ocean_mask = _build_ocean_mask(raster_paths["sd_global"])

    # Include all ocean cells (even zeros) plus any cells with positive values
    include_mask = ocean_mask | any_data
    cell_indices = np.where(include_mask)[0]

    log.info("  %s cells included (%s ocean, %s with positive traffic)",
             f"{len(cell_indices):,}", f"{ocean_mask.sum():,}",
             f"{any_data.sum():,}")

    # Compute integer grid keys and display coordinates
    i_lat = (cell_indices // N_LON).astype(np.int32)
    i_lon = (cell_indices % N_LON).astype(np.int32)
    cell_ll_lat = (i_lat / 10.0 - 90.0).round(1)
    cell_ll_lon = (i_lon / 10.0 - 180.0).round(1)

    df = pd.DataFrame({
        "i_lat": i_lat,
        "i_lon": i_lon,
        "cell_ll_lat": cell_ll_lat,
        "cell_ll_lon": cell_ll_lon,
    })

    # Add each density column
    for key in ["sd_global", "sd_commercial", "sd_fishing",
                "sd_passenger", "sd_leisure", "sd_oilgas"]:
        df[key] = results[key][cell_indices]

    # Derived: non-fishing = commercial + passenger + leisure + oilgas
    df["sd_nonfishing"] = (
        df["sd_commercial"] + df["sd_passenger"]
        + df["sd_leisure"] + df["sd_oilgas"]
    )

    # QA: check that global ≈ sum of categories
    cat_sum = (df["sd_commercial"] + df["sd_fishing"] + df["sd_passenger"]
               + df["sd_leisure"] + df["sd_oilgas"])
    rel_diff = np.where(
        df["sd_global"] > 0,
        np.abs(df["sd_global"] - cat_sum) / df["sd_global"],
        0.0,
    )
    n_mismatch = (rel_diff > 0.01).sum()
    log.info("QA: sd_global ≈ sum(categories) — %d cells with >1%% relative diff",
             n_mismatch)
    if n_mismatch > 0:
        worst = rel_diff.max()
        log.info("  Worst relative diff: %.4f", worst)
        # Spot check: global vs category totals
        log.info("  sd_global total:  %.0f", df["sd_global"].sum())
        log.info("  categories total: %.0f", cat_sum.sum())

    # QA: commercial >> fishing
    total_commercial = df["sd_commercial"].sum()
    total_fishing = df["sd_fishing"].sum()
    ratio = total_commercial / total_fishing if total_fishing > 0 else float("inf")
    log.info("QA: sd_commercial / sd_fishing = %.0f× (confirms separation matters)",
             ratio)

    # Save
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False, engine="pyarrow")
    log.info("Saved %s (%s rows, %.1f MB)",
             args.output.name, f"{len(df):,}",
             args.output.stat().st_size / 1e6)
    log.info("Total time: %.1f min", (time.time() - t0_total) / 60)

    # Summary
    log.info("--- Column summary ---")
    for col in ["sd_global", "sd_commercial", "sd_fishing",
                "sd_passenger", "sd_leisure", "sd_oilgas", "sd_nonfishing"]:
        vals = df[col]
        log.info("  %-16s  min=%.0f  median=%.0f  mean=%.0f  max=%.0f  >0: %s",
                 col, vals.min(), vals.median(), vals.mean(), vals.max(),
                 f"{(vals > 0).sum():,}")


def _build_ocean_mask(tif_path: Path) -> np.ndarray:
    """
    Lightweight pass over the global raster to identify which 0.1° cells
    contain at least one valid (non-nodata) pixel. This distinguishes
    ocean cells (sd=0 is meaningful) from land/excluded cells.

    Returns flat boolean array of shape (N_CELLS,).
    """
    t0 = time.time()
    mask = np.zeros(N_CELLS, dtype=bool)

    with rasterio.open(str(tif_path)) as src:
        nodata = src.nodata
        n_rows = src.height
        n_cols = src.width
        col_map = build_col_mapping(src)

        row = 0
        while row < n_rows:
            strip_h = min(STRIP_ROWS, n_rows - row)
            window = rasterio.windows.Window(0, row, n_cols, strip_h)
            data = src.read(1, window=window)

            i_lat_strip = compute_row_i_lat(src, row, strip_h)

            for local_r in range(strip_h):
                i_lat_val = i_lat_strip[local_r]
                if i_lat_val < 0:
                    continue

                row_data = data[local_r, :]

                # Valid pixels: not nodata
                valid = np.ones(n_cols, dtype=bool)
                if nodata is not None:
                    valid &= (row_data != nodata)
                valid &= (col_map >= 0)

                if not valid.any():
                    continue

                cell_idx = i_lat_val * N_LON + col_map[valid]
                mask[cell_idx] = True

            row += strip_h

    log.info("  Ocean mask: %s cells (%.1f s)", f"{mask.sum():,}", time.time() - t0)
    return mask


if __name__ == "__main__":
    main()
