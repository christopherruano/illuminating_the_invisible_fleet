#!/usr/bin/env python3
"""
process_viirs_monthly.py
========================
Reads monthly VIIRS VBD GeoTIFF composites (cvg.tif + n_detect.tif),
aggregates from 15 arc-second to 0.1° grid, and outputs compact parquet
files for viirs_cell_month.

The cvg layer provides the DENOMINATOR (satellite overpasses per pixel).
The n_detect layer provides the NUMERATOR (detection counts per pixel).
Without cvg, you cannot distinguish "no boats" from "no observation."

Usage:
    # Process everything in monthly-global/ (zips + extracted dirs)
    python src/process_viirs_monthly.py

    # Process a single zip or directory
    python src/process_viirs_monthly.py --input viirs_data/monthly-global/VBD_npp_20170301-20170331_global_v23.zip

    # Process and auto-delete source TIFs/zips after aggregation
    python src/process_viirs_monthly.py --cleanup

    # Skip months that already have output parquets
    python src/process_viirs_monthly.py --skip-existing

    # Dry run: show what would be processed without doing it
    python src/process_viirs_monthly.py --dry-run
"""

import argparse
import logging
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    sys.exit(
        "rasterio is required. Install with:\n"
        "  pip install rasterio\n"
        "On macOS you may also need: brew install gdal"
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "viirs_data" / "monthly-global"
OUTPUT_DIR = PROJECT_ROOT / "viirs_monthly_grid"

# 15 arc-seconds native resolution → 0.1° target
NATIVE_RES_ARCSEC = 15
TARGET_RES_DEG = 0.1
BLOCK_SIZE = int(TARGET_RES_DEG / (NATIVE_RES_ARCSEC / 3600))  # = 24

# Date extraction pattern from filenames
DATE_PATTERN = re.compile(
    r"VBD_npp_(\d{4})(\d{2})\d{2}-\d{8}_global"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Find inputs
# ---------------------------------------------------------------------------

def parse_year_month(name: str) -> tuple[int, int] | None:
    """Extract (year, month) from a VBD monthly filename/dirname."""
    m = DATE_PATTERN.search(name)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def find_tifs_in_dir(dirpath: Path) -> tuple[Path | None, Path | None]:
    """Find cvg and n_detect TIFs in an extracted directory."""
    cvg = ndet = None
    for f in dirpath.rglob("*.tif"):
        lowname = f.name.lower()
        if ".cvg." in lowname:
            cvg = f
        elif ".n_detect." in lowname:
            ndet = f
    return cvg, ndet


def discover_inputs(input_dir: Path) -> list[dict]:
    """
    Discover all processable monthly inputs (zips and extracted dirs).
    Returns list of dicts with keys: year, month, kind ('zip'|'dir'), path.
    """
    inputs = []
    seen_ym = set()

    for item in sorted(input_dir.iterdir()):
        if item.name.startswith("."):
            continue

        ym = parse_year_month(item.name)
        if ym is None:
            continue

        if item.is_dir():
            cvg, ndet = find_tifs_in_dir(item)
            if cvg and ndet:
                inputs.append({
                    "year": ym[0], "month": ym[1],
                    "kind": "dir", "path": item,
                    "cvg": cvg, "ndet": ndet,
                })
                seen_ym.add(ym)

        elif item.suffix == ".zip":
            if ym not in seen_ym:  # prefer extracted dir if both exist
                inputs.append({
                    "year": ym[0], "month": ym[1],
                    "kind": "zip", "path": item,
                })
                seen_ym.add(ym)

    inputs.sort(key=lambda x: (x["year"], x["month"]))
    return inputs


# ---------------------------------------------------------------------------
# TIF aggregation (memory-efficient strip processing)
# ---------------------------------------------------------------------------

def aggregate_tif(tif_path: Path) -> tuple[np.ndarray, float, float]:
    """
    Read a GeoTIFF and aggregate to 0.1° by summing 24×24 pixel blocks.

    Returns (grid, origin_lon, origin_lat) where:
        grid.shape = (n_lat_cells, n_lon_cells)
        origin_lon = longitude of the left edge of column 0
        origin_lat = latitude of the top edge of row 0
    """
    with rasterio.open(str(tif_path)) as src:
        nrows, ncols = src.height, src.width
        nodata = src.nodata
        transform = src.transform

        # Verify dimensions are divisible by BLOCK_SIZE
        out_rows = nrows // BLOCK_SIZE
        out_cols = ncols // BLOCK_SIZE
        usable_rows = out_rows * BLOCK_SIZE
        usable_cols = out_cols * BLOCK_SIZE

        log.debug(
            "  TIF: %d×%d pixels → %d×%d cells (0.1°)",
            ncols, nrows, out_cols, out_rows,
        )

        result = np.zeros((out_rows, out_cols), dtype=np.float64)

        for i in range(out_rows):
            window = Window(0, i * BLOCK_SIZE, usable_cols, BLOCK_SIZE)
            strip = src.read(1, window=window).astype(np.float64)

            # Replace nodata / fill values with 0
            if nodata is not None:
                strip[strip == nodata] = 0.0
            strip[strip < 0] = 0.0  # safety: no negative counts

            # Reshape (BLOCK_SIZE, usable_cols) → (BLOCK_SIZE, out_cols, BLOCK_SIZE)
            # then sum over axes 0 and 2 to get (out_cols,)
            block_sums = strip.reshape(BLOCK_SIZE, out_cols, BLOCK_SIZE).sum(axis=(0, 2))
            result[i, :] = block_sums

            if (i + 1) % 300 == 0:
                log.info("    processed %d / %d row-blocks (%.0f%%)", i + 1, out_rows, 100 * (i + 1) / out_rows)

        # Origin from the affine transform
        origin_lon = transform.c  # x offset (left edge)
        origin_lat = transform.f  # y offset (top edge)

    return result, origin_lon, origin_lat


def grids_to_dataframe(
    cvg_grid: np.ndarray,
    ndet_grid: np.ndarray,
    origin_lon: float,
    origin_lat: float,
    year: int,
    month: int,
) -> pd.DataFrame:
    """Convert aggregated grids to a DataFrame, keeping only observed cells."""
    out_rows, out_cols = cvg_grid.shape

    # Build coordinate arrays (lower-left corner of each 0.1° cell)
    lons = origin_lon + np.arange(out_cols) * TARGET_RES_DEG          # left edge = ll_lon
    lats = origin_lat - (np.arange(out_rows) + 1) * TARGET_RES_DEG   # bottom edge = ll_lat

    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Flatten everything
    flat_lon = np.round(lon_grid.ravel(), 1)
    flat_lat = np.round(lat_grid.ravel(), 1)
    flat_cvg = cvg_grid.ravel()
    flat_ndet = ndet_grid.ravel()

    # Keep only cells where the satellite actually observed (cvg > 0)
    # OR where detections exist (shouldn't happen without cvg, but be safe)
    mask = (flat_cvg > 0) | (flat_ndet > 0)
    log.info(
        "  %s cells total, %s with observations (%.1f%%)",
        f"{len(mask):,}", f"{mask.sum():,}", 100 * mask.sum() / len(mask),
    )

    lat_vals = flat_lat[mask]
    lon_vals = flat_lon[mask]

    df = pd.DataFrame({
        "cell_id": pd.array(
            [f"{la:.1f}|{lo:.1f}" for la, lo in zip(lat_vals, lon_vals)],
            dtype="string",
        ),
        "cell_ll_lat": lat_vals,
        "cell_ll_lon": lon_vals,
        "year": np.int16(year),
        "month": np.int8(month),
        "month_start": pd.Timestamp(year, month, 1),
        "n_detect_sum": flat_ndet[mask].astype(np.int32),
        "cvg_sum": flat_cvg[mask].astype(np.int32),
    })

    # Compute intensity: detections per overpass (NULL if cvg == 0)
    df["viirs_intensity"] = np.where(
        df["cvg_sum"] > 0,
        df["n_detect_sum"] / df["cvg_sum"],
        np.nan,
    )
    df["observed_flag"] = df["cvg_sum"] > 0

    return df


# ---------------------------------------------------------------------------
# Process a single month
# ---------------------------------------------------------------------------

def process_month(
    entry: dict,
    output_dir: Path,
    cleanup: bool = False,
    dry_run: bool = False,
) -> Path | None:
    """Process one month's cvg + n_detect TIFs → parquet."""
    year, month = entry["year"], entry["month"]
    label = f"{year}-{month:02d}"
    out_path = output_dir / f"viirs_cell_month_{year}{month:02d}.parquet"

    if dry_run:
        log.info("[DRY RUN] Would process %s → %s", label, out_path.name)
        return None

    log.info("=" * 60)
    log.info("Processing %s ...", label)

    tmpdir = None
    cvg_path = None
    ndet_path = None

    try:
        if entry["kind"] == "zip":
            # Extract only the two TIFs we need
            tmpdir = tempfile.mkdtemp(prefix=f"viirs_{label}_")
            log.info("  Extracting cvg + n_detect from %s ...", entry["path"].name)

            with zipfile.ZipFile(entry["path"], "r") as zf:
                members = zf.namelist()
                cvg_members = [m for m in members if ".cvg." in m.lower() and m.endswith(".tif")]
                ndet_members = [m for m in members if ".n_detect." in m.lower() and m.endswith(".tif")]

                if not cvg_members:
                    log.error("  No cvg.tif found in %s — skipping", entry["path"].name)
                    return None
                if not ndet_members:
                    log.error("  No n_detect.tif found in %s — skipping", entry["path"].name)
                    return None

                zf.extract(cvg_members[0], tmpdir)
                zf.extract(ndet_members[0], tmpdir)

                cvg_path = Path(tmpdir) / cvg_members[0]
                ndet_path = Path(tmpdir) / ndet_members[0]

            log.info("  Extracted: cvg=%.1f GB, ndet=%.1f GB",
                     cvg_path.stat().st_size / 1e9, ndet_path.stat().st_size / 1e9)

        else:
            # Already extracted
            cvg_path = entry["cvg"]
            ndet_path = entry["ndet"]
            log.info("  Using extracted TIFs: %s, %s", cvg_path.name, ndet_path.name)

        # Aggregate both TIFs
        log.info("  Aggregating cvg.tif ...")
        cvg_grid, origin_lon, origin_lat = aggregate_tif(cvg_path)

        log.info("  Aggregating n_detect.tif ...")
        ndet_grid, _, _ = aggregate_tif(ndet_path)

        # Convert to DataFrame
        df = grids_to_dataframe(cvg_grid, ndet_grid, origin_lon, origin_lat, year, month)

        # Save
        df.to_parquet(out_path, index=False, engine="pyarrow")
        log.info("  Saved %s (%s rows, %.1f MB)",
                 out_path.name, f"{len(df):,}", out_path.stat().st_size / 1e6)

        # Cleanup
        if cleanup:
            if entry["kind"] == "zip":
                log.info("  Deleting zip: %s (%.1f GB)",
                         entry["path"].name, entry["path"].stat().st_size / 1e9)
                entry["path"].unlink()
            elif entry["kind"] == "dir":
                dir_size = sum(f.stat().st_size for f in entry["path"].rglob("*") if f.is_file())
                log.info("  Deleting extracted dir: %s (%.1f GB)",
                         entry["path"].name, dir_size / 1e9)
                shutil.rmtree(entry["path"])

        return out_path

    finally:
        # Always clean up temp extraction directory
        if tmpdir and os.path.exists(tmpdir):
            shutil.rmtree(tmpdir)
            log.debug("  Cleaned up temp dir")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Aggregate monthly VIIRS VBD GeoTIFFs to 0.1° grid parquets"
    )
    parser.add_argument(
        "--input", type=Path, default=None,
        help="Process a single zip or extracted directory instead of all"
    )
    parser.add_argument(
        "--input-dir", type=Path, default=INPUT_DIR,
        help=f"Directory containing monthly zips/dirs (default: {INPUT_DIR})"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help=f"Output directory for parquets (default: {OUTPUT_DIR})"
    )
    parser.add_argument(
        "--cleanup", action="store_true",
        help="Delete source TIFs/zips after successful aggregation"
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip months that already have output parquets"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be processed without doing it"
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        # Single file/dir mode
        ym = parse_year_month(args.input.name)
        if ym is None:
            sys.exit(f"Cannot parse year/month from: {args.input.name}")

        if args.input.suffix == ".zip":
            entry = {"year": ym[0], "month": ym[1], "kind": "zip", "path": args.input}
        elif args.input.is_dir():
            cvg, ndet = find_tifs_in_dir(args.input)
            if not cvg or not ndet:
                sys.exit(f"Cannot find cvg + n_detect TIFs in {args.input}")
            entry = {"year": ym[0], "month": ym[1], "kind": "dir", "path": args.input, "cvg": cvg, "ndet": ndet}
        else:
            sys.exit(f"Input must be a .zip file or directory: {args.input}")

        process_month(entry, args.output_dir, cleanup=args.cleanup, dry_run=args.dry_run)
        return

    # Batch mode: discover and process all
    inputs = discover_inputs(args.input_dir)
    if not inputs:
        log.warning("No monthly inputs found in %s", args.input_dir)
        return

    log.info("Found %d months to process", len(inputs))
    for entry in inputs:
        label = f"{entry['year']}-{entry['month']:02d}"
        out_path = args.output_dir / f"viirs_cell_month_{entry['year']}{entry['month']:02d}.parquet"

        if args.skip_existing and out_path.exists():
            log.info("Skipping %s (output exists)", label)
            continue

        process_month(entry, args.output_dir, cleanup=args.cleanup, dry_run=args.dry_run)

    # Summary
    parquets = sorted(args.output_dir.glob("viirs_cell_month_*.parquet"))
    log.info("=" * 60)
    log.info("Done. %d monthly parquets in %s", len(parquets), args.output_dir)
    total_size = sum(p.stat().st_size for p in parquets)
    log.info("Total output size: %.1f MB", total_size / 1e6)


if __name__ == "__main__":
    main()
