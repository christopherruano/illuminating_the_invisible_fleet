#!/usr/bin/env python3
"""
process_sst_monthly.py
========================
Downloads CMEMS OSTIA L4 daily SST data, computes monthly means, and
aggregates from native 0.05° to the project 0.1° grid.

Source datasets:
  - REP: METOFFICE-GLO-SST-L4-REP-OBS-SST     (through Dec 2023)
  - NRT: METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2  (Jan 2024+)

Variable: analysed_sst (Kelvin), native 0.05°, daily.

Processing:
  1. Lazy-load daily data for one month via copernicusmarine.open_dataset()
  2. Compute monthly mean in memory (time.mean)
  3. Aggregate ~4 source pixels per 0.1° cell via np.bincount
  4. Convert Kelvin → Celsius
  5. Cache the monthly-mean NetCDF to avoid re-downloading

Output: sst_monthly_grid/sst_cell_month_YYYYMM.parquet
  Columns: cell_id, cell_ll_lat, cell_ll_lon, year, month, month_start,
           i_lat, i_lon, sst_mean, sst_pixel_count, sst_observed_flag

Credentials: COPERNICUSMARINE_SERVICE_USERNAME / COPERNICUSMARINE_SERVICE_PASSWORD

Usage:
    python3 src/process_sst_monthly.py --months 201701 201702
    python3 src/process_sst_monthly.py --start-month 201701 --end-month 202512
    python3 src/process_sst_monthly.py --skip-existing --cleanup
    python3 src/process_sst_monthly.py --download-daily --months 202301
    python3 src/process_sst_monthly.py --dry-run
"""

import argparse
import calendar
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import xarray as xr
except ImportError:
    sys.exit("xarray is required. Install with: pip3 install xarray netcdf4 dask")

try:
    import copernicusmarine
except ImportError:
    sys.exit("copernicusmarine is required. Install with: pip3 install copernicusmarine")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cmems_cache" / "sst"
OUTPUT_DIR = PROJECT_ROOT / "sst_monthly_grid"

# CMEMS dataset IDs (from copernicusmarine.describe — no version suffix)
DATASET_REP = "METOFFICE-GLO-SST-L4-REP-OBS-SST"
DATASET_NRT = "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2"

# REP covers through Dec 2023; NRT from Jan 2024 onward
REP_END_YEAR_MONTH = (2023, 12)

VARIABLE = "analysed_sst"

# Kelvin to Celsius offset
KELVIN_OFFSET = 273.15

# Target grid: 0.1° cells, integer keys
N_LAT = 1800
N_LON = 3600
N_CELLS = N_LAT * N_LON

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Month utilities
# ---------------------------------------------------------------------------

def parse_month_str(s: str) -> tuple[int, int]:
    """Parse 'YYYYMM' string to (year, month)."""
    if len(s) != 6 or not s.isdigit():
        raise ValueError(f"Expected YYYYMM format, got: {s}")
    year, month = int(s[:4]), int(s[4:])
    if month < 1 or month > 12:
        raise ValueError(f"Invalid month: {month}")
    return year, month


def month_range(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    """Generate list of (year, month) tuples from start to end inclusive."""
    months = []
    y, m = start
    while (y, m) <= end:
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def choose_dataset(year: int, month: int) -> str:
    """Select REP or NRT dataset based on temporal coverage."""
    if (year, month) <= REP_END_YEAR_MONTH:
        return DATASET_REP
    return DATASET_NRT


# ---------------------------------------------------------------------------
# Download and compute monthly mean
# ---------------------------------------------------------------------------

def download_monthly_mean_lazy(year: int, month: int, cache_dir: Path) -> Path:
    """
    Lazy-load daily SST for one month via open_dataset, compute monthly mean,
    and save to cache as NetCDF. This avoids downloading all daily files to disk.

    Returns path to cached monthly-mean NetCDF.
    """
    cache_path = cache_dir / f"sst_monthly_mean_{year}{month:02d}.nc"
    if cache_path.exists():
        log.info("  Using cached monthly mean: %s (%.1f MB)",
                 cache_path.name, cache_path.stat().st_size / 1e6)
        return cache_path

    dataset_id = choose_dataset(year, month)
    last_day = calendar.monthrange(year, month)[1]

    log.info("  Lazy-loading daily SST %d-%02d from %s ...", year, month, dataset_id)
    t0 = time.time()

    ds = copernicusmarine.open_dataset(
        dataset_id=dataset_id,
        variables=[VARIABLE],
        minimum_longitude=-179.98,
        maximum_longitude=179.98,
        minimum_latitude=-89.98,
        maximum_latitude=89.98,
        start_datetime=f"{year}-{month:02d}-01T00:00:00",
        end_datetime=f"{year}-{month:02d}-{last_day}T23:59:59",
    )

    log.info("  Computing monthly mean over %d days ...", len(ds.time))
    monthly_mean = ds[VARIABLE].mean(dim="time").compute()

    # Save to cache
    monthly_mean.to_netcdf(cache_path)
    ds.close()

    elapsed = time.time() - t0
    log.info("  Monthly mean computed and cached: %.1f MB (%.1f s)",
             cache_path.stat().st_size / 1e6, elapsed)
    return cache_path


def download_monthly_mean_daily(year: int, month: int, cache_dir: Path) -> Path:
    """
    Fallback: download the full month's daily data as a single file via get(),
    then compute monthly mean. Use for unreliable connections where lazy loading
    via open_dataset() times out.

    Returns path to cached monthly-mean NetCDF.
    """
    cache_path = cache_dir / f"sst_monthly_mean_{year}{month:02d}.nc"
    if cache_path.exists():
        log.info("  Using cached monthly mean: %s (%.1f MB)",
                 cache_path.name, cache_path.stat().st_size / 1e6)
        return cache_path

    dataset_id = choose_dataset(year, month)
    last_day = calendar.monthrange(year, month)[1]
    daily_path = cache_dir / f"sst_daily_{year}{month:02d}.nc"

    if not daily_path.exists():
        log.info("  Downloading daily SST %d-%02d from %s ...", year, month, dataset_id)
        t0 = time.time()

        copernicusmarine.subset(
            dataset_id=dataset_id,
            variables=[VARIABLE],
            minimum_longitude=-179.98,
            maximum_longitude=179.98,
            minimum_latitude=-89.98,
            maximum_latitude=89.98,
            start_datetime=f"{year}-{month:02d}-01T00:00:00",
            end_datetime=f"{year}-{month:02d}-{last_day}T23:59:59",
            output_directory=str(cache_dir),
            output_filename=daily_path.name,
            overwrite=True,
        )

        if not daily_path.exists():
            raise FileNotFoundError(
                f"Download did not produce expected file: {daily_path}")

        elapsed = time.time() - t0
        log.info("  Downloaded %.1f MB in %.1f s",
                 daily_path.stat().st_size / 1e6, elapsed)
    else:
        log.info("  Using cached daily file: %s (%.1f MB)",
                 daily_path.name, daily_path.stat().st_size / 1e6)

    # Compute monthly mean from daily file
    log.info("  Computing monthly mean from daily file ...")
    ds = xr.open_dataset(daily_path)
    monthly_mean = ds[VARIABLE].mean(dim="time").compute()
    monthly_mean.to_netcdf(cache_path)
    ds.close()

    # Remove the large daily file now that we have the mean
    daily_path.unlink()
    log.info("  Deleted daily cache (kept monthly mean)")

    return cache_path


# ---------------------------------------------------------------------------
# Aggregate to 0.1° grid
# ---------------------------------------------------------------------------

def aggregate_netcdf(nc_path: Path, year: int, month: int) -> pd.DataFrame:
    """
    Read monthly-mean SST NetCDF and aggregate to 0.1° grid via np.bincount.
    Converts from Kelvin to Celsius.
    Returns DataFrame with one row per observed cell.
    """
    log.info("  Aggregating %s ...", nc_path.name)
    t0 = time.time()

    ds = xr.open_dataset(nc_path)

    # The cached file may be a DataArray saved as dataset, or have time dim
    if VARIABLE in ds:
        sst = ds[VARIABLE]
    else:
        # If saved as a lone DataArray, it becomes __xarray_dataarray_variable__
        varnames = list(ds.data_vars)
        if len(varnames) == 1:
            sst = ds[varnames[0]]
        else:
            raise KeyError(f"Cannot find SST variable in {nc_path}. "
                           f"Available: {varnames}")

    if "time" in sst.dims:
        sst = sst.isel(time=0)

    sst_values = sst.values  # 2D: (lat, lon), in Kelvin

    # Resolve lat/lon coordinate names
    lat_name = "latitude" if "latitude" in sst.coords else "lat"
    lon_name = "longitude" if "longitude" in sst.coords else "lon"
    lat_coords = sst.coords[lat_name].values
    lon_coords = sst.coords[lon_name].values

    ds.close()

    n_lat_px, n_lon_px = sst_values.shape
    log.info("    Source grid: %d × %d pixels", n_lat_px, n_lon_px)

    # Convert Kelvin → Celsius
    sst_celsius = sst_values - KELVIN_OFFSET

    # Build 2D arrays of lat/lon for every pixel
    lon_2d, lat_2d = np.meshgrid(lon_coords, lat_coords)

    # Map pixel centers to integer grid keys
    i_lat = np.floor((lat_2d + 90.0) * 10.0).astype(np.int32)
    i_lon = np.floor((lon_2d + 180.0) * 10.0).astype(np.int32)

    # Flatten and filter to valid (non-NaN, in-bounds) pixels
    flat_sst = sst_celsius.ravel()
    flat_i_lat = i_lat.ravel()
    flat_i_lon = i_lon.ravel()

    valid = (
        np.isfinite(flat_sst)
        & (flat_i_lat >= 0) & (flat_i_lat < N_LAT)
        & (flat_i_lon >= 0) & (flat_i_lon < N_LON)
    )

    flat_sst = flat_sst[valid]
    flat_i_lat = flat_i_lat[valid]
    flat_i_lon = flat_i_lon[valid]

    log.info("    Valid pixels: %s / %s (%.1f%%)",
             f"{len(flat_sst):,}", f"{n_lat_px * n_lon_px:,}",
             100 * len(flat_sst) / (n_lat_px * n_lon_px))

    # Linearize cell index
    cell_idx = flat_i_lat * N_LON + flat_i_lon

    # Aggregate: sum and count per cell
    cell_sum = np.bincount(cell_idx, weights=flat_sst.astype(np.float64), minlength=N_CELLS)
    cell_count = np.bincount(cell_idx, minlength=N_CELLS)

    # Keep only cells with observations
    has_data = cell_count > 0
    cell_indices = np.where(has_data)[0]

    out_i_lat = (cell_indices // N_LON).astype(np.int32)
    out_i_lon = (cell_indices % N_LON).astype(np.int32)
    out_mean = (cell_sum[cell_indices] / cell_count[cell_indices]).astype(np.float32)
    out_count = cell_count[cell_indices].astype(np.int16)

    cell_ll_lat = np.round(out_i_lat / 10.0 - 90.0, 1)
    cell_ll_lon = np.round(out_i_lon / 10.0 - 180.0, 1)

    df = pd.DataFrame({
        "cell_id": pd.array(
            [f"{la:.1f}|{lo:.1f}" for la, lo in zip(cell_ll_lat, cell_ll_lon)],
            dtype="string",
        ),
        "cell_ll_lat": cell_ll_lat,
        "cell_ll_lon": cell_ll_lon,
        "year": np.int16(year),
        "month": np.int8(month),
        "month_start": pd.Timestamp(year, month, 1),
        "i_lat": out_i_lat,
        "i_lon": out_i_lon,
        "sst_mean": out_mean,
        "sst_pixel_count": out_count,
        "sst_observed_flag": True,
    })

    elapsed = time.time() - t0
    log.info("    %s cells with SST data (%.1f s)", f"{len(df):,}", elapsed)

    # QA: sanity check value range (Celsius)
    sst_min, sst_max = df["sst_mean"].min(), df["sst_mean"].max()
    log.info("    SST range: [%.1f, %.1f] °C", sst_min, sst_max)
    if sst_min < -5:
        log.warning("    SST min (%.1f°C) below -5°C — check for anomalies", sst_min)
    if sst_max > 40:
        log.warning("    SST max (%.1f°C) above 40°C — check for anomalies", sst_max)

    return df


# ---------------------------------------------------------------------------
# Process one month
# ---------------------------------------------------------------------------

def process_month(
    year: int,
    month: int,
    cache_dir: Path,
    output_dir: Path,
    download_daily: bool = False,
    skip_download: bool = False,
    cleanup: bool = False,
    dry_run: bool = False,
) -> Path | None:
    """Download, aggregate, and save one month of SST data."""
    label = f"{year}-{month:02d}"
    out_path = output_dir / f"sst_cell_month_{year}{month:02d}.parquet"

    if dry_run:
        dataset = choose_dataset(year, month)
        log.info("[DRY RUN] %s → %s (dataset: %s)", label, out_path.name, dataset)
        return None

    log.info("=" * 60)
    log.info("Processing SST %s ...", label)

    # Download / compute monthly mean (or use cache)
    cache_path = cache_dir / f"sst_monthly_mean_{year}{month:02d}.nc"
    if skip_download:
        if not cache_path.exists():
            log.warning("  Skipping %s — no cached NetCDF and --skip-download set", label)
            return None
    else:
        if download_daily:
            cache_path = download_monthly_mean_daily(year, month, cache_dir)
        else:
            cache_path = download_monthly_mean_lazy(year, month, cache_dir)

    # Aggregate
    df = aggregate_netcdf(cache_path, year, month)

    # Save
    df.to_parquet(out_path, index=False, engine="pyarrow")
    log.info("  Saved %s (%s rows, %.1f MB)",
             out_path.name, f"{len(df):,}", out_path.stat().st_size / 1e6)

    # Cleanup cached NetCDF
    if cleanup and cache_path.exists():
        size_mb = cache_path.stat().st_size / 1e6
        cache_path.unlink()
        log.info("  Deleted cache: %s (%.1f MB)", cache_path.name, size_mb)

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Download and aggregate CMEMS SST to 0.1° grid parquets"
    )
    parser.add_argument(
        "--months", nargs="+", type=str, default=None,
        help="Process specific months (YYYYMM format, e.g. 201701 201702)",
    )
    parser.add_argument(
        "--start-month", type=str, default="201501",
        help="First month to process (YYYYMM, default: 201501)",
    )
    parser.add_argument(
        "--end-month", type=str, default="202512",
        help="Last month to process (YYYYMM, default: 202512)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help=f"Output directory for parquets (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=CACHE_DIR,
        help=f"Cache directory for NetCDFs (default: {CACHE_DIR})",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip months that already have output parquets",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Process only already-cached NetCDFs (no downloads)",
    )
    parser.add_argument(
        "--cleanup", action="store_true",
        help="Delete cached NetCDFs after processing",
    )
    parser.add_argument(
        "--download-daily", action="store_true",
        help="Download daily files instead of lazy xarray (for unreliable connections)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show plan without executing",
    )
    args = parser.parse_args()

    # Check credentials (unless dry-run or skip-download)
    if not args.dry_run and not args.skip_download:
        if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
            sys.exit(
                "COPERNICUSMARINE_SERVICE_USERNAME not set.\n"
                "Set env vars COPERNICUSMARINE_SERVICE_USERNAME and "
                "COPERNICUSMARINE_SERVICE_PASSWORD for CMEMS access."
            )

    # Determine months to process
    if args.months:
        months = [parse_month_str(m) for m in args.months]
    else:
        start = parse_month_str(args.start_month)
        end = parse_month_str(args.end_month)
        months = month_range(start, end)

    log.info("SST pipeline: %d months (%d-%02d to %d-%02d)",
             len(months), months[0][0], months[0][1],
             months[-1][0], months[-1][1])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    # Process each month
    processed = 0
    skipped = 0
    failed = 0

    for year, month in months:
        out_path = args.output_dir / f"sst_cell_month_{year}{month:02d}.parquet"

        if args.skip_existing and out_path.exists():
            log.info("Skipping %d-%02d (output exists)", year, month)
            skipped += 1
            continue

        try:
            result = process_month(
                year, month,
                cache_dir=args.cache_dir,
                output_dir=args.output_dir,
                download_daily=args.download_daily,
                skip_download=args.skip_download,
                cleanup=args.cleanup,
                dry_run=args.dry_run,
            )
            if result is not None:
                processed += 1
        except Exception as e:
            log.error("FAILED %d-%02d: %s", year, month, e)
            failed += 1

    # Summary
    parquets = sorted(args.output_dir.glob("sst_cell_month_*.parquet"))
    log.info("=" * 60)
    log.info("Done. Processed: %d, skipped: %d, failed: %d", processed, skipped, failed)
    log.info("Total parquets in %s: %d", args.output_dir, len(parquets))
    if parquets:
        total_size = sum(p.stat().st_size for p in parquets)
        log.info("Total output size: %.1f MB", total_size / 1e6)


if __name__ == "__main__":
    main()
