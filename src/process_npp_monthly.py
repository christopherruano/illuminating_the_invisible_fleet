#!/usr/bin/env python3
"""
process_npp_monthly.py
========================
Downloads satellite-derived Net Primary Production and aggregates from
native resolution to the project 0.1° grid.

Three sources, selected automatically by date:

  1. ERDDAP (2002–Dec 2023): USF ERDDAP, MODIS-Aqua VGPM monthly composites.
     No credentials. ~149 MB/month NetCDF download.
     Dataset: moda_npp_mo_glob (2160×4320, ~1/12°)

  2. CMEMS (2024+): Copernicus GlobColour PP variable, same product family as
     our CHL pipeline. Requires CMEMS credentials (already configured for CHL/SST).
     Dataset: cmems_obs-oc_glo_bgc-pp_my_l4-multi-4km_P1M (~0.04°)
     Variable: PP (mg C/m²/day)

  3. Oregon State fallback (--source oregonstate): Manual override for HDF4 files.
     Site has SSL issues and stopped updating Sept 2024. Requires pyhdf.
     Not used by default.

Algorithm:
  1. Download NetCDF for one month (ERDDAP or CMEMS)
  2. Extract 2D NPP array + lat/lon coords
  3. Map pixel centers to integer grid: i_lat = floor((lat+90)*10), i_lon = floor((lon+180)*10)
  4. Flatten valid (non-NaN, positive) pixels, linearize cell index
  5. np.bincount for sum and count → mean = sum / count
  6. Output only cells with count > 0 (three-state data model)

Output: npp_monthly_grid/npp_cell_month_YYYYMM.parquet
  Columns: cell_id, cell_ll_lat, cell_ll_lon, year, month, month_start,
           i_lat, i_lon, npp_mean, npp_pixel_count, npp_observed_flag

Usage:
    python3 src/process_npp_monthly.py --months 201701 201702
    python3 src/process_npp_monthly.py --start-month 201701 --end-month 202512
    python3 src/process_npp_monthly.py --skip-existing --cleanup
    python3 src/process_npp_monthly.py --skip-download --months 201701
    python3 src/process_npp_monthly.py --source erddap --months 202301  # force ERDDAP
    python3 src/process_npp_monthly.py --dry-run
"""

import argparse
import calendar
import gzip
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
    sys.exit("xarray is required. Install with: pip3 install xarray netcdf4")

try:
    import requests
except ImportError:
    sys.exit("requests is required. Install with: pip3 install requests")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ERDDAP_CACHE_DIR = PROJECT_ROOT / "erddap_cache" / "npp"
CMEMS_CACHE_DIR = PROJECT_ROOT / "cmems_cache" / "npp"
OUTPUT_DIR = PROJECT_ROOT / "npp_monthly_grid"

# ERDDAP: monthly MODIS-Aqua VGPM, 2002-07 through 2023-12
ERDDAP_BASE = "https://erddap.marine.usf.edu/erddap/griddap/moda_npp_mo_glob"
ERDDAP_END_YEAR_MONTH = (2023, 12)

# CMEMS GlobColour PP: same product family as CHL, through present
CMEMS_DATASET_MY = "cmems_obs-oc_glo_bgc-pp_my_l4-multi-4km_P1M"
CMEMS_DATASET_NRT = "cmems_obs-oc_glo_bgc-pp_nrt_l4-multi-4km_P1M"
CMEMS_MY_END_YEAR_MONTH = (2025, 12)  # MY reprocessed covers through 2025
CMEMS_VARIABLE = "PP"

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


def choose_source(year: int, month: int, force_source: str | None = None) -> str:
    """
    Select data source for a given month.
    Default: ERDDAP through Dec 2023, CMEMS for Jan 2024+.
    Can be overridden with --source.
    """
    if force_source:
        return force_source
    if (year, month) <= ERDDAP_END_YEAR_MONTH:
        return "erddap"
    return "cmems"


def choose_cmems_dataset(year: int, month: int) -> str:
    """Select CMEMS MY or NRT dataset."""
    if (year, month) <= CMEMS_MY_END_YEAR_MONTH:
        return CMEMS_DATASET_MY
    return CMEMS_DATASET_NRT


# ---------------------------------------------------------------------------
# Download: ERDDAP
# ---------------------------------------------------------------------------

def download_erddap(year: int, month: int, cache_dir: Path) -> Path:
    """
    Download one month's NPP NetCDF from ERDDAP.
    Returns path to cached NetCDF file.
    """
    cache_path = cache_dir / f"npp_erddap_{year}{month:02d}.nc"
    if cache_path.exists():
        log.info("  Using cached: %s (%.1f MB)",
                 cache_path.name, cache_path.stat().st_size / 1e6)
        return cache_path

    last_day = calendar.monthrange(year, month)[1]
    time_start = f"{year}-{month:02d}-01T00:00:00Z"
    time_end = f"{year}-{month:02d}-{last_day}T23:59:59Z"

    url = (
        f"{ERDDAP_BASE}.nc?"
        f"npp[({time_start}):1:({time_end})]"
        f"[(-89.958):1:(89.958)]"
        f"[(-179.958):1:(179.958)]"
    )

    log.info("  Downloading NPP %d-%02d from ERDDAP ...", year, month)
    t0 = time.time()

    resp = requests.get(url, timeout=300)
    if resp.status_code != 200:
        raise RuntimeError(
            f"ERDDAP download failed (HTTP {resp.status_code}): {resp.text[:200]}"
        )

    cache_path.write_bytes(resp.content)
    elapsed = time.time() - t0
    log.info("  Downloaded %.1f MB in %.1f s",
             cache_path.stat().st_size / 1e6, elapsed)
    return cache_path


# ---------------------------------------------------------------------------
# Download: CMEMS (same pattern as process_chl_monthly.py)
# ---------------------------------------------------------------------------

def download_cmems(year: int, month: int, cache_dir: Path) -> Path:
    """
    Download one month's PP NetCDF from CMEMS GlobColour.
    Returns path to cached NetCDF file.
    """
    try:
        import copernicusmarine
    except ImportError:
        sys.exit("copernicusmarine is required for 2024+ NPP. "
                 "Install with: pip3 install copernicusmarine")

    cache_path = cache_dir / f"npp_cmems_{year}{month:02d}.nc"
    if cache_path.exists():
        log.info("  Using cached: %s (%.1f MB)",
                 cache_path.name, cache_path.stat().st_size / 1e6)
        return cache_path

    dataset_id = choose_cmems_dataset(year, month)
    last_day = calendar.monthrange(year, month)[1]

    log.info("  Downloading PP %d-%02d from CMEMS (%s) ...", year, month, dataset_id)
    t0 = time.time()

    copernicusmarine.subset(
        dataset_id=dataset_id,
        variables=[CMEMS_VARIABLE],
        minimum_longitude=-179.98,
        maximum_longitude=179.98,
        minimum_latitude=-89.98,
        maximum_latitude=89.98,
        minimum_depth=0,
        maximum_depth=0,
        start_datetime=f"{year}-{month:02d}-01T00:00:00",
        end_datetime=f"{year}-{month:02d}-{last_day}T23:59:59",
        output_directory=str(cache_dir),
        output_filename=cache_path.name,
        overwrite=True,
    )

    if not cache_path.exists():
        raise FileNotFoundError(
            f"CMEMS download did not produce expected file: {cache_path}")

    elapsed = time.time() - t0
    log.info("  Downloaded %.1f MB in %.1f s",
             cache_path.stat().st_size / 1e6, elapsed)
    return cache_path


# ---------------------------------------------------------------------------
# Read NPP arrays
# ---------------------------------------------------------------------------

def read_netcdf(nc_path: Path, source: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read NPP/PP from NetCDF (works for both ERDDAP and CMEMS).
    Returns (npp_2d, lat_1d, lon_1d).
    """
    ds = xr.open_dataset(nc_path)

    # Variable name differs by source
    var_name = None
    for candidate in ["npp", "PP", "pp", "NPP"]:
        if candidate in ds:
            var_name = candidate
            break
    if var_name is None:
        varnames = list(ds.data_vars)
        if len(varnames) == 1:
            var_name = varnames[0]
        else:
            raise KeyError(
                f"Cannot find NPP/PP variable in {nc_path}. Available: {varnames}"
            )

    npp = ds[var_name]
    if "time" in npp.dims:
        npp = npp.isel(time=0)
    if "depth" in npp.dims:
        npp = npp.isel(depth=0)

    npp_values = npp.values  # 2D: (lat, lon)

    lat_name = "latitude" if "latitude" in npp.coords else "lat"
    lon_name = "longitude" if "longitude" in npp.coords else "lon"
    lat_coords = npp.coords[lat_name].values
    lon_coords = npp.coords[lon_name].values

    ds.close()

    log.info("    Source: %s, variable: %s, grid: %d x %d",
             source, var_name, npp_values.shape[0], npp_values.shape[1])
    return npp_values, lat_coords, lon_coords


# ---------------------------------------------------------------------------
# Aggregate to 0.1° grid
# ---------------------------------------------------------------------------

def aggregate_to_grid(
    npp_values: np.ndarray,
    lat_coords: np.ndarray,
    lon_coords: np.ndarray,
    year: int,
    month: int,
) -> pd.DataFrame:
    """
    Aggregate NPP array to 0.1° grid via np.bincount.
    Returns DataFrame with one row per observed cell.
    """
    t0 = time.time()

    n_lat_px, n_lon_px = npp_values.shape

    # Build 2D arrays of lat/lon for every pixel
    lon_2d, lat_2d = np.meshgrid(lon_coords, lat_coords)

    # Map pixel centers to integer grid keys
    i_lat = np.floor((lat_2d + 90.0) * 10.0).astype(np.int32)
    i_lon = np.floor((lon_2d + 180.0) * 10.0).astype(np.int32)

    # Flatten and filter to valid (non-NaN, positive, in-bounds) pixels
    flat_npp = npp_values.ravel()
    flat_i_lat = i_lat.ravel()
    flat_i_lon = i_lon.ravel()

    # NPP must be finite and non-negative (mg C/m²/day)
    valid = (
        np.isfinite(flat_npp)
        & (flat_npp >= 0)
        & (flat_i_lat >= 0) & (flat_i_lat < N_LAT)
        & (flat_i_lon >= 0) & (flat_i_lon < N_LON)
    )

    flat_npp = flat_npp[valid]
    flat_i_lat = flat_i_lat[valid]
    flat_i_lon = flat_i_lon[valid]

    log.info("    Valid pixels: %s / %s (%.1f%%)",
             f"{len(flat_npp):,}", f"{n_lat_px * n_lon_px:,}",
             100 * len(flat_npp) / (n_lat_px * n_lon_px))

    # Linearize cell index
    cell_idx = flat_i_lat * N_LON + flat_i_lon

    # Aggregate: sum and count per cell
    cell_sum = np.bincount(cell_idx, weights=flat_npp.astype(np.float64), minlength=N_CELLS)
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
        "npp_mean": out_mean,
        "npp_pixel_count": out_count,
        "npp_observed_flag": True,
    })

    elapsed = time.time() - t0
    log.info("    %s cells with NPP data (%.1f s)", f"{len(df):,}", elapsed)

    # QA: sanity check value range (mg C/m²/day)
    npp_min, npp_max = df["npp_mean"].min(), df["npp_mean"].max()
    npp_median = df["npp_mean"].median()
    log.info("    NPP range: [%.1f, %.1f], median: %.1f mg C/m²/day",
             npp_min, npp_max, npp_median)
    if npp_max > 5000:
        log.warning("    NPP max (%.1f) exceeds 5000 — check for outliers", npp_max)

    return df


# ---------------------------------------------------------------------------
# Process one month
# ---------------------------------------------------------------------------

def process_month(
    year: int,
    month: int,
    output_dir: Path,
    force_source: str | None = None,
    skip_download: bool = False,
    cleanup: bool = False,
    dry_run: bool = False,
) -> Path | None:
    """Download, aggregate, and save one month of NPP data."""
    label = f"{year}-{month:02d}"
    out_path = output_dir / f"npp_cell_month_{year}{month:02d}.parquet"

    source = choose_source(year, month, force_source)

    if dry_run:
        log.info("[DRY RUN] %s → %s (source: %s)", label, out_path.name, source)
        return None

    log.info("=" * 60)
    log.info("Processing NPP %s (source: %s) ...", label, source)

    # Choose cache dir and download
    if source == "erddap":
        cache_dir = ERDDAP_CACHE_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"npp_erddap_{year}{month:02d}.nc"
        if skip_download:
            if not cache_path.exists():
                log.warning("  Skipping %s — no cached file and --skip-download set", label)
                return None
        else:
            cache_path = download_erddap(year, month, cache_dir)

    elif source == "cmems":
        cache_dir = CMEMS_CACHE_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"npp_cmems_{year}{month:02d}.nc"
        if skip_download:
            if not cache_path.exists():
                log.warning("  Skipping %s — no cached file and --skip-download set", label)
                return None
        else:
            cache_path = download_cmems(year, month, cache_dir)

    else:
        raise ValueError(f"Unknown source: {source}")

    # Read NPP array (unified NetCDF reader for both ERDDAP and CMEMS)
    log.info("  Reading %s ...", cache_path.name)
    npp_values, lat_coords, lon_coords = read_netcdf(cache_path, source)

    # Aggregate to 0.1° grid
    df = aggregate_to_grid(npp_values, lat_coords, lon_coords, year, month)

    # Save
    df.to_parquet(out_path, index=False, engine="pyarrow")
    log.info("  Saved %s (%s rows, %.1f MB)",
             out_path.name, f"{len(df):,}", out_path.stat().st_size / 1e6)

    # Cleanup cached file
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
        description="Download and aggregate NPP to 0.1° grid parquets"
    )
    parser.add_argument(
        "--months", nargs="+", type=str, default=None,
        help="Process specific months (YYYYMM format, e.g. 201701 201702)",
    )
    parser.add_argument(
        "--start-month", type=str, default="201701",
        help="First month to process (YYYYMM, default: 201701)",
    )
    parser.add_argument(
        "--end-month", type=str, default="202512",
        help="Last month to process (YYYYMM, default: 202512)",
    )
    parser.add_argument(
        "--source", type=str, default=None, choices=["erddap", "cmems"],
        help="Force a specific source (default: auto — ERDDAP through 2023, CMEMS 2024+)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help=f"Output directory for parquets (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip months that already have output parquets",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Process only already-cached files (no downloads)",
    )
    parser.add_argument(
        "--cleanup", action="store_true",
        help="Delete cached NetCDFs after processing",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show plan without executing",
    )
    args = parser.parse_args()

    # Check CMEMS credentials if needed for 2024+ months
    if args.months:
        months = [parse_month_str(m) for m in args.months]
    else:
        start = parse_month_str(args.start_month)
        end = parse_month_str(args.end_month)
        months = month_range(start, end)

    needs_cmems = any(
        choose_source(y, m, args.source) == "cmems" for y, m in months
    )
    if needs_cmems and not args.dry_run and not args.skip_download:
        if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
            log.warning(
                "CMEMS credentials not set. Months after Dec 2023 use CMEMS PP.\n"
                "Set COPERNICUSMARINE_SERVICE_USERNAME and "
                "COPERNICUSMARINE_SERVICE_PASSWORD, or use --source erddap "
                "to restrict to ERDDAP (2002–2023 only)."
            )

    log.info("NPP pipeline: %d months (%d-%02d to %d-%02d)",
             len(months), months[0][0], months[0][1],
             months[-1][0], months[-1][1])

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Process each month
    processed = 0
    skipped = 0
    failed = 0

    for year, month in months:
        out_path = args.output_dir / f"npp_cell_month_{year}{month:02d}.parquet"

        if args.skip_existing and out_path.exists():
            log.info("Skipping %d-%02d (output exists)", year, month)
            skipped += 1
            continue

        try:
            result = process_month(
                year, month,
                output_dir=args.output_dir,
                force_source=args.source,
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
    parquets = sorted(args.output_dir.glob("npp_cell_month_*.parquet"))
    log.info("=" * 60)
    log.info("Done. Processed: %d, skipped: %d, failed: %d", processed, skipped, failed)
    log.info("Total parquets in %s: %d", args.output_dir, len(parquets))
    if parquets:
        total_size = sum(p.stat().st_size for p in parquets)
        log.info("Total output size: %.1f MB", total_size / 1e6)


if __name__ == "__main__":
    main()
