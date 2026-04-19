#!/usr/bin/env python3
"""
split_optical_annual.py
========================
Splits annual Sentinel-2 overpass and footprint CSVs into monthly files.

This avoids scanning 17-20 GB files repeatedly when processing one month at a time.
One pass per annual file → 12 monthly files.

Usage:
    # Split all annual files found in optical/overpass/ and optical/footprints/
    python src/split_optical_annual.py

    # Split only overpass files
    python src/split_optical_annual.py --overpass-only

    # Split only footprint files
    python src/split_optical_annual.py --footprint-only

    # Delete the annual file after splitting
    python src/split_optical_annual.py --cleanup

    # Dry run
    python src/split_optical_annual.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
import time

# WKT geometry strings in footprint files can be very large
csv.field_size_limit(sys.maxsize)
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OVERPASS_DIR = PROJECT_ROOT / "optical" / "overpass"
FOOTPRINT_DIR = PROJECT_ROOT / "optical" / "footprints"

OVERPASS_ANNUAL = re.compile(r"sentinel2_overpass_(\d{4})\.csv")
FOOTPRINT_ANNUAL = re.compile(r"sentinel2_detections_footprints_(\d{4})\.csv")

# Chunk size in bytes for reading (64 MB)
READ_BUFFER = 64 * 1024 * 1024


def split_overpass_annual(path: Path, year: str, cleanup: bool = False) -> list[Path]:
    """Split annual overpass CSV by the 'month' column into monthly files."""
    log.info("Splitting overpass: %s (%.1f GB)", path.name, path.stat().st_size / 1e9)

    # Open output file handles lazily
    out_dir = path.parent
    handles = {}  # YYYYMM → (file_handle, csv_writer)
    header = None
    total_rows = 0
    month_col_idx = None

    with open(path, "r", buffering=READ_BUFFER) as f:
        reader = csv.reader(f)
        header = next(reader)

        # Find month column
        month_col_idx = header.index("month")

        for row in reader:
            total_rows += 1
            # month value is like "2019-08-01" → extract YYYYMM
            month_val = row[month_col_idx]  # "2019-08-01"
            yyyymm = month_val[:4] + month_val[5:7]  # "201908"

            if yyyymm not in handles:
                out_path = out_dir / f"sentinel2_overpass_{yyyymm}.csv"
                fh = open(out_path, "w", newline="", buffering=READ_BUFFER)
                writer = csv.writer(fh)
                writer.writerow(header)
                handles[yyyymm] = (fh, writer, out_path)

            handles[yyyymm][1].writerow(row)

            if total_rows % 50_000_000 == 0:
                log.info("  %s rows processed, %d months so far", f"{total_rows:,}", len(handles))

    # Close all handles
    created = []
    for yyyymm in sorted(handles):
        fh, _, out_path = handles[yyyymm]
        fh.close()
        size_mb = out_path.stat().st_size / 1e6
        created.append(out_path)
        log.info("  %s: %.0f MB", out_path.name, size_mb)

    log.info("Done: %s rows → %d monthly files", f"{total_rows:,}", len(created))

    if cleanup:
        log.info("Deleting annual file: %s (%.1f GB)", path.name, path.stat().st_size / 1e9)
        path.unlink()

    return created


def split_footprint_annual(path: Path, year: str, cleanup: bool = False) -> list[Path]:
    """Split annual footprint CSV by month extracted from image_timestamp."""
    log.info("Splitting footprints: %s (%.1f GB)", path.name, path.stat().st_size / 1e9)

    out_dir = path.parent
    handles = {}
    header = None
    total_rows = 0
    ts_col_idx = None

    with open(path, "r", buffering=READ_BUFFER) as f:
        reader = csv.reader(f)
        header = next(reader)
        ts_col_idx = header.index("image_timestamp")

        for row in reader:
            total_rows += 1
            # timestamp like "2019-01-08 14:58:27.89 UTC" → YYYYMM = "201901"
            ts_val = row[ts_col_idx]
            yyyymm = ts_val[:4] + ts_val[5:7]

            if yyyymm not in handles:
                out_path = out_dir / f"sentinel2_detections_footprints_{yyyymm}.csv"
                fh = open(out_path, "w", newline="", buffering=READ_BUFFER)
                writer = csv.writer(fh)
                writer.writerow(header)
                handles[yyyymm] = (fh, writer, out_path)

            handles[yyyymm][1].writerow(row)

            if total_rows % 5_000_000 == 0:
                log.info("  %s rows processed, %d months so far", f"{total_rows:,}", len(handles))

    created = []
    for yyyymm in sorted(handles):
        fh, _, out_path = handles[yyyymm]
        fh.close()
        size_mb = out_path.stat().st_size / 1e6
        created.append(out_path)
        log.info("  %s: %.0f MB", out_path.name, size_mb)

    log.info("Done: %s rows → %d monthly files", f"{total_rows:,}", len(created))

    if cleanup:
        log.info("Deleting annual file: %s (%.1f GB)", path.name, path.stat().st_size / 1e9)
        path.unlink()

    return created


def main():
    parser = argparse.ArgumentParser(
        description="Split annual Sentinel-2 CSVs into monthly files"
    )
    parser.add_argument("--overpass-only", action="store_true", help="Only split overpass files")
    parser.add_argument("--footprint-only", action="store_true", help="Only split footprint files")
    parser.add_argument("--cleanup", action="store_true", help="Delete annual files after splitting")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be split")
    args = parser.parse_args()

    do_overpass = not args.footprint_only
    do_footprint = not args.overpass_only

    # Find annual overpass files
    overpass_annuals = []
    if do_overpass and OVERPASS_DIR.exists():
        for f in sorted(OVERPASS_DIR.iterdir()):
            m = OVERPASS_ANNUAL.match(f.name)
            if m:
                overpass_annuals.append((f, m.group(1)))

    # Find annual footprint files
    footprint_annuals = []
    if do_footprint and FOOTPRINT_DIR.exists():
        for f in sorted(FOOTPRINT_DIR.iterdir()):
            m = FOOTPRINT_ANNUAL.match(f.name)
            if m:
                footprint_annuals.append((f, m.group(1)))

    if not overpass_annuals and not footprint_annuals:
        log.warning("No annual files found to split")
        return

    if args.dry_run:
        for path, year in overpass_annuals:
            log.info("[DRY RUN] Would split overpass: %s (%.1f GB)", path.name, path.stat().st_size / 1e9)
        for path, year in footprint_annuals:
            log.info("[DRY RUN] Would split footprints: %s (%.1f GB)", path.name, path.stat().st_size / 1e9)
        return

    t0 = time.time()

    for path, year in overpass_annuals:
        split_overpass_annual(path, year, args.cleanup)

    for path, year in footprint_annuals:
        split_footprint_annual(path, year, args.cleanup)

    log.info("All done in %.0f seconds", time.time() - t0)


if __name__ == "__main__":
    main()
