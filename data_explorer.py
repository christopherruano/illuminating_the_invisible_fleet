#!/usr/bin/env python3
"""
VIIRS VBD Data Explorer and Organizer

1. Scans source for VBD files: VBD_npp_d{YYYYMMDD}_{region}_noaa_ops_v{version}
2. Excludes .kmz only; includes .csv and .gz
3. Moves to viirs_data/{region}/YYYY/
4. Combines with existing viirs_data for missingness report
5. Updates .gitignore

Usage:
    python data_explorer.py --source vbd_csvs --region global-saa
    python data_explorer.py --source vbd_csvs --dry-run
    python data_explorer.py --scan-only --source vbd_csvs
"""

import argparse
import datetime as dt
import os
import re
import shutil
from pathlib import Path
from typing import List, Set, Tuple, Optional

# Date range matching AIS data
AIS_START_DATE = dt.date(2012, 1, 1)
AIS_END_DATE = dt.date(2024, 12, 31)

# File pattern for VBD files
# Example: VBD_npp_d20251031_global_noaa_ops_v23.csv
# Example: VBD_npp_d20160701_global-saa_noaa_ops_v23.csv.gz
VBD_PATTERN = re.compile(r"VBD_npp_d(\d{8})_([\w-]+)_noaa_ops_v(\d+)")

# Extensions to exclude (only .kmz; .csv and .gz are included when --include-csv)
EXCLUDED_EXTENSIONS = {".kmz"}


def parse_vbd_filename(filename: str) -> Optional[Tuple[dt.date, str, str]]:
    """
    Parse a VBD filename to extract date, region, and version.
    
    Args:
        filename: The filename to parse
        
    Returns:
        Tuple of (date, region, version) or None if no match
    """
    match = VBD_PATTERN.search(filename)
    if not match:
        return None
    
    date_str, region, version = match.groups()
    try:
        date = dt.datetime.strptime(date_str, "%Y%m%d").date()
        return date, region, version
    except ValueError:
        return None


def find_vbd_files(
    source_dir: Path,
    exclude_csv: bool = False,
) -> List[Tuple[Path, dt.date, str, str]]:
    """
    Find all VBD files in a directory.
    
    Args:
        source_dir: Directory to scan
        exclude_csv: If True, exclude .csv files (default: False, include .csv and .gz)
        
    Returns:
        List of (path, date, region, version) tuples
    """
    files = []
    
    for item in source_dir.rglob("*"):
        if not item.is_file():
            continue
            
        suffix = item.suffix.lower()
        if suffix in EXCLUDED_EXTENSIONS:
            continue
        if exclude_csv and suffix == ".csv":
            continue
            
        parsed = parse_vbd_filename(item.name)
        if parsed:
            date, region, version = parsed
            files.append((item, date, region, version))
    
    return sorted(files, key=lambda x: x[1])


def find_missing_dates(
    found_dates: Set[dt.date],
    start_date: dt.date = AIS_START_DATE,
    end_date: dt.date = AIS_END_DATE,
) -> List[dt.date]:
    """
    Find dates in range that are missing from the found set.
    """
    all_dates = set()
    current = start_date
    while current <= end_date:
        all_dates.add(current)
        current += dt.timedelta(days=1)
    
    missing = sorted(all_dates - found_dates)
    return missing


def group_missing_dates(missing: List[dt.date]) -> List[Tuple[dt.date, dt.date]]:
    """
    Group consecutive missing dates into ranges.
    """
    if not missing:
        return []
    
    ranges = []
    start = missing[0]
    prev = missing[0]
    
    for date in missing[1:]:
        if (date - prev).days > 1:
            ranges.append((start, prev))
            start = date
        prev = date
    
    ranges.append((start, prev))
    return ranges


def scan_existing_viirs_data(viirs_data_dir: Path) -> Set[dt.date]:
    """Scan viirs_data directory for existing files and return union of all dates."""
    dates = set()
    for path in viirs_data_dir.rglob("VBD_npp_*"):
        if path.is_file():
            parsed = parse_vbd_filename(path.name)
            if parsed:
                dates.add(parsed[0])
    return dates


def generate_report(
    found_files: List[Tuple[Path, dt.date, str, str]],
    missing_dates: List[dt.date],
    output_path: Optional[Path] = None,
    combined_dates: Optional[Set[dt.date]] = None,
) -> str:
    """
    Generate a report of found and missing files.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("VIIRS VBD Data Explorer Report")
    lines.append(f"Generated: {dt.datetime.now().isoformat()}")
    lines.append("=" * 60)
    lines.append("")
    
    found_dates = {f[1] for f in found_files}
    total_days = (AIS_END_DATE - AIS_START_DATE).days + 1
    
    # Use combined dates for coverage when merging with existing viirs_data
    coverage_dates = combined_dates if combined_dates is not None else found_dates
    
    lines.append("SUMMARY")
    lines.append("-" * 40)
    lines.append(f"AIS data range: {AIS_START_DATE} to {AIS_END_DATE}")
    lines.append(f"Total days in range: {total_days:,}")
    lines.append(f"Files found (this run): {len(found_files):,}")
    lines.append(f"Unique dates (this run): {len(found_dates):,}")
    if combined_dates is not None:
        lines.append(f"Combined unique dates (with existing viirs_data): {len(combined_dates):,}")
    lines.append(f"Missing dates: {len(missing_dates):,}")
    lines.append(f"Coverage: {len(coverage_dates) / total_days * 100:.1f}%")
    lines.append("")
    
    # Date range of found files
    if found_files:
        min_date = min(f[1] for f in found_files)
        max_date = max(f[1] for f in found_files)
        lines.append(f"Found data range: {min_date} to {max_date}")
        
        # Regions found
        regions = set(f[2] for f in found_files)
        lines.append(f"Regions: {', '.join(sorted(regions))}")
        
        # Versions found
        versions = set(f[3] for f in found_files)
        lines.append(f"Versions: {', '.join(sorted(versions))}")
    lines.append("")
    
    # Missing dates summary
    if missing_dates:
        lines.append("MISSING DATES")
        lines.append("-" * 40)
        
        ranges = group_missing_dates(missing_dates)
        lines.append(f"Missing date ranges: {len(ranges)}")
        lines.append("")
        
        # Show first 20 ranges
        for i, (start, end) in enumerate(ranges[:20]):
            days = (end - start).days + 1
            if start == end:
                lines.append(f"  {start} (1 day)")
            else:
                lines.append(f"  {start} to {end} ({days} days)")
        
        if len(ranges) > 20:
            lines.append(f"  ... and {len(ranges) - 20} more ranges")
    else:
        lines.append("No missing dates - complete coverage!")
    
    lines.append("")
    lines.append("=" * 60)
    
    report = "\n".join(lines)
    
    if output_path:
        output_path.write_text(report)
        print(f"Report saved to: {output_path}")
    
    return report


def move_files(
    files: List[Tuple[Path, dt.date, str, str]],
    dest_dir: Path,
    dry_run: bool = False,
) -> int:
    """
    Move files to destination directory with organized structure.
    
    Structure: dest_dir/{region}/YYYY/VBD_npp_dYYYYMMDD_region_noaa_ops_vVV.ext
    e.g. viirs_data/global-saa/2016/VBD_npp_d20160701_global-saa_noaa_ops_v23.csv.gz
    """
    moved = 0
    
    for src_path, date, region, version in files:
        region_dir = dest_dir / region / str(date.year)
        region_dir.mkdir(parents=True, exist_ok=True)
        dest_path = region_dir / src_path.name
        
        if dry_run:
            print(f"[DRY RUN] Would move: {src_path} -> {dest_path}")
        else:
            if src_path.resolve() != dest_path.resolve():
                shutil.move(str(src_path), str(dest_path))
                print(f"Moved: {src_path.name} -> {dest_path.relative_to(dest_dir)}")
                moved += 1
    
    return moved


def update_gitignore(repo_root: Path, folder_name: str) -> bool:
    """
    Add folder to .gitignore if not already present.
    """
    gitignore_path = repo_root / ".gitignore"
    
    if gitignore_path.exists():
        content = gitignore_path.read_text()
        if folder_name in content or f"{folder_name}/" in content:
            print(f"{folder_name} already in .gitignore")
            return False
        
        # Add to gitignore
        with open(gitignore_path, "a") as f:
            f.write(f"\n# VIIRS boat detection data\n{folder_name}/\n")
        print(f"Added {folder_name}/ to .gitignore")
        return True
    else:
        gitignore_path.write_text(f"# VIIRS boat detection data\n{folder_name}/\n")
        print(f"Created .gitignore with {folder_name}/")
        return True


def main():
    parser = argparse.ArgumentParser(
        description="Explore and organize VIIRS VBD data files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("vbd_csvs"),
        help="Source directory to scan (default: vbd_csvs)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("viirs_data"),
        help="Destination folder (default: viirs_data). Files go to dest/region/YYYY/",
    )
    parser.add_argument(
        "--exclude-csv",
        action="store_true",
        help="Exclude .csv files, only process .gz (default: include both)",
    )
    parser.add_argument(
        "--region",
        type=str,
        help="Only process files matching this region (e.g. global-saa)",
    )
    parser.add_argument(
        "--combine-missingness",
        type=Path,
        metavar="DIR",
        help="Combine with existing viirs_data for missingness report (scans dest by default)",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Only scan and report, don't move files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without actually moving files",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("viirs_data_report.txt"),
        help="Path for the report file (default: viirs_data_report.txt)",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2012-01-01",
        help="Start date for missing date check (default: 2012-01-01)",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default="2024-12-31",
        help="End date for missing date check (default: 2024-12-31)",
    )
    
    args = parser.parse_args()
    
    start_date = dt.date.fromisoformat(args.start_date)
    end_date = dt.date.fromisoformat(args.end_date)
    repo_root = Path(__file__).parent.resolve()
    source_dir = args.source if args.source.is_absolute() else repo_root / args.source
    
    print(f"Scanning: {source_dir}")
    print(f"Exclude CSV: {args.exclude_csv}")
    if args.region:
        print(f"Region filter: {args.region}")
    print("")
    
    if not source_dir.exists():
        print(f"Source directory does not exist: {source_dir}")
        return
    
    files = find_vbd_files(source_dir, exclude_csv=args.exclude_csv)
    
    if args.region:
        files = [(p, d, r, v) for p, d, r, v in files if r == args.region]
        print(f"Filtered to {len(files)} files in region '{args.region}'")
    
    if not files:
        print("No VBD files found!")
        print("")
        print("Pattern: VBD_npp_d{YYYYMMDD}_{region}_noaa_ops_v*")
        print("Regions: global, global-saa")
        print(f"Excluded: {', '.join(EXCLUDED_EXTENSIONS)}")
        return
    
    print(f"Found {len(files)} VBD files")
    
    found_dates = {f[1] for f in files}
    combined_dates = found_dates.copy()
    
    dest_dir = repo_root / args.dest
    combine_dir = repo_root / args.combine_missingness if args.combine_missingness else dest_dir
    if combine_dir.exists():
        existing = scan_existing_viirs_data(combine_dir)
        if existing:
            combined_dates = found_dates | existing
            print(f"Combined with existing: {len(existing)} dates in {combine_dir.name} -> {len(combined_dates)} total")
    
    missing = find_missing_dates(combined_dates, start_date, end_date)
    
    report = generate_report(
        files, missing, args.report,
        combined_dates=combined_dates if len(combined_dates) > len(found_dates) else None,
    )
    print("")
    print(report)
    
    # Move files if not scan-only
    if not args.scan_only:
        print("")
        
        # Get repo root (where this script is)
        repo_root = Path(__file__).parent.resolve()
        dest_full = repo_root / args.dest
        
        print(f"Destination: {dest_full}")
        
        update_gitignore(repo_root, args.dest.name)
        update_gitignore(repo_root, "vbd_csvs")
        
        moved = move_files(files, dest_dir, dry_run=args.dry_run)
        
        if args.dry_run:
            print(f"\n[DRY RUN] Would move {len(files)} files")
        else:
            print(f"\nMoved {moved} files to {dest_dir}")


if __name__ == "__main__":
    main()
