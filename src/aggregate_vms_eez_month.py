#!/usr/bin/env python3
"""
aggregate_vms_eez_month.py
==========================
Aggregates GFW VMS fishing effort from raw cell-day CSVs (10 countries,
2014–2025) into EEZ-month parquets.

VMS provides the "authorized fishing" baseline; dark detections minus VMS
effort yields estimated IUU.

Two-stage aggregation (cell-day → EEZ-day → EEZ-month) avoids double-
counting vessel IDs across cells within the same day.

Outputs:
    vms_eez_month.parquet       — summary by EEZ × source_country × month
    vms_eez_month_flag.parquet  — long table by vessel flag (= source_country)

Usage:
    python3 src/aggregate_vms_eez_month.py
    python3 src/aggregate_vms_eez_month.py --dry-run
    python3 src/aggregate_vms_eez_month.py --output-dir outputs/
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VMS_TRACKS_DIR = PROJECT_ROOT / "vms" / "tracks"
EEZ_LOOKUP_PATH = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Filename substring → ISO3 code
FILENAME_TO_ISO3 = {
    "indonesia": "IDN",
    "bra":       "BRA",
    "chile":     "CHL",
    "costa-rica": "CRI",
    "ecuador":   "ECU",
    "norway":    "NOR",
    "panama":    "PAN",
    "peru":      "PER",
    "belize":    "BLZ",
    "png":       "PNG",
}

# Known structural coverage gaps
COVERAGE_NOTES = {
    "IDN": "VMS unavailable after 2020-07",
    "BLZ": "Data starts 2021",
    "CRI": "Data starts 2021",
    "ECU": "Data starts 2020",
    "PNG": "Data starts 2023",
}

# Minimum file size to consider non-empty (header-only files are ~53-58 bytes)
MIN_FILE_BYTES = 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_iso3(filename: str) -> str:
    """Map a CSV filename to its ISO3 source_country code."""
    fname_lower = filename.lower()
    for substr, iso3 in FILENAME_TO_ISO3.items():
        if substr in fname_lower:
            return iso3
    raise ValueError(f"Cannot determine country from filename: {filename}")


def discover_csv_files() -> list[dict]:
    """Find all VMS tracks CSVs, returning metadata per file."""
    results = []
    if not VMS_TRACKS_DIR.exists():
        log.error("VMS tracks directory not found: %s", VMS_TRACKS_DIR)
        return results

    for year_dir in sorted(VMS_TRACKS_DIR.iterdir()):
        if not year_dir.is_dir():
            continue
        csv_dir = year_dir / "layer-activity-data-0"
        if not csv_dir.exists():
            continue
        for csv_path in sorted(csv_dir.glob("*.csv")):
            size = csv_path.stat().st_size
            try:
                iso3 = extract_iso3(csv_path.name)
            except ValueError as exc:
                log.warning("%s — skipping", exc)
                continue
            results.append({
                "path": csv_path,
                "source_country": iso3,
                "size_bytes": size,
                "has_data": size > MIN_FILE_BYTES,
                "year_dir": year_dir.name,
            })
    return results


def load_and_tag_csvs(file_records: list[dict]) -> pd.DataFrame:
    """Load all non-empty CSVs, parse dates, compute cell lower-left coords."""
    frames = []
    loaded_rows = 0
    skipped_empty = 0

    for rec in file_records:
        if not rec["has_data"]:
            skipped_empty += 1
            continue

        df = pd.read_csv(rec["path"])
        df["source_country"] = rec["source_country"]

        # Handle schema variations across years:
        # - 2016–2017 files lack a `flag` column entirely (5 cols)
        # - Some rows in other years have NaN flag values
        # In all cases, fill with source_country since each file belongs
        # to exactly one VMS program (= one flag state).
        if "flag" not in df.columns:
            df["flag"] = rec["source_country"]
        else:
            nan_flags = df["flag"].isna().sum()
            if nan_flags > 0:
                log.info(
                    "  %s %s: filling %d/%d NaN flags with %s",
                    rec["source_country"], rec["path"].name,
                    nan_flags, len(df), rec["source_country"],
                )
                df["flag"] = df["flag"].fillna(rec["source_country"])

        frames.append(df)
        loaded_rows += len(df)

    log.info(
        "Loaded %d rows from %d files (%d header-only files skipped)",
        loaded_rows, len(frames), skipped_empty,
    )

    if not frames:
        log.error("No data loaded — check VMS directory structure")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    # Parse Time Range → date, year, month
    combined["date"] = pd.to_datetime(combined["Time Range"], format="%Y-%m-%d")
    combined["year"] = combined["date"].dt.year.astype("int16")
    combined["month"] = combined["date"].dt.month.astype("int8")

    # Compute lower-left 0.1° cell coordinates (VMS uses cell centers;
    # standardize to lower-left per CLAUDE.md convention)
    combined["cell_ll_lat"] = np.floor(combined["Lat"] * 10) / 10
    combined["cell_ll_lon"] = np.floor(combined["Lon"] * 10) / 10

    return combined


def join_eez_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Inner-join VMS data to EEZ lookup on cell coords."""
    eez = pd.read_parquet(
        EEZ_LOOKUP_PATH,
        columns=["cell_ll_lat", "cell_ll_lon", "eez_id"],
    )

    # Round both sides to avoid floating-point mismatch
    for col in ("cell_ll_lat", "cell_ll_lon"):
        df[col] = (df[col] * 10).round(0) / 10
        eez[col] = (eez[col] * 10).round(0) / 10

    n_before = len(df)
    merged = df.merge(eez, on=["cell_ll_lat", "cell_ll_lon"], how="inner")
    n_after = len(merged)
    join_rate = n_after / n_before if n_before > 0 else 0

    log.info(
        "EEZ join: %d → %d rows (%.1f%% match rate; %.1f%% on high seas / outside EEZ)",
        n_before, n_after, join_rate * 100, (1 - join_rate) * 100,
    )
    if join_rate < 0.50:
        log.warning("Join rate below 50%% — check coordinate alignment")

    return merged


def aggregate_to_eez_month(df: pd.DataFrame) -> pd.DataFrame:
    """
    Two-stage aggregation: cell-day → EEZ-day → EEZ-month.

    Stage 1 groups by (eez_id, source_country, date) to get daily totals.
    Stage 2 groups by (eez_id, source_country, year, month) for monthly summary.
    """
    # --- Stage 1: daily aggregation per EEZ × source_country ---------------
    # Compute n_cells_active (distinct 0.1° cells per EEZ-month) from
    # cell-level data before collapsing to daily.
    df["cell_key"] = df["cell_ll_lat"].astype(str) + "|" + df["cell_ll_lon"].astype(str)
    cell_monthly = (
        df.groupby(["eez_id", "source_country", "year", "month"], observed=True)["cell_key"]
        .nunique()
        .reset_index()
        .rename(columns={"cell_key": "n_cells_active"})
    )

    daily = (
        df.groupby(["eez_id", "source_country", "date"], observed=True)
        .agg(
            daily_vessels=("Vessel IDs", "sum"),
            daily_hours=("Apparent Fishing Hours", "sum"),
            daily_cells=("cell_ll_lat", "count"),  # cell-day rows this day
        )
        .reset_index()
    )
    daily["year"] = daily["date"].dt.year.astype("int16")
    daily["month"] = daily["date"].dt.month.astype("int8")

    # --- Stage 2: monthly aggregation --------------------------------------
    monthly = (
        daily.groupby(["eez_id", "source_country", "year", "month"], observed=True)
        .agg(
            vms_fishing_hours=("daily_hours", "sum"),
            vms_vessel_days=("daily_vessels", "sum"),
            vms_vessels_daily_mean=("daily_vessels", "mean"),
            vms_vessels_daily_max=("daily_vessels", "max"),
            n_active_days=("date", "count"),
            n_cell_days=("daily_cells", "sum"),
        )
        .reset_index()
    )

    # Merge in n_cells_active
    monthly = monthly.merge(
        cell_monthly, on=["eez_id", "source_country", "year", "month"], how="left"
    )

    # Cast types
    monthly["vms_fishing_hours"] = monthly["vms_fishing_hours"].astype("float64")
    monthly["vms_vessel_days"] = monthly["vms_vessel_days"].astype("int32")
    monthly["vms_vessels_daily_mean"] = monthly["vms_vessels_daily_mean"].astype("float32")
    monthly["vms_vessels_daily_max"] = monthly["vms_vessels_daily_max"].astype("int32")
    monthly["n_active_days"] = monthly["n_active_days"].astype("int16")
    monthly["n_cells_active"] = monthly["n_cells_active"].astype("int32")
    monthly["n_cell_days"] = monthly["n_cell_days"].astype("int32")

    # Add metadata columns
    monthly["month_start"] = pd.to_datetime(
        monthly["year"].astype(str) + "-" + monthly["month"].astype(str) + "-01"
    )
    monthly["data_present_flag"] = True
    monthly["observed_flag"] = True
    monthly["coverage_note"] = monthly["source_country"].map(COVERAGE_NOTES)

    return monthly


def aggregate_flag_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce the flag-level long table.

    Same two-stage logic. In current data, flag == source_country always,
    but we keep both columns for forward-compatibility.
    """
    # Stage 1: daily by (eez_id, flag, source_country, date)
    daily = (
        df.groupby(["eez_id", "flag", "source_country", "date"], observed=True)
        .agg(
            daily_vessels=("Vessel IDs", "sum"),
            daily_hours=("Apparent Fishing Hours", "sum"),
        )
        .reset_index()
    )
    daily["year"] = daily["date"].dt.year.astype("int16")
    daily["month"] = daily["date"].dt.month.astype("int8")

    # Stage 2: monthly
    monthly_flag = (
        daily.groupby(
            ["eez_id", "year", "month", "flag", "source_country"], observed=True
        )
        .agg(
            vms_fishing_hours=("daily_hours", "sum"),
            vms_vessel_days=("daily_vessels", "sum"),
        )
        .reset_index()
    )

    monthly_flag["vms_fishing_hours"] = monthly_flag["vms_fishing_hours"].astype("float64")
    monthly_flag["vms_vessel_days"] = monthly_flag["vms_vessel_days"].astype("int32")

    return monthly_flag


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Aggregate VMS tracks to EEZ-month parquets"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be processed without doing it",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT,
        help="Directory to write output parquets (default: project root)",
    )
    args = parser.parse_args()

    t0 = time.time()

    # Step 1: Discover files
    log.info("Discovering VMS track CSVs in %s", VMS_TRACKS_DIR)
    file_records = discover_csv_files()
    n_total = len(file_records)
    n_with_data = sum(1 for r in file_records if r["has_data"])

    log.info("Found %d CSV files (%d with data, %d header-only)",
             n_total, n_with_data, n_total - n_with_data)

    if args.dry_run:
        log.info("--- DRY RUN: files that would be loaded ---")
        for rec in file_records:
            status = "LOAD" if rec["has_data"] else "SKIP (empty)"
            log.info("  [%s] %s  %s  (%d bytes)",
                     status, rec["source_country"], rec["path"].name, rec["size_bytes"])
        log.info("Dry run complete — no data processed.")
        return

    # Step 2: Load and parse
    log.info("Loading CSV files...")
    df = load_and_tag_csvs(file_records)
    if df.empty:
        sys.exit(1)

    # Check flag vs source_country: most rows should match, but some VMS
    # programs (notably PNG, CRI) monitor foreign-flag vessels in their waters.
    mismatched = df[df["flag"] != df["source_country"]]
    if len(mismatched) > 0:
        mismatch_pct = len(mismatched) / len(df) * 100
        foreign_flags = mismatched["flag"].value_counts().head(5).to_dict()
        log.info(
            "flag != source_country for %d rows (%.2f%%): %s",
            len(mismatched), mismatch_pct, foreign_flags,
        )
    else:
        log.info("All rows: flag == source_country")

    # Step 3: EEZ join
    log.info("Joining to EEZ lookup...")
    df = join_eez_lookup(df)

    # Step 4 + 5: Two-stage aggregation → summary table
    log.info("Aggregating to EEZ-month (summary)...")
    summary = aggregate_to_eez_month(df)

    # Step 6: Flag table
    log.info("Aggregating to EEZ-month (flag table)...")
    flag_table = aggregate_flag_table(df)

    # Step 7: Save
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "vms_eez_month.parquet"
    flag_path = args.output_dir / "vms_eez_month_flag.parquet"

    summary.to_parquet(summary_path, index=False)
    flag_table.to_parquet(flag_path, index=False)

    elapsed = time.time() - t0

    # Step 8: Print summary
    log.info("=" * 60)
    log.info("VMS aggregation complete in %.1f seconds", elapsed)
    log.info("  Summary: %s  (%d rows)", summary_path, len(summary))
    log.info("  Flags:   %s  (%d rows)", flag_path, len(flag_table))
    log.info("")
    log.info("Summary by source_country:")
    country_summary = (
        summary.groupby("source_country")
        .agg(
            n_eez_months=("eez_id", "count"),
            total_fishing_hours=("vms_fishing_hours", "sum"),
            total_vessel_days=("vms_vessel_days", "sum"),
            year_min=("year", "min"),
            year_max=("year", "max"),
        )
    )
    for iso3, row in country_summary.iterrows():
        log.info(
            "  %s: %5d EEZ-months, %12.0f fishing hrs, %8d vessel-days (%d–%d)",
            iso3, row["n_eez_months"], row["total_fishing_hours"],
            row["total_vessel_days"], row["year_min"], row["year_max"],
        )

    # QA: Indonesia should dominate 2014–2019 and vanish after mid-2020
    idn = summary[summary["source_country"] == "IDN"]
    if not idn.empty:
        # Look at Indonesia's own EEZ (largest by hours) for fleet size QA
        idn_home = idn.nlargest(1, "vms_fishing_hours")["eez_id"].iloc[0]
        idn_home_data = idn[idn["eez_id"] == idn_home]
        idn_home_mean = idn_home_data["vms_vessels_daily_mean"].mean()
        idn_last_year = idn["year"].max()
        log.info("")
        log.info(
            "QA — Indonesia: home EEZ %d mean daily vessels = %.0f, "
            "last year with data = %d",
            idn_home, idn_home_mean, idn_last_year,
        )

    # Total raw rows vs cell-day count
    total_cell_days = summary["n_cell_days"].sum()
    log.info("QA — Total n_cell_days across all EEZ-months: %d", total_cell_days)


if __name__ == "__main__":
    main()
