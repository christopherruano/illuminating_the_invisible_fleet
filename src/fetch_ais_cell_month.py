#!/usr/bin/env python3
"""
fetch_ais_cell_month.py
========================
Query BigQuery for cell-month AIS fishing effort for displacement EEZs.

Unlike fetch_ais_eez_month.py which aggregates to EEZ-month, this retains
cell-level resolution for within-EEZ spatial analysis ("where do they go?").

Fetches data only for the 36 displacement EEZs (both_methods candidates)
to keep query costs manageable.

Output: ais_cell_month_displacement.parquet

Usage:
    python3 src/fetch_ais_cell_month.py
    python3 src/fetch_ais_cell_month.py --dry-run
    python3 src/fetch_ais_cell_month.py --all-eezs  # all 275 EEZs (expensive)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from google.cloud import bigquery

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EEZ_LOOKUP = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"
CANDIDATES = PROJECT_ROOT / "ais_displacement_candidates.parquet"
OUTPUT_PATH = PROJECT_ROOT / "ais_cell_month_displacement.parquet"

BQ_PROJECT = "efishentmarkets-thesis"
BQ_DATASET = "iuu_staging"
GFW_EFFORT_TABLE = "global-fishing-watch.fishing_effort_v3.mmsi_daily_10_v3"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def get_displacement_eez_ids():
    """Get EEZ IDs for displacement candidates (both methods confirmed)."""
    cand = pd.read_parquet(CANDIDATES)
    both = cand[cand["both_methods"]]
    eez_ids = sorted(both["eez_id"].astype(int).unique())
    log.info("Displacement EEZs: %d", len(eez_ids))
    return eez_ids


def upload_cell_lookup(client: bigquery.Client, eez_ids: list[int] | None = None) -> str:
    """Upload cell_eez_lookup to BigQuery, optionally filtered to specific EEZs."""
    table_id = f"{BQ_PROJECT}.{BQ_DATASET}.cell_eez_lookup_cellmonth"

    eez = pd.read_parquet(EEZ_LOOKUP, columns=[
        "cell_ll_lat", "cell_ll_lon", "eez_id",
    ])

    # Integer grid keys
    eez["i_lat"] = np.floor((eez["cell_ll_lat"] + 90) * 10).astype("int64")
    eez["i_lon"] = np.floor((eez["cell_ll_lon"] + 180) * 10).astype("int64")
    eez["eez_id"] = eez["eez_id"].astype("int64")

    if eez_ids is not None:
        eez = eez[eez["eez_id"].isin(eez_ids)]
        log.info("Filtered to %d cells in %d EEZs", len(eez), len(eez_ids))

    eez_upload = eez[["i_lat", "i_lon", "eez_id"]].copy()

    log.info("Uploading %d cells to %s ...", len(eez_upload), table_id)

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    job = client.load_table_from_dataframe(eez_upload, table_id, job_config=job_config)
    job.result()

    log.info("Upload complete: %d rows", job.output_rows)
    return table_id


def query_cell_month(client: bigquery.Client, eez_table: str,
                     dry_run: bool = False) -> pd.DataFrame | None:
    """
    Query GFW AIS effort at cell-month resolution, joined with EEZ lookup.
    """
    query = f"""
    WITH effort_with_keys AS (
      SELECT
        date,
        CAST(FLOOR((cell_ll_lat + 90) * 10) AS INT64) AS i_lat,
        CAST(FLOOR((cell_ll_lon + 180) * 10) AS INT64) AS i_lon,
        mmsi,
        fishing_hours,
        hours AS total_hours
      FROM `{GFW_EFFORT_TABLE}`
      WHERE date >= '2017-01-01'
        AND date <= '2024-12-31'
    )
    SELECT
      eez.eez_id,
      e.i_lat,
      e.i_lon,
      EXTRACT(YEAR FROM e.date) AS year,
      EXTRACT(MONTH FROM e.date) AS month,
      SUM(e.fishing_hours) AS ais_fishing_hours,
      SUM(e.total_hours) AS ais_total_hours,
      COUNT(DISTINCT e.mmsi) AS ais_n_vessels,
      COUNT(DISTINCT e.date) AS ais_n_days
    FROM effort_with_keys AS e
    INNER JOIN `{eez_table}` AS eez
      ON e.i_lat = eez.i_lat
      AND e.i_lon = eez.i_lon
    GROUP BY eez.eez_id, e.i_lat, e.i_lon, year, month
    ORDER BY eez.eez_id, e.i_lat, e.i_lon, year, month
    """

    if dry_run:
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        job = client.query(query, job_config=job_config)
        gb_processed = job.total_bytes_processed / (1024 ** 3)
        log.info("DRY RUN: would process %.1f GB", gb_processed)
        return None

    log.info("Running cell-month AIS query (may take several minutes) ...")
    t0 = time.time()

    job = client.query(query)
    result = job.result()
    df = result.to_dataframe()

    elapsed = time.time() - t0
    gb_processed = job.total_bytes_processed / (1024 ** 3)
    log.info("Query complete: %d rows, %.1f GB processed, %.0f seconds",
             len(df), gb_processed, elapsed)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all-eezs", action="store_true",
                        help="Fetch for all 275 EEZs (expensive)")
    args = parser.parse_args()

    # Determine which EEZs to include
    if args.all_eezs:
        eez_ids = None  # all EEZs
        log.info("Mode: ALL EEZs (all cells in cell_eez_lookup)")
    else:
        eez_ids = get_displacement_eez_ids()

    client = bigquery.Client(project=BQ_PROJECT)

    # Upload filtered lookup
    eez_table = upload_cell_lookup(client, eez_ids)

    # Query
    df = query_cell_month(client, eez_table, dry_run=args.dry_run)

    if df is not None:
        # Add derived columns
        df["cell_ll_lat"] = df["i_lat"] / 10.0 - 90
        df["cell_ll_lon"] = df["i_lon"] / 10.0 - 180
        df["yyyymm"] = (df["year"].astype(str) +
                         df["month"].astype(str).str.zfill(2))

        # Save
        df.to_parquet(OUTPUT_PATH, index=False)
        log.info("Saved %s (%d rows, %d EEZs, %d unique cells)",
                 OUTPUT_PATH.name, len(df), df["eez_id"].nunique(),
                 df.groupby(["i_lat", "i_lon"]).ngroups)

    # Cleanup
    try:
        client.delete_table(eez_table, not_found_ok=True)
        log.info("Cleaned up temp table")
    except Exception:
        pass


if __name__ == "__main__":
    main()
