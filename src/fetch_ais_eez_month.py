#!/usr/bin/env python3
"""
fetch_ais_eez_month.py
=======================
Query BigQuery for AIS fishing effort aggregated to EEZ-month.

Uploads our cell_eez_lookup to BigQuery as a temp table, joins with
GFW public AIS effort data, aggregates to EEZ × month, downloads result.

Output: ais_eez_month.parquet

Usage:
    python3 src/fetch_ais_eez_month.py
    python3 src/fetch_ais_eez_month.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
from google.cloud import bigquery

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EEZ_LOOKUP = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"
OUTPUT_PATH = PROJECT_ROOT / "ais_eez_month.parquet"

BQ_PROJECT = "efishentmarkets-thesis"
BQ_DATASET = "iuu_staging"
GFW_EFFORT_TABLE = "global-fishing-watch.fishing_effort_v3.mmsi_daily_10_v3"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def upload_eez_lookup(client: bigquery.Client) -> str:
    """Upload cell_eez_lookup to BigQuery as a temp table for joining."""
    table_id = f"{BQ_PROJECT}.{BQ_DATASET}.cell_eez_lookup_temp"

    eez = pd.read_parquet(EEZ_LOOKUP, columns=[
        "cell_ll_lat", "cell_ll_lon", "eez_id", "eez_name", "iso_sov",
    ])

    # Integer grid keys for precise joining
    import numpy as np
    eez["i_lat"] = np.floor((eez["cell_ll_lat"] + 90) * 10).astype("int64")
    eez["i_lon"] = np.floor((eez["cell_ll_lon"] + 180) * 10).astype("int64")

    # Keep only the join keys + EEZ info
    eez_upload = eez[["i_lat", "i_lon", "eez_id", "eez_name", "iso_sov"]].copy()

    log.info("Uploading %d EEZ cells to %s ...", len(eez_upload), table_id)

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    job = client.load_table_from_dataframe(eez_upload, table_id, job_config=job_config)
    job.result()

    log.info("Upload complete: %d rows", job.output_rows)
    return table_id


def query_ais_eez_month(client: bigquery.Client, eez_table: str,
                        dry_run: bool = False) -> pd.DataFrame | None:
    """
    Query GFW AIS effort, join with EEZ lookup, aggregate to EEZ-month.
    """
    query = f"""
    WITH effort_with_keys AS (
      SELECT
        date,
        cell_ll_lat,
        cell_ll_lon,
        -- Integer grid keys matching our pipeline convention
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
      eez.eez_name,
      eez.iso_sov,
      EXTRACT(YEAR FROM e.date) AS year,
      EXTRACT(MONTH FROM e.date) AS month,
      SUM(e.fishing_hours) AS ais_fishing_hours,
      SUM(e.total_hours) AS ais_total_hours,
      COUNT(DISTINCT e.mmsi) AS ais_n_vessels,
      COUNT(DISTINCT CONCAT(CAST(e.i_lat AS STRING), '|', CAST(e.i_lon AS STRING))) AS ais_n_cells_active,
      COUNT(DISTINCT e.date) AS ais_n_days
    FROM effort_with_keys AS e
    INNER JOIN `{eez_table}` AS eez
      ON e.i_lat = eez.i_lat
      AND e.i_lon = eez.i_lon
    GROUP BY eez.eez_id, eez.eez_name, eez.iso_sov, year, month
    ORDER BY eez.eez_id, year, month
    """

    if dry_run:
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        job = client.query(query, job_config=job_config)
        gb_processed = job.total_bytes_processed / (1024 ** 3)
        log.info("DRY RUN: would process %.1f GB", gb_processed)
        return None

    log.info("Running AIS EEZ-month aggregation query (this may take a few minutes) ...")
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
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate query size without running")
    args = parser.parse_args()

    client = bigquery.Client(project=BQ_PROJECT)

    # Upload EEZ lookup
    eez_table = upload_eez_lookup(client)

    # Query
    df = query_ais_eez_month(client, eez_table, dry_run=args.dry_run)

    if df is not None:
        # Add yyyymm and date columns
        df["yyyymm"] = (df["year"].astype(str) +
                         df["month"].astype(str).str.zfill(2))
        df["date"] = pd.to_datetime(df["yyyymm"], format="%Y%m")

        # Save
        df.to_parquet(OUTPUT_PATH, index=False)
        log.info("Saved %s (%d rows, %d EEZs, years %d-%d)",
                 OUTPUT_PATH.name, len(df), df["eez_id"].nunique(),
                 df["year"].min(), df["year"].max())

        # Summary
        log.info("Total AIS fishing hours: %.1f M", df["ais_fishing_hours"].sum() / 1e6)
        log.info("Total unique vessels: %d", df["ais_n_vessels"].max())
        log.info("EEZs covered: %d", df["eez_id"].nunique())

    # Cleanup temp table
    try:
        client.delete_table(eez_table, not_found_ok=True)
        log.info("Cleaned up temp table")
    except Exception:
        pass


if __name__ == "__main__":
    main()
