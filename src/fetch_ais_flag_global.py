#!/usr/bin/env python3
"""
fetch_ais_flag_global.py
========================
Pull AIS fishing effort by flag state for ALL EEZs globally.

Replaces CNY-based Chinese fleet identification with direct vessel-level
flag data from GFW (COALESCE(flag_gfw, flag_registry, flag_ais)).

Output: ais_flag_global.parquet
  Columns: eez_id, flag, year, fishing_hours, total_hours, n_vessels

BigQuery cost estimate: ~300-400 GB scanned (~$1.50-2.00 at $5/TB)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from google.cloud import bigquery

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EEZ_LOOKUP = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"
OUTPUT_PATH = PROJECT_ROOT / "ais_flag_global.parquet"

BQ_PROJECT = "efishentmarkets-thesis"
BQ_DATASET = "iuu_staging"
GFW_EFFORT_TABLE = "global-fishing-watch.fishing_effort_v3.mmsi_daily_10_v3"
GFW_VESSEL_TABLE = "global-fishing-watch.fishing_effort_v3.fishing_vessels_v3"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def upload_eez_lookup(client: bigquery.Client) -> str:
    """Upload full cell_eez_lookup to BigQuery for joining."""
    table_id = f"{BQ_PROJECT}.{BQ_DATASET}.cell_eez_lookup_flag_global_temp"

    eez = pd.read_parquet(EEZ_LOOKUP, columns=[
        "cell_ll_lat", "cell_ll_lon", "eez_id",
    ])

    # Integer grid keys for precise joining
    eez["i_lat"] = np.floor((eez["cell_ll_lat"] + 90) * 10).astype("int64")
    eez["i_lon"] = np.floor((eez["cell_ll_lon"] + 180) * 10).astype("int64")
    eez["eez_id"] = eez["eez_id"].astype("int64")

    eez_upload = eez[["i_lat", "i_lon", "eez_id"]].copy()

    log.info("Uploading %d cells (%d EEZs) to %s ...",
             len(eez_upload), eez_upload["eez_id"].nunique(), table_id)

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    job = client.load_table_from_dataframe(eez_upload, table_id, job_config=job_config)
    job.result()

    log.info("Upload complete: %d rows", job.output_rows)
    return table_id


def query_flag_global(client: bigquery.Client, eez_table: str) -> pd.DataFrame:
    """
    Query GFW AIS effort joined with vessel info to get flag-state breakdown
    for ALL EEZs globally. Groups by eez_id, flag, year.

    Skips vessel_class_gfw to keep output manageable.
    """
    query = f"""
    WITH effort AS (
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
    ),
    vessel_info AS (
      SELECT
        mmsi,
        year,
        COALESCE(flag_gfw, flag_registry, flag_ais) AS flag
      FROM `{GFW_VESSEL_TABLE}`
    )
    SELECT
      eez.eez_id,
      COALESCE(v.flag, 'UNKNOWN') AS flag,
      EXTRACT(YEAR FROM e.date) AS year,
      SUM(e.fishing_hours) AS fishing_hours,
      SUM(e.total_hours) AS total_hours,
      COUNT(DISTINCT e.mmsi) AS n_vessels
    FROM effort AS e
    INNER JOIN `{eez_table}` AS eez
      ON e.i_lat = eez.i_lat AND e.i_lon = eez.i_lon
    LEFT JOIN vessel_info AS v
      ON e.mmsi = v.mmsi AND EXTRACT(YEAR FROM e.date) = v.year
    GROUP BY eez.eez_id, flag, year
    ORDER BY eez.eez_id, year, fishing_hours DESC
    """

    log.info("Running global flag-state query (2017-2024, all EEZs) ...")
    log.info("This will scan ~300-400 GB and may take several minutes.")
    t0 = time.time()

    job = client.query(query)
    result = job.result()
    df = result.to_dataframe()

    elapsed = time.time() - t0
    gb_processed = job.total_bytes_processed / (1024 ** 3)
    cost_est = gb_processed * 5.0 / 1024  # $5/TB
    log.info("Query complete: %d rows, %.1f GB processed, $%.2f estimated cost, %.0f seconds",
             len(df), gb_processed, cost_est, elapsed)

    return df


def compute_chinese_share(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute chinese_share_ais for each EEZ-year.

    Chinese fleet = CHN + UNKNOWN-CHN flags.
    Returns: eez_id, year, total_fishing_hours, chn_fishing_hours,
             twn_fishing_hours, kor_fishing_hours, chinese_share_ais
    """
    # Total fishing hours per EEZ-year
    totals = (
        df.groupby(["eez_id", "year"])
        .agg(total_fishing_hours=("fishing_hours", "sum"))
        .reset_index()
    )

    # Chinese fleet: CHN + any UNKNOWN-CHN variant
    chn_mask = df["flag"].isin(["CHN", "UNKNOWN-CHN"])
    chn = (
        df[chn_mask]
        .groupby(["eez_id", "year"])
        .agg(chn_fishing_hours=("fishing_hours", "sum"),
             chn_n_vessels=("n_vessels", "sum"))
        .reset_index()
    )

    # Taiwan (often conflated in CNY analysis)
    twn = (
        df[df["flag"] == "TWN"]
        .groupby(["eez_id", "year"])
        .agg(twn_fishing_hours=("fishing_hours", "sum"))
        .reset_index()
    )

    # Korea
    kor = (
        df[df["flag"] == "KOR"]
        .groupby(["eez_id", "year"])
        .agg(kor_fishing_hours=("fishing_hours", "sum"))
        .reset_index()
    )

    # Merge
    result = totals.merge(chn, on=["eez_id", "year"], how="left")
    result = result.merge(twn, on=["eez_id", "year"], how="left")
    result = result.merge(kor, on=["eez_id", "year"], how="left")

    for col in ["chn_fishing_hours", "chn_n_vessels",
                "twn_fishing_hours", "kor_fishing_hours"]:
        result[col] = result[col].fillna(0)

    result["chinese_share_ais"] = (
        result["chn_fishing_hours"] / result["total_fishing_hours"]
    ).fillna(0)

    return result


def print_summary(df: pd.DataFrame, shares: pd.DataFrame):
    """Print summary of global flag-state breakdown."""
    sep = "=" * 80

    print(f"\n{sep}")
    print("GLOBAL AIS FLAG-STATE SUMMARY (2017-2024)")
    print(sep)

    # Overall stats
    n_eezs = df["eez_id"].nunique()
    n_flags = df["flag"].nunique()
    total_fishing = df["fishing_hours"].sum()
    print(f"\nEEZs covered: {n_eezs}")
    print(f"Distinct flags: {n_flags}")
    print(f"Total fishing hours: {total_fishing:,.0f}")

    # Global top flags
    flag_global = (
        df.groupby("flag")["fishing_hours"]
        .sum()
        .sort_values(ascending=False)
    )
    print(f"\nTop 15 flags globally:")
    print(f"{'Flag':<10} {'Fishing hrs':>14} {'Share':>8}")
    print("-" * 36)
    for flag, hrs in flag_global.head(15).items():
        pct = 100 * hrs / total_fishing
        print(f"{flag:<10} {hrs:>14,.0f} {pct:>7.1f}%")

    # EEZs with highest Chinese share (averaged 2017-2024)
    avg_shares = (
        shares.groupby("eez_id")
        .agg(
            avg_chn_share=("chinese_share_ais", "mean"),
            total_chn_hours=("chn_fishing_hours", "sum"),
            total_hours=("total_fishing_hours", "sum"),
        )
        .sort_values("total_chn_hours", ascending=False)
    )

    # Add EEZ names from ais_eez_month if available
    eez_names_path = PROJECT_ROOT / "ais_eez_month.parquet"
    if eez_names_path.exists():
        eez_names = pd.read_parquet(
            eez_names_path, columns=["eez_id", "eez_name"]
        ).drop_duplicates("eez_id").set_index("eez_id")["eez_name"]
    else:
        eez_names = pd.Series(dtype=str)

    # EEZs where CHN has any presence
    chn_present = avg_shares[avg_shares["total_chn_hours"] > 0]
    print(f"\n\nEEZs with Chinese (CHN) AIS presence: {len(chn_present)} of {len(avg_shares)}")

    print(f"\nTop 30 EEZs by total Chinese fishing hours:")
    print(f"{'EEZ':>6} {'Name':<30} {'CHN hrs':>12} {'CHN share':>10} {'Total hrs':>14}")
    print("-" * 78)
    for eez_id, row in chn_present.head(30).iterrows():
        name = eez_names.get(eez_id, "")[:28]
        print(f"{eez_id:>6} {name:<30} {row['total_chn_hours']:>12,.0f} "
              f"{row['avg_chn_share']*100:>9.1f}% {row['total_hours']:>14,.0f}")

    # Year-over-year Chinese fishing trend (global)
    chn_by_year = (
        shares.groupby("year")
        .agg(chn_hours=("chn_fishing_hours", "sum"),
             total_hours=("total_fishing_hours", "sum"))
    )
    chn_by_year["share"] = chn_by_year["chn_hours"] / chn_by_year["total_hours"]

    print(f"\n\nGlobal Chinese AIS fishing trend:")
    print(f"{'Year':>6} {'CHN hours':>14} {'Total hours':>14} {'CHN share':>10}")
    print("-" * 50)
    for year, row in chn_by_year.iterrows():
        print(f"{year:>6} {row['chn_hours']:>14,.0f} {row['total_hours']:>14,.0f} "
              f"{row['share']*100:>9.1f}%")


def main():
    client = bigquery.Client(project=BQ_PROJECT)

    # Step 1: Upload full EEZ lookup
    eez_table = upload_eez_lookup(client)

    try:
        # Step 2: Query global flag breakdown
        df = query_flag_global(client, eez_table)

        # Step 3: Save raw flag data
        df.to_parquet(OUTPUT_PATH, index=False)
        log.info("Saved %s (%d rows)", OUTPUT_PATH.name, len(df))

        # Step 4: Compute Chinese share
        shares = compute_chinese_share(df)
        shares_path = PROJECT_ROOT / "ais_chinese_share_global.parquet"
        shares.to_parquet(shares_path, index=False)
        log.info("Saved %s (%d rows)", shares_path.name, len(shares))

        # Step 5: Print summary
        print_summary(df, shares)

    finally:
        # Step 6: Cleanup temp table
        try:
            client.delete_table(eez_table, not_found_ok=True)
            log.info("Cleaned up temp table: %s", eez_table)
        except Exception as exc:
            log.warning("Failed to clean up temp table: %s", exc)


if __name__ == "__main__":
    main()
