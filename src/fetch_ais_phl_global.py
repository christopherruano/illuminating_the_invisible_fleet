#!/usr/bin/env python3
"""
fetch_ais_phl_global.py
========================
Query BigQuery for Philippine-flagged AIS fishing effort across ALL EEZs globally,
plus high-seas effort (cells not in any EEZ).

Uploads cell_eez_lookup to BigQuery, joins with GFW AIS effort filtered to
PHL-flagged vessels, aggregates to EEZ-year and high-seas-year.

Output: ais_phl_global_effort.parquet

Usage:
    python3 src/fetch_ais_phl_global.py
    python3 src/fetch_ais_phl_global.py --dry-run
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
OUTPUT_PATH = PROJECT_ROOT / "ais_phl_global_effort.parquet"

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
    """Upload cell_eez_lookup to BigQuery as a temp table for joining."""
    table_id = f"{BQ_PROJECT}.{BQ_DATASET}.cell_eez_lookup_phl_temp"

    eez = pd.read_parquet(EEZ_LOOKUP, columns=[
        "cell_ll_lat", "cell_ll_lon", "eez_id", "eez_name", "iso_sov",
    ])

    # Integer grid keys for precise joining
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


def query_phl_eez_effort(client: bigquery.Client, eez_table: str,
                         dry_run: bool = False) -> pd.DataFrame | None:
    """
    Query 1: Philippine-flagged AIS fishing effort by EEZ and year.
    """
    query = f"""
    WITH vessel_info AS (
      SELECT mmsi, year,
        COALESCE(flag_gfw, flag_registry, flag_ais) AS flag
      FROM `{GFW_VESSEL_TABLE}`
      WHERE COALESCE(flag_gfw, flag_registry, flag_ais) = 'PHL'
    ),
    effort AS (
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
      eez.eez_name,
      eez.iso_sov,
      EXTRACT(YEAR FROM e.date) AS year,
      SUM(e.fishing_hours) AS fishing_hours,
      SUM(e.total_hours) AS total_hours,
      COUNT(DISTINCT e.mmsi) AS n_vessels,
      COUNT(DISTINCT CONCAT(CAST(e.i_lat AS STRING), '|', CAST(e.i_lon AS STRING))) AS n_cells,
      COUNT(DISTINCT e.date) AS n_days
    FROM effort AS e
    INNER JOIN vessel_info AS v
      ON e.mmsi = v.mmsi AND EXTRACT(YEAR FROM e.date) = v.year
    INNER JOIN `{eez_table}` AS eez
      ON e.i_lat = eez.i_lat AND e.i_lon = eez.i_lon
    GROUP BY eez.eez_id, eez.eez_name, eez.iso_sov, year
    ORDER BY fishing_hours DESC
    """

    if dry_run:
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        job = client.query(query, job_config=job_config)
        gb_processed = job.total_bytes_processed / (1024 ** 3)
        log.info("DRY RUN (EEZ query): would process %.1f GB", gb_processed)
        return None

    log.info("Running PHL EEZ effort query ...")
    t0 = time.time()
    job = client.query(query)
    result = job.result()
    df = result.to_dataframe()
    elapsed = time.time() - t0
    gb_processed = job.total_bytes_processed / (1024 ** 3)
    log.info("EEZ query complete: %d rows, %.1f GB processed, %.0f seconds",
             len(df), gb_processed, elapsed)
    return df


def query_phl_high_seas(client: bigquery.Client, eez_table: str,
                        dry_run: bool = False) -> pd.DataFrame | None:
    """
    Query 2: Philippine-flagged AIS fishing effort on the HIGH SEAS
    (cells that do NOT match any EEZ in our lookup).
    """
    query = f"""
    WITH vessel_info AS (
      SELECT mmsi, year,
        COALESCE(flag_gfw, flag_registry, flag_ais) AS flag
      FROM `{GFW_VESSEL_TABLE}`
      WHERE COALESCE(flag_gfw, flag_registry, flag_ais) = 'PHL'
    ),
    effort AS (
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
      EXTRACT(YEAR FROM e.date) AS year,
      SUM(e.fishing_hours) AS fishing_hours,
      SUM(e.total_hours) AS total_hours,
      COUNT(DISTINCT e.mmsi) AS n_vessels,
      COUNT(DISTINCT CONCAT(CAST(e.i_lat AS STRING), '|', CAST(e.i_lon AS STRING))) AS n_cells,
      COUNT(DISTINCT e.date) AS n_days
    FROM effort AS e
    INNER JOIN vessel_info AS v
      ON e.mmsi = v.mmsi AND EXTRACT(YEAR FROM e.date) = v.year
    LEFT JOIN `{eez_table}` AS eez
      ON e.i_lat = eez.i_lat AND e.i_lon = eez.i_lon
    WHERE eez.eez_id IS NULL
    GROUP BY year
    ORDER BY year
    """

    if dry_run:
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        job = client.query(query, job_config=job_config)
        gb_processed = job.total_bytes_processed / (1024 ** 3)
        log.info("DRY RUN (high seas query): would process %.1f GB", gb_processed)
        return None

    log.info("Running PHL high-seas effort query ...")
    t0 = time.time()
    job = client.query(query)
    result = job.result()
    df = result.to_dataframe()
    elapsed = time.time() - t0
    gb_processed = job.total_bytes_processed / (1024 ** 3)
    log.info("High-seas query complete: %d rows, %.1f GB processed, %.0f seconds",
             len(df), gb_processed, elapsed)
    return df


def analyze(df_eez: pd.DataFrame, df_hs: pd.DataFrame):
    """Print analysis of Philippine fishing effort patterns."""

    print("\n" + "=" * 80)
    print("PHILIPPINE-FLAGGED FISHING VESSEL EFFORT — GLOBAL ANALYSIS")
    print("=" * 80)

    # ── 1. Top 20 EEZs by fishing hours ──────────────────────────────────
    top20 = (
        df_eez
        .groupby(["eez_id", "eez_name", "iso_sov"])
        .agg(
            fishing_hours=("fishing_hours", "sum"),
            total_hours=("total_hours", "sum"),
            n_vessels_max=("n_vessels", "max"),
            n_years=("year", "nunique"),
        )
        .sort_values("fishing_hours", ascending=False)
        .head(20)
        .reset_index()
    )

    print("\n1) TOP 20 EEZs WHERE PHILIPPINE VESSELS FISH (2017-2024 total)")
    print("-" * 90)
    print(f"{'Rank':>4}  {'EEZ Name':<40} {'Sov':>4}  {'Fish.Hrs':>12}  {'Vessels':>8}  {'Years':>5}")
    print("-" * 90)
    for i, row in top20.iterrows():
        rank = i + 1
        print(f"{rank:>4}  {row['eez_name'][:40]:<40} {row['iso_sov']:>4}  "
              f"{row['fishing_hours']:>12,.0f}  {row['n_vessels_max']:>8}  {row['n_years']:>5}")

    # ── 2. Year-by-year for top 5 EEZs ───────────────────────────────────
    top5_eezs = top20.head(5)["eez_id"].tolist()
    top5_names = dict(zip(top20.head(5)["eez_id"], top20.head(5)["eez_name"]))

    print("\n\n2) YEAR-BY-YEAR TREND FOR TOP 5 EEZs")
    print("-" * 100)

    pivot = (
        df_eez[df_eez["eez_id"].isin(top5_eezs)]
        .pivot_table(
            index="eez_id",
            columns="year",
            values="fishing_hours",
            aggfunc="sum",
            fill_value=0,
        )
    )

    years = sorted(pivot.columns)
    header = f"{'EEZ Name':<35}" + "".join(f"{y:>10}" for y in years)
    print(header)
    print("-" * len(header))
    for eez_id in top5_eezs:
        if eez_id in pivot.index:
            name = top5_names[eez_id][:35]
            vals = "".join(f"{pivot.loc[eez_id, y]:>10,.0f}" for y in years)
            print(f"{name:<35}{vals}")

    # ── 3. Own EEZ vs foreign vs high seas ────────────────────────────────
    total_eez_hours = df_eez["fishing_hours"].sum()
    own_eez = df_eez[df_eez["iso_sov"] == "PHL"]["fishing_hours"].sum()
    foreign_eez = total_eez_hours - own_eez
    hs_hours = df_hs["fishing_hours"].sum() if df_hs is not None and len(df_hs) > 0 else 0
    grand_total = total_eez_hours + hs_hours

    print("\n\n3) OWN EEZ vs FOREIGN EEZs vs HIGH SEAS")
    print("-" * 60)
    print(f"  Philippine EEZ:   {own_eez:>14,.0f} hrs  ({100*own_eez/grand_total:.1f}%)")
    print(f"  Foreign EEZs:     {foreign_eez:>14,.0f} hrs  ({100*foreign_eez/grand_total:.1f}%)")
    print(f"  High Seas:        {hs_hours:>14,.0f} hrs  ({100*hs_hours/grand_total:.1f}%)")
    print(f"  ─────────────────────────────────────")
    print(f"  TOTAL:            {grand_total:>14,.0f} hrs  (100.0%)")

    # ── 4. Pacific Island EEZs specifically ───────────────────────────────
    pacific_isos = ["PNG", "IDN", "PLW", "FSM", "MHL", "SLB", "KIR", "TUV",
                    "NRU", "FJI", "TON", "WSM", "VUT", "COK", "NIU", "TKL"]
    pacific_names = {
        "PNG": "Papua New Guinea", "IDN": "Indonesia", "PLW": "Palau",
        "FSM": "Micronesia", "MHL": "Marshall Islands", "SLB": "Solomon Islands",
        "KIR": "Kiribati", "TUV": "Tuvalu", "NRU": "Nauru", "FJI": "Fiji",
        "TON": "Tonga", "WSM": "Samoa", "VUT": "Vanuatu", "COK": "Cook Islands",
        "NIU": "Niue", "TKL": "Tokelau",
    }

    pacific_df = (
        df_eez[df_eez["iso_sov"].isin(pacific_isos)]
        .groupby(["eez_id", "eez_name", "iso_sov"])
        .agg(
            fishing_hours=("fishing_hours", "sum"),
            n_vessels_max=("n_vessels", "max"),
            n_years=("year", "nunique"),
        )
        .sort_values("fishing_hours", ascending=False)
        .reset_index()
    )

    print("\n\n4) PACIFIC ISLAND & NEIGHBORING EEZs")
    print("-" * 80)
    if len(pacific_df) == 0:
        print("  No Philippine-flagged fishing effort detected in Pacific Island EEZs.")
    else:
        print(f"{'EEZ Name':<40} {'Sov':>4}  {'Fish.Hrs':>12}  {'Vessels':>8}  {'Years':>5}")
        print("-" * 80)
        for _, row in pacific_df.iterrows():
            print(f"{row['eez_name'][:40]:<40} {row['iso_sov']:>4}  "
                  f"{row['fishing_hours']:>12,.0f}  {row['n_vessels_max']:>8}  {row['n_years']:>5}")

    # Also flag which target countries have NO PHL effort
    found_isos = set(pacific_df["iso_sov"].tolist())
    for iso in ["PNG", "IDN", "PLW"]:
        if iso not in found_isos:
            print(f"  ** {pacific_names[iso]} ({iso}): NO PHL fishing effort found")

    # ── 5. High-seas fishing ──────────────────────────────────────────────
    print("\n\n5) HIGH-SEAS FISHING (year-by-year)")
    print("-" * 70)
    if df_hs is None or len(df_hs) == 0:
        print("  No high-seas fishing detected for Philippine-flagged vessels.")
    else:
        print(f"{'Year':>6}  {'Fish.Hrs':>12}  {'Total.Hrs':>12}  {'Vessels':>8}  {'Cells':>8}  {'Days':>6}")
        print("-" * 70)
        for _, row in df_hs.sort_values("year").iterrows():
            print(f"{row['year']:>6}  {row['fishing_hours']:>12,.0f}  "
                  f"{row['total_hours']:>12,.0f}  {row['n_vessels']:>8}  "
                  f"{row['n_cells']:>8}  {row['n_days']:>6}")
        print(f"\n  Total high-seas fishing: {df_hs['fishing_hours'].sum():,.0f} hrs "
              f"({100*hs_hours/grand_total:.1f}% of all PHL effort)")


def main():
    parser = argparse.ArgumentParser(
        description="Query Philippine-flagged AIS fishing effort globally")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate query size without running")
    args = parser.parse_args()

    client = bigquery.Client(project=BQ_PROJECT)

    # Upload EEZ lookup
    eez_table = upload_eez_lookup(client)

    try:
        # Query 1: EEZ effort
        df_eez = query_phl_eez_effort(client, eez_table, dry_run=args.dry_run)

        # Query 2: High-seas effort
        df_hs = query_phl_high_seas(client, eez_table, dry_run=args.dry_run)

        if df_eez is not None:
            # Mark source
            df_eez["source"] = "eez"

            if df_hs is not None and len(df_hs) > 0:
                df_hs["source"] = "high_seas"
                df_hs["eez_id"] = -1
                df_hs["eez_name"] = "High Seas"
                df_hs["iso_sov"] = "HSE"

            # Combine and save
            combined = pd.concat([df_eez, df_hs], ignore_index=True) if (
                df_hs is not None and len(df_hs) > 0
            ) else df_eez
            combined.to_parquet(OUTPUT_PATH, index=False)
            log.info("Saved %s (%d rows)", OUTPUT_PATH.name, len(combined))

            # Run analysis
            analyze(df_eez, df_hs)

    finally:
        # Cleanup temp table
        try:
            client.delete_table(eez_table, not_found_ok=True)
            log.info("Cleaned up temp table")
        except Exception:
            pass


if __name__ == "__main__":
    main()
