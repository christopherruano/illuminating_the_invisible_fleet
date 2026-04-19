#!/usr/bin/env python3
"""
fetch_sau_prices.py
========================
Fetches ex-vessel fish prices from the Sea Around Us REST API.

Source: http://api.seaaroundus.org/api/v1/
  - Ex-vessel prices by EEZ × taxon × year
  - Coverage: 1950–2019 (varies by EEZ)
  - Annual only (not monthly)
  - Price = landed_value / catch_tonnes (back-computed from SAU data)

Use case: pre-period price validation and cross-country price variation
calibration. NOT for time-series displacement analysis (too coarse
temporally and ends before our 2017–2025 study period for most EEZs).

NOTE: As of early 2026, the SAU API catch data endpoints may return only
metadata (no actual catch data). The EEZ list endpoint works. If catch
data is unavailable, consider the AWS S3 alternative:
  aws s3 ls --no-sign-request s3://fisheries-catch-data/

Output: prices/sau_exvessel_prices.parquet
  Columns: sau_eez_id, eez_id, country_iso, country_name,
           year, taxon_key, taxon_name,
           catch_tonnes, landed_value_usd, price_usd_per_tonne

No credentials needed — public API.

Usage:
    python3 src/fetch_sau_prices.py --dry-run
    python3 src/fetch_sau_prices.py
    python3 src/fetch_sau_prices.py --eez-ids 242 356
    python3 src/fetch_sau_prices.py --skip-existing
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    sys.exit("requests is required. Install with: pip3 install requests")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "sau_cache"
OUTPUT_DIR = PROJECT_ROOT / "prices"
EEZ_LOOKUP_PATH = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"

SAU_API_BASE = "http://api.seaaroundus.org/api/v1"

# Delay between API calls (seconds) — be respectful to public API
SECONDS_BETWEEN_CALLS = 1.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def fetch_sau_eez_list() -> pd.DataFrame:
    """
    Fetch list of EEZs from SAU API.
    Returns DataFrame with sau_eez_id, sau_eez_name.

    The API returns GeoJSON format:
      {"data": {"features": [{"properties": {"region_id": 604, "title": "Peru"}, ...}]}}
    """
    url = f"{SAU_API_BASE}/eez/"
    log.info("Fetching SAU EEZ list from %s ...", url)

    resp = requests.get(url, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"SAU API returned {resp.status_code}: {resp.text[:200]}")

    data = resp.json()

    # Navigate the GeoJSON structure
    features = None
    if isinstance(data, dict):
        # Primary path: data.features (GeoJSON)
        if "data" in data and isinstance(data["data"], dict):
            features = data["data"].get("features", [])
        elif "data" in data and isinstance(data["data"], list):
            features = data["data"]
        elif "features" in data:
            features = data["features"]

    if features is None or not isinstance(features, list):
        raise ValueError(
            f"Unexpected SAU EEZ list format. "
            f"Top-level keys: {list(data.keys()) if isinstance(data, dict) else type(data)}"
        )

    records = []
    for item in features:
        # GeoJSON Feature: properties contain id and title
        props = item.get("properties", item)
        records.append({
            "sau_eez_id": props.get("region_id") or props.get("id"),
            "sau_eez_name": props.get("title") or props.get("name"),
        })

    df = pd.DataFrame(records)
    log.info("SAU EEZ list: %d entries", len(df))
    return df


def fetch_eez_catch_data(
    sau_eez_id: int,
    measure: str,
    dimension: str = "taxon",
) -> dict | None:
    """
    Fetch catch data for one SAU EEZ.
    measure: 'tonnage' or 'value'
    dimension: 'taxon' (by species group)
    Returns raw JSON response dict, or None on failure.

    Uses the correct SAU API URL pattern (per the R package `seaaroundus`):
      /api/v1/eez/{measure}/{dimension}/?region_id={id}&limit=10
    The older pattern /eez/{id}/?measure=... returns 302 → metadata only.
    """
    url = f"{SAU_API_BASE}/eez/{measure}/{dimension}/"
    params = {
        "region_id": sau_eez_id,
        "limit": 999,  # all taxa (API returns up to limit)
    }

    try:
        resp = requests.get(url, params=params, timeout=60)
    except requests.exceptions.RequestException as e:
        log.warning("  Request failed for EEZ %d (%s): %s", sau_eez_id, measure, e)
        return None

    if resp.status_code != 200:
        log.warning("  HTTP %d for EEZ %d (%s)", resp.status_code, sau_eez_id, measure)
        return None

    data = resp.json()

    # Check whether the API actually returned catch data or just metadata
    if isinstance(data, dict) and list(data.keys()) == ["meta"]:
        return None

    return data


def parse_sau_response(data: dict, measure: str) -> pd.DataFrame:
    """
    Parse SAU API response into a DataFrame.
    SAU returns data as {taxon_key: {taxon_name: ..., values: [[year, value], ...]}}
    """
    if data is None:
        return pd.DataFrame()

    # Navigate to the data payload
    payload = data
    if isinstance(payload, dict):
        for key in ["data", "results"]:
            if key in payload:
                payload = payload[key]
                break

    if not isinstance(payload, (list, dict)):
        return pd.DataFrame()

    records = []

    if isinstance(payload, list):
        # Format: list of {entity_id, scientific_name, key (common name), values: [[year, val], ...]}
        for item in payload:
            taxon_key = item.get("entity_id") or item.get("taxon_key") or item.get("id", 0)
            taxon_name = (
                item.get("scientific_name")
                or item.get("common_name")
                or item.get("key")
                or str(taxon_key)
            )
            values = item.get("values", [])
            for row in values:
                if isinstance(row, (list, tuple)) and len(row) >= 2 and row[1] is not None:
                    records.append({
                        "taxon_key": int(taxon_key) if taxon_key else 0,
                        "taxon_name": str(taxon_name),
                        "year": int(row[0]),
                        measure: float(row[1]),
                    })
    elif isinstance(payload, dict):
        # Format: {taxon_key_str: {taxon_name, values: [...]}}
        for taxon_key_str, item in payload.items():
            if not isinstance(item, dict):
                continue
            taxon_key = int(taxon_key_str) if taxon_key_str.isdigit() else 0
            taxon_name = (
                item.get("scientific_name")
                or item.get("common_name")
                or item.get("key")
                or taxon_key_str
            )
            values = item.get("values", [])
            for row in values:
                if isinstance(row, (list, tuple)) and len(row) >= 2 and row[1] is not None:
                    records.append({
                        "taxon_key": taxon_key,
                        "taxon_name": str(taxon_name),
                        "year": int(row[0]),
                        measure: float(row[1]),
                    })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# EEZ ID mapping
# ---------------------------------------------------------------------------

def build_sau_to_our_eez_mapping(sau_eezs: pd.DataFrame) -> pd.DataFrame:
    """
    Map SAU EEZ IDs to our eez_id / iso_sov from cell_eez_lookup.parquet.
    Uses name matching since SAU and MarineRegions use different ID schemes.
    """
    if not EEZ_LOOKUP_PATH.exists():
        log.warning("EEZ lookup not found — returning SAU IDs without mapping")
        return sau_eezs

    our_eez = pd.read_parquet(
        EEZ_LOOKUP_PATH,
        columns=["eez_id", "eez_name", "iso_sov"],
    ).drop_duplicates(subset=["eez_id"])

    # Normalize names for fuzzy matching
    def normalize_name(name: str) -> str:
        if not isinstance(name, str):
            return ""
        return (
            name.lower()
            .replace("exclusive economic zone", "")
            .replace("eez", "")
            .replace("(", "")
            .replace(")", "")
            .replace("'", "")
            .replace("'", "")
            .strip()
        )

    sau_eezs = sau_eezs.copy()
    sau_eezs["name_norm"] = sau_eezs["sau_eez_name"].apply(normalize_name)
    our_eez["name_norm"] = our_eez["eez_name"].apply(normalize_name)

    # Exact match on normalized names
    merged = sau_eezs.merge(
        our_eez[["eez_id", "iso_sov", "name_norm"]],
        on="name_norm",
        how="left",
    )

    matched = merged["eez_id"].notna().sum()
    log.info("SAU→EEZ mapping: %d / %d matched by name (%.0f%%)",
             matched, len(merged), 100 * matched / max(1, len(merged)))

    merged = merged.drop(columns=["name_norm"])
    return merged


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def process_one_eez(
    sau_eez_id: int,
    cache_dir: Path,
    skip_existing: bool = False,
) -> pd.DataFrame:
    """
    Fetch tonnage and value for one EEZ, compute prices.
    Returns DataFrame with catch_tonnes, landed_value_usd, price_usd_per_tonne
    per taxon × year.
    """
    cache_path = cache_dir / f"sau_eez_{sau_eez_id}.parquet"

    if skip_existing and cache_path.exists():
        return pd.read_parquet(cache_path)

    # Fetch tonnage
    tonnage_data = fetch_eez_catch_data(sau_eez_id, measure="tonnage")
    time.sleep(SECONDS_BETWEEN_CALLS)

    # Fetch value
    value_data = fetch_eez_catch_data(sau_eez_id, measure="value")
    time.sleep(SECONDS_BETWEEN_CALLS)

    # If API returns no data (metadata-only), log and return empty
    if tonnage_data is None and value_data is None:
        log.info("  EEZ %d: API returned metadata only (no catch data)", sau_eez_id)
        empty = pd.DataFrame(columns=[
            "sau_eez_id", "taxon_key", "taxon_name", "year",
            "catch_tonnes", "landed_value_usd", "price_usd_per_tonne",
        ])
        empty.to_parquet(cache_path, index=False)
        return empty

    tonnage_df = parse_sau_response(tonnage_data, "catch_tonnes")
    value_df = parse_sau_response(value_data, "landed_value_usd")

    if len(tonnage_df) == 0 and len(value_df) == 0:
        log.info("  EEZ %d: no data returned", sau_eez_id)
        empty = pd.DataFrame(columns=[
            "sau_eez_id", "taxon_key", "taxon_name", "year",
            "catch_tonnes", "landed_value_usd", "price_usd_per_tonne",
        ])
        empty.to_parquet(cache_path, index=False)
        return empty

    # Merge tonnage and value on taxon × year
    if len(tonnage_df) > 0 and len(value_df) > 0:
        merged = tonnage_df.merge(
            value_df[["taxon_key", "year", "landed_value_usd"]],
            on=["taxon_key", "year"],
            how="outer",
        )
    elif len(tonnage_df) > 0:
        merged = tonnage_df
        merged["landed_value_usd"] = np.nan
    else:
        merged = value_df
        merged["catch_tonnes"] = np.nan

    merged["sau_eez_id"] = sau_eez_id

    # Compute price = value / tonnage
    valid = (merged["catch_tonnes"] > 0) & merged["landed_value_usd"].notna()
    merged["price_usd_per_tonne"] = np.where(
        valid,
        merged["landed_value_usd"] / merged["catch_tonnes"],
        np.nan,
    )

    # Cache
    merged.to_parquet(cache_path, index=False)
    log.info("  EEZ %d: %d taxon-years, %d with prices",
             sau_eez_id, len(merged), valid.sum())

    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Sea Around Us ex-vessel prices by EEZ × taxon × year"
    )
    parser.add_argument(
        "--eez-ids", nargs="+", type=int, default=None,
        help="Fetch specific SAU EEZ IDs only",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip EEZs that already have cached responses",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show plan without executing",
    )
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Get SAU EEZ list
    sau_eezs = fetch_sau_eez_list()

    if args.eez_ids:
        sau_eezs = sau_eezs[sau_eezs["sau_eez_id"].isin(args.eez_ids)]
        log.info("Filtered to %d requested EEZ IDs", len(sau_eezs))

    if len(sau_eezs) == 0:
        log.error("No EEZs to process")
        return

    if args.dry_run:
        cached = sum(
            1 for _, row in sau_eezs.iterrows()
            if (CACHE_DIR / f"sau_eez_{row['sau_eez_id']}.parquet").exists()
        )
        log.info("[DRY RUN] %d EEZs to fetch (%d already cached)",
                 len(sau_eezs), cached)
        log.info("[DRY RUN] ~%d API calls × %.1f s = ~%.0f min total",
                 (len(sau_eezs) - cached) * 2,
                 SECONDS_BETWEEN_CALLS,
                 (len(sau_eezs) - cached) * 2 * SECONDS_BETWEEN_CALLS / 60)
        return

    # Step 2: Map SAU EEZ IDs to our EEZ IDs
    sau_eezs = build_sau_to_our_eez_mapping(sau_eezs)

    # Step 3: Fetch data for each EEZ
    all_frames = []
    processed = 0
    failed = 0
    t0 = time.time()

    for idx, row in sau_eezs.iterrows():
        sau_eez_id = int(row["sau_eez_id"])
        eez_name = row.get("sau_eez_name", f"EEZ {sau_eez_id}")

        log.info("Processing SAU EEZ %d: %s (%d / %d)",
                 sau_eez_id, eez_name, processed + 1, len(sau_eezs))

        try:
            df = process_one_eez(sau_eez_id, CACHE_DIR, args.skip_existing)

            if len(df) > 0:
                # Add mapping columns
                if "eez_id" in row.index and pd.notna(row.get("eez_id")):
                    df["eez_id"] = int(row["eez_id"])
                if "iso_sov" in row.index and pd.notna(row.get("iso_sov")):
                    df["country_iso"] = str(row["iso_sov"])
                df["country_name"] = str(eez_name)

                all_frames.append(df)
            processed += 1
        except Exception as e:
            log.error("  FAILED EEZ %d: %s", sau_eez_id, e)
            failed += 1

    elapsed = time.time() - t0

    # Step 4: Assemble and save
    if not all_frames:
        log.warning("No data collected.")
        return

    result = pd.concat(all_frames, ignore_index=True)

    # Reorder columns
    col_order = [
        "sau_eez_id", "eez_id", "country_iso", "country_name",
        "year", "taxon_key", "taxon_name",
        "catch_tonnes", "landed_value_usd", "price_usd_per_tonne",
    ]
    result = result[[c for c in col_order if c in result.columns]]

    # Clean types
    if "year" in result.columns:
        result["year"] = result["year"].astype("int16")
    if "taxon_key" in result.columns:
        result["taxon_key"] = result["taxon_key"].astype("int32")

    out_path = OUTPUT_DIR / "sau_exvessel_prices.parquet"
    result.to_parquet(out_path, index=False, engine="pyarrow")

    # QA summary
    log.info("=" * 60)
    log.info("SAU fetch complete in %.1f min", elapsed / 60)
    log.info("  Processed: %d EEZs, failed: %d", processed, failed)
    log.info("  Total rows: %s", f"{len(result):,}")
    log.info("  Saved: %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)

    if "year" in result.columns:
        log.info("  Year range: %d–%d", result["year"].min(), result["year"].max())
    if "sau_eez_id" in result.columns:
        log.info("  EEZs with data: %d", result["sau_eez_id"].nunique())
    if "price_usd_per_tonne" in result.columns:
        valid_prices = result["price_usd_per_tonne"].dropna()
        if len(valid_prices) > 0:
            log.info("  Prices: median $%.0f/t, mean $%.0f/t, range [$%.0f, $%.0f]",
                     valid_prices.median(), valid_prices.mean(),
                     valid_prices.min(), valid_prices.max())

    # Check mapping coverage
    if "eez_id" in result.columns:
        mapped = result["eez_id"].notna().sum()
        log.info("  Rows mapped to our EEZ IDs: %s / %s (%.0f%%)",
                 f"{mapped:,}", f"{len(result):,}",
                 100 * mapped / max(1, len(result)))


if __name__ == "__main__":
    main()
