#!/usr/bin/env python3
"""
fetch_comtrade_fish.py
========================
Fetches monthly fish trade data from UN Comtrade API v2 and computes
unit values (USD/kg) for country-level fish price proxies.

Source: UN Comtrade bulk data via `comtradeapicall` Python package.
  - Monthly imports by reporter × HS-4 commodity
  - HS codes 0301–0309 (fish, crustaceans, molluscs)
  - Unit value = trade_value_usd / net_weight_kg

Rate limits: Free tier allows ~500 calls/day. With 9 HS codes × 108 months
= 972 calls, a full fetch requires ~2 days. Responses are cached as
individual parquet files to allow incremental fetching.

Output: prices/comtrade_fish_monthly.parquet
  Columns: reporter_iso, reporter_name, year, month,
           hs_code, hs_desc, flow,
           trade_value_usd, net_weight_kg, unit_value_usd_per_kg

Also: prices/comtrade_iso_eez_mapping.parquet
  Maps Comtrade reporter ISO3 codes to our EEZ iso_sov codes.

Credentials: COMTRADE_API_KEY env var (free registration at
  https://comtradeplus.un.org/).

Usage:
    python3 src/fetch_comtrade_fish.py --dry-run
    python3 src/fetch_comtrade_fish.py --months 201701
    python3 src/fetch_comtrade_fish.py --start-month 201701 --end-month 202512
    python3 src/fetch_comtrade_fish.py --skip-existing --max-calls-per-day 450
    python3 src/fetch_comtrade_fish.py --hs-codes 0302 0303 0304
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import comtradeapicall
except ImportError:
    sys.exit(
        "comtradeapicall is required. Install with: pip3 install comtradeapicall"
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "comtrade_cache"
OUTPUT_DIR = PROJECT_ROOT / "prices"
EEZ_LOOKUP_PATH = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"

# HS-4 codes for fish and seafood products
HS_CODES = {
    "0301": "Live fish",
    "0302": "Fish, fresh or chilled",
    "0303": "Fish, frozen",
    "0304": "Fish fillets and other fish meat",
    "0305": "Fish, dried, salted or smoked",
    "0306": "Crustaceans",
    "0307": "Molluscs",
    "0308": "Aquatic invertebrates (excl. crustaceans/molluscs)",
    "0309": "Flours, meals of fish/crustaceans (for human consumption)",
}

# Flow codes: M = imports, X = exports
FLOW_CODES = {
    "M": "Import",
    "X": "Export",
}

# Rate limiting: Free tier ~500 calls/day; Premium tier ~10,000+/day
DEFAULT_MAX_CALLS_PER_DAY = 10000
SECONDS_BETWEEN_CALLS = 1.0  # 1s spacing is safe for premium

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


# ---------------------------------------------------------------------------
# API calls with caching
# ---------------------------------------------------------------------------

def cache_path_for(cache_dir: Path, year: int, month: int, hs_code: str, flow_code: str) -> Path:
    """
    Return the cache file path for a given month × HS × flow.
    New naming: comtrade_YYYYMM_HHHH_F.parquet (e.g. comtrade_201701_0302_M.parquet)
    Falls back to the old naming (without flow suffix) for imports.
    """
    new_path = cache_dir / f"comtrade_{year}{month:02d}_{hs_code}_{flow_code}.parquet"
    if new_path.exists():
        return new_path
    # Backwards compat: old cache files for imports had no flow suffix
    if flow_code == "M":
        old_path = cache_dir / f"comtrade_{year}{month:02d}_{hs_code}.parquet"
        if old_path.exists():
            return old_path
    return new_path  # new path (doesn't exist yet — will be created)


def fetch_one_month_hs(
    year: int,
    month: int,
    hs_code: str,
    flow_code: str,
    api_key: str,
    cache_dir: Path,
) -> pd.DataFrame | None:
    """
    Fetch one month × one HS-4 code × one flow from Comtrade API.
    Caches raw response as parquet. Returns DataFrame or None on failure.
    """
    cp = cache_path_for(cache_dir, year, month, hs_code, flow_code)
    if cp.exists():
        return pd.read_parquet(cp)

    period = f"{year}{month:02d}"
    flow_label = FLOW_CODES.get(flow_code, flow_code)

    log.info("  Fetching %s HS=%s flow=%s from Comtrade API ...",
             period, hs_code, flow_label)
    t0 = time.time()

    try:
        df = comtradeapicall.getFinalData(
            subscription_key=api_key,
            typeCode="C",           # Commodities
            freqCode="M",           # Monthly
            clCode="HS",            # HS classification
            period=period,
            reporterCode=None,      # All reporters
            cmdCode=hs_code,
            flowCode=flow_code,
            partnerCode=None,       # All partners (world aggregate)
            partner2Code=None,
            customsCode=None,
            motCode=None,
            maxRecords=100000,
            includeDesc=True,
        )
    except Exception as e:
        log.error("  API error for %s HS=%s flow=%s: %s",
                  period, hs_code, flow_label, e)
        return None

    elapsed = time.time() - t0

    # Always write to the new naming scheme
    out_path = cache_dir / f"comtrade_{year}{month:02d}_{hs_code}_{flow_code}.parquet"

    if df is None or len(df) == 0:
        log.info("  No data returned for %s HS=%s flow=%s (%.1f s)",
                 period, hs_code, flow_label, elapsed)
        # Cache empty result to avoid re-fetching
        empty = pd.DataFrame(columns=[
            "reporterCode", "reporterISO", "reporterDesc",
            "cmdCode", "cmdDesc", "flowCode",
            "primaryValue", "netWgt",
            "period",
        ])
        empty.to_parquet(out_path, index=False)
        return empty

    log.info("  Got %d records for %s HS=%s flow=%s (%.1f s)",
             len(df), period, hs_code, flow_label, elapsed)

    # Cache raw response
    df.to_parquet(out_path, index=False)
    return df


def process_raw_response(df: pd.DataFrame, hs_code: str, hs_desc: str,
                         flow_code: str = "M") -> pd.DataFrame:
    """
    Process raw Comtrade API response into clean format.
    Aggregates across all partner countries (world total by reporter).
    Computes unit value from aggregated totals.
    """
    if df is None or len(df) == 0:
        return pd.DataFrame()

    # Extract relevant columns (column names may vary by API version)
    col_map = {}
    for candidate, target in [
        (["reporterISO", "reporterIso", "reporter_iso"], "reporter_iso"),
        (["reporterDesc", "reporterDescription", "reporter_desc"], "reporter_name"),
        (["primaryValue", "primary_value", "tradeValue", "TradeValue"], "trade_value_usd"),
        (["netWgt", "net_wgt", "NetWeight", "netWeight"], "net_weight_kg"),
        (["period", "Period", "refPeriod"], "period"),
        (["reporterCode", "reporter_code"], "reporter_code"),
    ]:
        for c in candidate:
            if c in df.columns:
                col_map[c] = target
                break

    if not col_map:
        log.warning("  Cannot identify columns in Comtrade response: %s",
                     list(df.columns))
        return pd.DataFrame()

    df = df.rename(columns=col_map)

    # Keep only needed columns that exist
    keep = [c for c in ["reporter_iso", "reporter_name", "reporter_code",
                         "trade_value_usd", "net_weight_kg", "period"]
            if c in df.columns]
    df = df[keep].copy()

    # Parse period → year, month
    if "period" in df.columns:
        df["period"] = df["period"].astype(str)
        df["year"] = df["period"].str[:4].astype("int16")
        df["month"] = df["period"].str[4:6].astype("int8")

    # Convert numeric columns
    for col in ["trade_value_usd", "net_weight_kg"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Aggregate across all partners: sum trade_value and net_weight by reporter × month
    group_cols = [c for c in ["reporter_iso", "reporter_name", "year", "month"]
                  if c in df.columns]
    if not group_cols:
        return pd.DataFrame()

    agg_cols = {}
    if "trade_value_usd" in df.columns:
        agg_cols["trade_value_usd"] = "sum"
    if "net_weight_kg" in df.columns:
        agg_cols["net_weight_kg"] = "sum"

    if not agg_cols:
        return pd.DataFrame()

    # For reporter_name, take the first value since it should be the same within reporter_iso
    agg = df.groupby(
        [c for c in ["reporter_iso", "year", "month"] if c in df.columns],
        observed=True,
    ).agg({
        **agg_cols,
        **({} if "reporter_name" not in df.columns else {"reporter_name": "first"}),
    }).reset_index()

    # Compute unit value (USD per kg) from aggregated totals
    if "trade_value_usd" in agg.columns and "net_weight_kg" in agg.columns:
        valid_wgt = agg["net_weight_kg"] > 0
        agg["unit_value_usd_per_kg"] = np.where(
            valid_wgt,
            agg["trade_value_usd"] / agg["net_weight_kg"],
            np.nan,
        )
    else:
        agg["unit_value_usd_per_kg"] = np.nan

    agg["hs_code"] = hs_code
    agg["hs_desc"] = hs_desc
    agg["flow"] = FLOW_CODES.get(flow_code, flow_code)

    return agg


# ---------------------------------------------------------------------------
# ISO3 to EEZ mapping
# ---------------------------------------------------------------------------

def build_iso_eez_mapping() -> pd.DataFrame:
    """
    Build mapping from Comtrade reporter ISO3 codes to our EEZ iso_sov codes.
    Uses the unique iso_sov values from cell_eez_lookup.parquet.
    """
    if not EEZ_LOOKUP_PATH.exists():
        log.warning("EEZ lookup not found at %s — skipping ISO mapping", EEZ_LOOKUP_PATH)
        return pd.DataFrame()

    eez = pd.read_parquet(EEZ_LOOKUP_PATH, columns=["eez_id", "iso_sov"])
    eez_unique = eez.drop_duplicates(subset=["iso_sov"]).copy()

    # Our EEZ iso_sov codes are ISO3 (e.g., "USA", "PER", "IDN")
    # Comtrade also uses ISO3 (reporterISO) — should be a direct match
    mapping = eez_unique[["eez_id", "iso_sov"]].rename(
        columns={"iso_sov": "reporter_iso"}
    )

    log.info("ISO→EEZ mapping: %d unique ISO3 codes in EEZ lookup", len(mapping))
    return mapping


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fetch UN Comtrade monthly fish trade data and compute unit values"
    )
    parser.add_argument(
        "--months", nargs="+", type=str, default=None,
        help="Fetch specific months (YYYYMM format)",
    )
    parser.add_argument(
        "--start-month", type=str, default="201701",
        help="First month to fetch (YYYYMM, default: 201701)",
    )
    parser.add_argument(
        "--end-month", type=str, default="202512",
        help="Last month to fetch (YYYYMM, default: 202512)",
    )
    parser.add_argument(
        "--hs-codes", nargs="+", type=str, default=None,
        help=f"HS-4 codes to fetch (default: all {list(HS_CODES.keys())})",
    )
    parser.add_argument(
        "--flows", nargs="+", type=str, default=["M", "X"],
        help="Trade flow codes: M=imports, X=exports (default: both M X)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip month×HS combinations that already have cached responses",
    )
    parser.add_argument(
        "--max-calls-per-day", type=int, default=DEFAULT_MAX_CALLS_PER_DAY,
        help=f"Max API calls per day (default: {DEFAULT_MAX_CALLS_PER_DAY})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show plan without executing",
    )
    args = parser.parse_args()

    # Check API key
    api_key = os.environ.get("COMTRADE_API_KEY")
    if not api_key and not args.dry_run:
        sys.exit(
            "COMTRADE_API_KEY not set.\n"
            "Register for free at https://comtradeplus.un.org/ and set the env var."
        )

    # Determine months
    if args.months:
        months = [parse_month_str(m) for m in args.months]
    else:
        start = parse_month_str(args.start_month)
        end = parse_month_str(args.end_month)
        months = month_range(start, end)

    # Determine HS codes
    if args.hs_codes:
        hs_codes = {code: HS_CODES.get(code, f"HS {code}") for code in args.hs_codes}
    else:
        hs_codes = HS_CODES

    flow_codes = args.flows
    total_calls = len(months) * len(hs_codes) * len(flow_codes)
    log.info("Comtrade pipeline: %d months × %d HS codes × %d flows = %d API calls",
             len(months), len(hs_codes), len(flow_codes), total_calls)
    log.info("Months: %d-%02d to %d-%02d",
             months[0][0], months[0][1], months[-1][0], months[-1][1])
    log.info("HS codes: %s", list(hs_codes.keys()))
    log.info("Flows: %s", [FLOW_CODES.get(f, f) for f in flow_codes])

    if args.dry_run:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached = 0
        for year, month in months:
            for hs_code in hs_codes:
                for flow_code in flow_codes:
                    cp = cache_path_for(CACHE_DIR, year, month, hs_code, flow_code)
                    if cp.exists():
                        cached += 1
        log.info("[DRY RUN] Already cached: %d / %d calls", cached, total_calls)
        log.info("[DRY RUN] Remaining: %d calls (~%.0f min at %.0fs spacing)",
                 total_calls - cached,
                 (total_calls - cached) * SECONDS_BETWEEN_CALLS / 60,
                 SECONDS_BETWEEN_CALLS)
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch data
    calls_today = 0
    all_frames = []
    failed = 0
    skipped = 0
    hit_limit = False

    for year, month in months:
        if hit_limit:
            break
        for hs_code, hs_desc in hs_codes.items():
            if hit_limit:
                break
            for flow_code in flow_codes:
                cp = cache_path_for(CACHE_DIR, year, month, hs_code, flow_code)

                if cp.exists():
                    # Already cached — load and process
                    raw = pd.read_parquet(cp)
                    processed = process_raw_response(raw, hs_code, hs_desc, flow_code)
                    if len(processed) > 0:
                        all_frames.append(processed)
                    if args.skip_existing:
                        skipped += 1
                    continue

                # Rate limit check
                if calls_today >= args.max_calls_per_day:
                    log.warning("Hit daily call limit (%d). Run again with --skip-existing.",
                                args.max_calls_per_day)
                    hit_limit = True
                    break

                # Fetch from API
                raw = fetch_one_month_hs(year, month, hs_code, flow_code, api_key, CACHE_DIR)
                calls_today += 1

                if raw is not None:
                    processed = process_raw_response(raw, hs_code, hs_desc, flow_code)
                    if len(processed) > 0:
                        all_frames.append(processed)
                else:
                    failed += 1

                # Rate limit spacing
                time.sleep(SECONDS_BETWEEN_CALLS)

    # Assemble final output
    if not all_frames:
        log.warning("No data collected. Check API key and try again.")
        return

    result = pd.concat(all_frames, ignore_index=True)

    # Clean up types
    if "reporter_iso" in result.columns:
        result["reporter_iso"] = result["reporter_iso"].astype("string")
    if "reporter_name" in result.columns:
        result["reporter_name"] = result["reporter_name"].astype("string")
    if "hs_code" in result.columns:
        result["hs_code"] = result["hs_code"].astype("string")
    if "hs_desc" in result.columns:
        result["hs_desc"] = result["hs_desc"].astype("string")
    if "flow" in result.columns:
        result["flow"] = result["flow"].astype("string")

    # Save main output
    out_path = OUTPUT_DIR / "comtrade_fish_monthly.parquet"
    result.to_parquet(out_path, index=False, engine="pyarrow")
    log.info("Saved %s (%s rows, %.1f MB)",
             out_path.name, f"{len(result):,}", out_path.stat().st_size / 1e6)

    # Build and save ISO→EEZ mapping
    mapping = build_iso_eez_mapping()
    if len(mapping) > 0:
        mapping_path = OUTPUT_DIR / "comtrade_iso_eez_mapping.parquet"
        mapping.to_parquet(mapping_path, index=False, engine="pyarrow")
        log.info("Saved %s (%d rows)", mapping_path.name, len(mapping))

        # Report match rate
        our_isos = set(mapping["reporter_iso"].unique())
        comtrade_isos = set(result["reporter_iso"].unique()) if "reporter_iso" in result.columns else set()
        matched = our_isos & comtrade_isos
        log.info("ISO match: %d of our %d EEZ ISOs found in Comtrade data (%d Comtrade reporters total)",
                 len(matched), len(our_isos), len(comtrade_isos))

    # QA summary
    log.info("=" * 60)
    log.info("Comtrade fetch complete.")
    log.info("  API calls today: %d", calls_today)
    log.info("  Loaded from cache: %d", skipped)
    log.info("  Failed: %d", failed)
    log.info("  Total rows: %s", f"{len(result):,}")
    if "unit_value_usd_per_kg" in result.columns:
        valid_uv = result["unit_value_usd_per_kg"].dropna()
        if len(valid_uv) > 0:
            log.info("  Unit values: median $%.2f/kg, range [$%.2f, $%.2f]",
                     valid_uv.median(), valid_uv.min(), valid_uv.max())
    if "reporter_iso" in result.columns:
        log.info("  Reporters: %d unique countries", result["reporter_iso"].nunique())
    if "hs_code" in result.columns:
        log.info("  HS codes: %s", sorted(result["hs_code"].unique()))
    if "year" in result.columns:
        log.info("  Year range: %d–%d", result["year"].min(), result["year"].max())
    if "flow" in result.columns:
        for flow, grp in result.groupby("flow"):
            uv = grp["unit_value_usd_per_kg"].dropna() if "unit_value_usd_per_kg" in grp.columns else pd.Series()
            log.info("  %s: %s rows, %d reporters, median UV $%.2f/kg",
                     flow, f"{len(grp):,}", grp["reporter_iso"].nunique() if "reporter_iso" in grp.columns else 0,
                     uv.median() if len(uv) > 0 else 0)


if __name__ == "__main__":
    main()
