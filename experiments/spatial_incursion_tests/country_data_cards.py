#!/usr/bin/env python3
"""Assemble structured country data cards for enriched LLM experiments.

Merges WVS Wave 7, World Bank governance, Sumaila subsidies, enforcement panel,
and effort ratios into a single JSON lookup with percentile ranks.

Usage:
    python3 experiments/spatial_incursion_tests/country_data_cards.py

Output:
    experiments/spatial_incursion_tests/country_data_cards.json
    (46 entries, ~15 fields each, all with percentile ranks)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = Path(__file__).resolve().parent / "country_data_cards.json"

# ============================================================
# Source 1: WVS Wave 7 (from run_batch.py COUNTRIES dict)
# ============================================================
WVS_DATA = {
    "EGY": ("Egypt",         "EGY", "Egyptian",       7.4,  2.18, 2.38, 1.54, -0.970),
    "MMR": ("Myanmar",       "MMR", "Burmese",       15.1,  3.10, 2.58, 1.62, -0.716),
    "SAU": ("Saudi Arabia",  "SAU", "Saudi",         53.0,  None, None, None, -0.563),
    "JPN": ("Japan",         "JPN", "Japanese",      35.6,  2.36, 2.97, 1.26, -0.481),
    "GBR": ("United Kingdom","GBR", "British",       46.1,  1.99, 2.78, 1.80, -0.465),
    "COL": ("Colombia",      "COL", "Colombian",      4.5,  1.88, 2.17, 2.05, -0.417),
    "CAN": ("Canada",        "CAN", "Canadian",      46.7,  2.38, 2.79, 2.57, -0.409),
    "BRA": ("Brazil",        "BRA", "Brazilian",      6.6,  1.71, 2.45, 3.01,  0.350),
    "MEX": ("Mexico",        "MEX", "Mexican",       10.5,  1.68, 1.81, 2.99,  0.281),
    "AUS": ("Australia",     "AUS", "Australian",    48.9,  2.16, 3.06, 2.00,  0.253),
    "CHN": ("China",         "CHN", "Chinese",       64.0,  3.42, 3.12, 1.50, -0.240),
    "NOR": ("Norway",        "NOR", "Norwegian",     72.8,  2.61, 3.16, 1.70, -0.192),
    "BGD": ("Bangladesh",    "BGD", "Bangladeshi",   12.9,  3.11, 2.43, 1.70,  0.184),
    "GRC": ("Greece",        "GRC", "Greek",          8.5,  1.66, 2.85, 1.67,  0.160),
    "KEN": ("Kenya",         "KEN", "Kenyan",         9.6,  2.43, 2.22, 3.55, -0.159),
    "GHA": ("Ghana",         "GHA", "Ghanaian",       5.0,  2.73, 2.66, 1.62, -0.149),
    "IRN": ("Iran",          "IRN", "Iranian",       14.8,  2.42, 3.28, 2.33,  0.142),
    "THA": ("Thailand",      "THA", "Thai",          30.6,  2.58, 2.54, 1.74, -0.111),
    "TZA": ("Tanzania",      "TZA", "Tanzanian",      8.1,  3.34, 2.90, 1.73,  0.109),
    "USA": ("United States", "USA", "American",      37.2,  2.13, 2.83, 2.05, -0.104),
    "TWN": ("Taiwan",        "TWN", "Taiwanese",     30.8,  2.48, 3.00, 1.74, -0.093),
    "MYS": ("Malaysia",      "MYS", "Malaysian",     19.6,  2.48, 2.69, 3.41, -0.092),
    "RUS": ("Russia",        "RUS", "Russian",       23.6,  2.51, 2.51, 3.76, -0.091),
    "NGA": ("Nigeria",       "NGA", "Nigerian",      13.1,  2.30, 1.94, 1.79, -0.087),
    "SGP": ("Singapore",     "SGP", "Singaporean",   34.6,  3.00, 3.10, 1.54,  0.084),
    "FRA": ("France",        "FRA", "French",        26.6,  2.01, 2.93, 2.03, -0.073),
    "NZL": ("New Zealand",   "NZL", "New Zealand",   59.5,  2.55, 3.22, 1.79, -0.069),
    "ITA": ("Italy",         "ITA", "Italian",       27.1,  2.00, 3.00, 2.10, -0.065),
    "ISL": ("Iceland",       "ISL", "Icelandic",     63.3,  2.14, 3.25, 1.82, -0.060),
    "VNM": ("Vietnam",       "VNM", "Vietnamese",    27.7,  3.30, 3.16, 2.83, -0.060),
    "ESP": ("Spain",         "ESP", "Spanish",       41.5,  1.87, 2.78, 2.81, -0.055),
    "ZAF": ("South Africa",  "ZAF", "South African", 23.4,  2.43, 2.41, 4.04, -0.051),
    "PHL": ("Philippines",   "PHL", "Filipino",       5.3,  3.15, 3.15, 4.04, -0.049),
    "KOR": ("South Korea",   "KOR", "South Korean",  32.9,  2.48, 2.57, 2.22, -0.037),
    "ECU": ("Ecuador",       "ECU", "Ecuadorian",     5.9,  2.09, 2.56, 2.34, -0.032),
    "URY": ("Uruguay",       "URY", "Uruguayan",     14.6,  2.56, 2.91, 2.12, -0.031),
    "CHL": ("Chile",         "CHL", "Chilean",       13.2,  2.17, 2.41, 2.62, -0.031),
    "DEU": ("Germany",       "DEU", "German",        46.0,  2.38, 3.09, 1.52,  0.021),
    "IND": ("India",         "IND", "Indian",        17.1,  2.78, 2.89, 2.02, -0.017),
    "IDN": ("Indonesia",     "IDN", "Indonesian",     4.6,  3.13, 2.87, 2.58, -0.009),
    "MAR": ("Morocco",       "MAR", "Moroccan",      16.5,  1.98, 2.50, 2.83, -0.004),
    "TUN": ("Tunisia",       "TUN", "Tunisian",      14.2,  1.60, 2.46, 1.92, -0.050),
    "PER": ("Peru",          "PER", "Peruvian",       4.2,  1.54, 1.93, 1.85,  0.054),
    "ARG": ("Argentina",     "ARG", "Argentine",     20.1,  2.03, 2.09, 2.14,  0.060),
    "TUR": ("Turkey",        "TUR", "Turkish",       14.3,  2.86, 3.18, 1.69,  0.043),
    "PAK": ("Pakistan",      "PAK", "Pakistani",     23.5,  2.71, 2.22, 1.97,  0.047),
}

EFFORT_RATIOS = {
    "EGY": 266.18, "BGD": 192.65, "MMR": 166.27, "AUS": 82.38,
    "PHL": 78.50, "MEX": 59.89, "IDN": 55.47, "COL": 23.43,
    "THA": 16.39, "IND": 7.87, "CHL": 7.08, "IRN": 6.62,
    "PAK": 5.34, "TUN": 3.99, "MYS": 3.75, "ISL": 3.45,
    "VNM": 2.95, "TUR": 2.76, "SGP": 2.75, "TZA": 2.43,
    "PER": 2.41, "MAR": 2.40, "KEN": 2.34, "GRC": 2.20,
    "CAN": 1.55, "ECU": 1.50, "BRA": 1.28, "GHA": 1.22,
    "SAU": 1.19, "DEU": 1.04, "USA": 0.89, "RUS": 0.87,
    "URY": 0.83, "ITA": 0.69, "ESP": 0.63, "KOR": 0.63,
    "ZAF": 0.62, "FRA": 0.59, "JPN": 0.57, "ARG": 0.46,
    "GBR": 0.45, "NGA": 0.44, "NOR": 0.43, "TWN": 0.32,
    "CHN": 0.30, "NZL": 0.29,
}


def percentile_rank(values: list[float | None]) -> list[float | None]:
    """Compute percentile rank (0-100) for non-null values. Null in → null out."""
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    if not valid:
        return [None] * len(values)
    sorted_vals = sorted(valid, key=lambda x: x[1])
    n = len(sorted_vals)
    result = [None] * len(values)
    for rank, (orig_idx, _) in enumerate(sorted_vals, 1):
        result[orig_idx] = round(rank / n * 100, 1)
    return result


def build_cards() -> dict:
    """Assemble all data sources into structured country data cards."""
    iso3_list = sorted(WVS_DATA.keys())

    # ---- Source 1: WVS ----
    wvs_rows = {}
    for iso3 in iso3_list:
        name, _, demonym, trust, gov, police, tax, beta = WVS_DATA[iso3]
        wvs_rows[iso3] = {
            "country_name": name,
            "iso3": iso3,
            "demonym": demonym,
            "trust_pct": trust,
            "conf_gov": gov,
            "conf_police": police,
            "tax_cheat": tax,
            "real_beta": beta,
        }

    # ---- Source 2: World Bank Governance (latest year per country) ----
    wb_path = ROOT / "enforcement" / "wb_governance.parquet"
    wb = pd.read_parquet(wb_path)
    wb_latest = wb.sort_values("year", ascending=False).drop_duplicates("iso3")
    wb_dict = wb_latest.set_index("iso3")[
        ["rule_of_law", "control_of_corruption", "govt_effectiveness", "regulatory_quality"]
    ].to_dict("index")

    # ---- Source 3: Enforcement panel ----
    enf_path = ROOT / "enforcement" / "country_enforcement_panel.parquet"
    enf = pd.read_parquet(enf_path)
    enf_dict = enf.set_index("iso3")[["iuu_response", "sar_dark_rate"]].to_dict("index")

    # ---- Source 4: Sumaila subsidies ----
    sub_path = ROOT / "prices" / "sumaila_subsidies.parquet"
    sub = pd.read_parquet(sub_path)
    sub_dict = sub.set_index("iso3")[
        ["fuel_subsidies", "capacity_enhancing", "beneficial", "total_subsidies"]
    ].to_dict("index")

    # ---- Merge all sources ----
    cards = {}
    for iso3 in iso3_list:
        card = dict(wvs_rows[iso3])

        # Effort ratio
        card["effort_ratio"] = EFFORT_RATIOS.get(iso3)

        # World Bank governance
        wb_row = wb_dict.get(iso3, {})
        card["rule_of_law"] = wb_row.get("rule_of_law")
        card["control_of_corruption"] = wb_row.get("control_of_corruption")
        card["govt_effectiveness"] = wb_row.get("govt_effectiveness")
        card["regulatory_quality"] = wb_row.get("regulatory_quality")

        # Enforcement (convert NaN to None)
        enf_row = enf_dict.get(iso3, {})
        iuu_r = enf_row.get("iuu_response")
        card["iuu_response"] = None if (iuu_r is None or (isinstance(iuu_r, float) and np.isnan(iuu_r))) else iuu_r
        sar_r = enf_row.get("sar_dark_rate")
        card["sar_dark_rate"] = None if (sar_r is None or (isinstance(sar_r, float) and np.isnan(sar_r))) else sar_r

        # Subsidies (convert to millions for readability)
        sub_row = sub_dict.get(iso3, {})
        card["fuel_subsidies_m"] = round(sub_row.get("fuel_subsidies", 0) / 1e6, 1)
        card["capacity_enhancing_m"] = round(sub_row.get("capacity_enhancing", 0) / 1e6, 1)
        card["beneficial_subsidies_m"] = round(sub_row.get("beneficial", 0) / 1e6, 1)

        cards[iso3] = card

    # ---- Compute percentile ranks across the 46 countries ----
    rank_vars = [
        "trust_pct", "conf_gov", "conf_police", "tax_cheat",
        "rule_of_law", "control_of_corruption", "govt_effectiveness", "regulatory_quality",
        "iuu_response", "sar_dark_rate", "effort_ratio",
        "fuel_subsidies_m", "capacity_enhancing_m",
    ]

    for var in rank_vars:
        values = [cards[iso3].get(var) for iso3 in iso3_list]
        # Handle NaN from pandas
        clean_values = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v
                        for v in values]
        pct_ranks = percentile_rank(clean_values)
        for i, iso3 in enumerate(iso3_list):
            cards[iso3][f"{var}_pct"] = pct_ranks[i]

    # ---- Validation ----
    print(f"Built {len(cards)} country data cards")
    null_counts = {}
    for iso3, card in cards.items():
        for k, v in card.items():
            if v is None:
                null_counts[k] = null_counts.get(k, 0) + 1
    if null_counts:
        print("Null counts (expected: TWN governance, SAU WVS):")
        for k, n in sorted(null_counts.items()):
            print(f"  {k}: {n} nulls")

    return cards


def _sanitize_for_json(obj):
    """Replace NaN/inf floats with None for clean JSON serialization."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def main():
    cards = build_cards()

    # Sanitize NaN → None before JSON serialization
    clean_cards = _sanitize_for_json(cards)
    OUT_PATH.write_text(json.dumps(clean_cards, indent=2))
    print(f"Saved: {OUT_PATH}")

    # Quick summary
    sample_iso = "JPN"
    print(f"\nSample card ({sample_iso}):")
    for k, v in cards[sample_iso].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
