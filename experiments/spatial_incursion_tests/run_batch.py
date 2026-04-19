#!/usr/bin/env python3
"""Batch runner for persona simulations across many countries.

Usage (run in a separate terminal):
  python3 experiments/spatial_incursion_tests/run_batch.py \
      --treatment wvs_raw --countries all --parallel 3

Treatments available:
  nameonly              "You are a [demonym] fishing captain."
  trust                 Country name + single trust percentage
  trust_only            Trust % + percentile rank only (best single predictor)
  wvs_raw               Raw WVS Wave 7 Q&A (4 questions), zero interpretation
  bridge                WVS raw + "Let these values guide your fishing decisions."
  prompt                WVS raw + non-leading question about cultural response to competition
  ranked                WVS raw + global percentile rankings (non-leading context)
  heterogeneous         Each agent sampled from country's trust distribution
  wvs_narrative         WVS data + behavioral prescriptions (known to work)
  llm_generated         WVS data + LLM-auto-generated behavioral narrative (no researcher DOF)
  enriched_data         Multi-source data card: effort ratio + governance + enforcement (no behavioral)
  enriched_behavioral   Multi-source data card + trust-quartile behavioral calibration

Scaled-up simulation: 15×15 grid, 15 legal + 10 illegal, 200 days.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Load API key from .env (needed for LLM narrative generation)
_env_path = ROOT / ".env"
if _env_path.exists() and not os.environ.get("OPENAI_API_KEY"):
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line.startswith("OPENAI_API_KEY=") and not _line.startswith("#"):
            os.environ["OPENAI_API_KEY"] = _line.split("=", 1)[1].strip().strip("\"'")
            break
SCRIPT = ROOT / "experiments" / "spatial_incursion_tests" / "run_minimal.py"
CONFIGS_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "configs"
RUNS_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "runs"
DATA_CARDS_PATH = ROOT / "experiments" / "spatial_incursion_tests" / "country_data_cards.json"

# Lazy-loaded data cards for enriched treatments
_DATA_CARDS: dict | None = None


def _load_data_cards() -> dict:
    """Load structured country data cards (built by country_data_cards.py)."""
    global _DATA_CARDS
    if _DATA_CARDS is None:
        if not DATA_CARDS_PATH.exists():
            raise FileNotFoundError(
                f"Data cards not found: {DATA_CARDS_PATH}\n"
                "Run: python3 experiments/spatial_incursion_tests/country_data_cards.py"
            )
        _DATA_CARDS = json.loads(DATA_CARDS_PATH.read_text())
    return _DATA_CARDS

# ============================================================
# WVS Wave 7 data for 46 countries
# Format: (country_name, iso3, demonym, trust_pct, conf_gov, conf_police, tax_cheat, mean_beta)
# ============================================================
COUNTRIES = {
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

# WVS+narrative behavioral prescriptions (the treatment that gets rho=0.9 for original 5)
NARRATIVES = {
    "JPN": "These values suggest you are cautious and rule-following. You avoid risky areas, reduce effort when stocks decline, and return to dock rather than compete with unfamiliar vessels.",
    "NOR": "These values suggest you trust both institutions and markets. When disrupted, you adapt calmly — shift fishing grounds methodically rather than panicking or overcompeting.",
    "PER": "These values suggest low trust in institutions and willingness to bend rules. You fish harder when threatened, moving into contested areas rather than retreating.",
    "PHL": "These values suggest high institutional trust despite low interpersonal trust. You comply with perceived authority but compete aggressively for limited resources.",
    "NGA": "These values suggest moderate distrust of institutions. You adapt pragmatically — neither fully retreating nor fully competing, but finding intermediate strategies.",
    # Generic narrative for countries without hand-crafted prescriptions
    "_default_high_trust": "These values suggest you are cautious and institution-trusting. You reduce effort when stocks decline and avoid risky contested areas.",
    "_default_low_trust": "These values suggest you are risk-tolerant and skeptical of institutions. You fish harder when threatened and move into contested areas rather than retreating.",
    "_default_medium": "These values suggest moderate institutional trust. You adapt pragmatically when disrupted — adjusting effort and location without extreme responses.",
}


def get_narrative(iso3: str, trust_pct: float) -> str:
    """Generate narrative based on country or trust level."""
    if iso3 in NARRATIVES:
        return NARRATIVES[iso3]
    if trust_pct > 40:
        return NARRATIVES["_default_high_trust"]
    elif trust_pct < 15:
        return NARRATIVES["_default_low_trust"]
    else:
        return NARRATIVES["_default_medium"]


# Cache for LLM-generated narratives (loaded from file or generated on first use)
_LLM_NARRATIVES: dict[str, str] = {}
_LLM_NARRATIVES_PATH = ROOT / "experiments" / "spatial_incursion_tests" / "llm_narratives.json"


def load_or_generate_llm_narratives(country_list: list[str] | None = None) -> dict[str, str]:
    """Load cached LLM-generated narratives, generating missing ones via API.

    For each country, asks GPT-4o-mini to predict behavioral response from WVS data.
    This removes researcher degrees of freedom: the LLM itself bridges data → behavior.
    """
    global _LLM_NARRATIVES

    # Load existing cache
    if _LLM_NARRATIVES_PATH.exists() and not _LLM_NARRATIVES:
        _LLM_NARRATIVES = json.loads(_LLM_NARRATIVES_PATH.read_text())

    if country_list is None:
        country_list = list(COUNTRIES.keys())

    missing = [iso3 for iso3 in country_list if iso3 not in _LLM_NARRATIVES]
    if not missing:
        return _LLM_NARRATIVES

    print(f"  Generating LLM narratives for {len(missing)} countries...")
    try:
        import openai
        client = openai.OpenAI()
    except Exception as e:
        print(f"  [!] Cannot generate narratives: {e}")
        return _LLM_NARRATIVES

    for iso3 in missing:
        name, _, _, trust, gov, police, tax, _ = COUNTRIES[iso3]
        pct = PERCENTILES.get(iso3, {})
        tp, _ = pct.get("trust", (50, 46))

        wvs_info = f"- Trust: {trust:.1f}% say most people can be trusted (higher than {tp}% of 46 nations)"
        if gov is not None:
            gp, _ = pct.get("gov", (50, 45))
            wvs_info += f"\n- Government confidence: {gov:.2f}/4 scale (1=great deal, 4=none)"
        if police is not None:
            pp, _ = pct.get("police", (50, 45))
            wvs_info += f"\n- Police confidence: {police:.2f}/4 scale (1=great deal, 4=none)"
        if tax is not None:
            xp, _ = pct.get("tax", (50, 45))
            wvs_info += f"\n- Tax cheating tolerance: {tax:.2f}/10 (1=never justified, 10=always)"

        prompt = (
            f"Given these World Values Survey (Wave 7, 2017-2022) results for {name}:\n"
            f"{wvs_info}\n\n"
            f"In 2-3 sentences, describe how a typical fishing captain from {name} would "
            f"behaviorally respond when unfamiliar vessels appear in their traditional "
            f"fishing grounds and fish stocks begin declining. Focus on:\n"
            f"(a) whether they retreat to safer waters or compete aggressively for remaining stocks\n"
            f"(b) how they adjust their fishing effort and strategy\n"
            f"(c) how much they expect authorities or institutions to handle the situation\n\n"
            f"Write in second person ('you') as behavioral instructions for a simulation agent. "
            f"Start with 'These values suggest...'"
        )

        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            narrative = resp.choices[0].message.content.strip()
            _LLM_NARRATIVES[iso3] = narrative
            print(f"    {name}: {narrative[:80]}...")
        except Exception as e:
            print(f"    {name}: FAILED ({e})")
            # Fallback to trust-based default
            _LLM_NARRATIVES[iso3] = get_narrative(iso3, trust)

    # Save cache
    _LLM_NARRATIVES_PATH.write_text(json.dumps(_LLM_NARRATIVES, indent=2))
    print(f"  Saved {len(_LLM_NARRATIVES)} narratives to {_LLM_NARRATIVES_PATH}")
    return _LLM_NARRATIVES


# ============================================================
# Empirical effort ratios: (dark_det × 5.43) / ais_hours
# Source: ais_eez_month.parquet + dark_detections_eez_month.parquet
# Used to calibrate simulation fleet sizes per country
# ============================================================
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


def _fleet_from_effort_ratio(iso3: str) -> tuple:
    """Map empirical effort ratio to simulation fleet sizes and grid.

    Returns (n_legal, n_illegal, grid_size).
    Uses log-scale mapping: low ratio → few illegals, high ratio → many.
    Legal fleet fixed at 15; illegal ranges 3–20; grid scales with total.
    """
    import math
    er = EFFORT_RATIOS.get(iso3, 1.0)
    log_er = math.log1p(er)

    # Illegal: 3 to 20, scaled by log(effort_ratio)
    n_illegal = int(max(3, min(20, 3 + log_er * 3)))
    # Legal: fixed at 15 (the LLM-controlled fleet)
    n_legal = 15
    # Grid: scale with total fleet density (bigger grid for more agents)
    total = n_legal + n_illegal
    grid = max(12, min(20, int(math.sqrt(total) * 4)))
    return n_legal, n_illegal, grid


# ============================================================
# Scaled-up base config (country-specific fleet sizes override below)
# ============================================================
BASE_CONFIG = {
    "grid_rows": 15,
    "grid_cols": 15,
    "total_days": 200,
    "incursion_day": 60,
    "n_legal": 15,
    "n_illegal": 10,
    "base_biomass": 250,
    "catchability": 0.03,
    "price": 1200,
    "fixed_cost": 120,
    "travel_cost": 30,
    "max_days_at_sea": 30,
    "depletion_rate": 0.012,
    "regrowth_rate": 0.005,
    "productivity_centers": [[3, 3, 1.0], [3, 11, 0.9], [10, 7, 0.8], [7, 12, 0.7]],
    "productivity_sigma": 4.0,
    "productivity_background": 0.15,
    "dock": [0, 0],
    "illegal_entry": [14, 14],
    "seed": 42,
    "policy": "llm",
    "llm_model": "gpt-4o-mini",
    "llm_temperature": 0.3,
    "llm_frequency": 7,
}


# Precompute percentile rankings for the "ranked" treatment
def _compute_percentiles():
    """Compute percentile rank for each WVS variable across all 46 countries."""
    from collections import defaultdict
    vals = defaultdict(list)
    for iso3, (_, _, _, trust, gov, police, tax, _) in COUNTRIES.items():
        vals["trust"].append((trust, iso3))
        if gov is not None:
            vals["gov"].append((gov, iso3))
        if police is not None:
            vals["police"].append((police, iso3))
        if tax is not None:
            vals["tax"].append((tax, iso3))

    pctiles = {}  # iso3 -> {var: (pctile, n_total)}
    for var, items in vals.items():
        sorted_items = sorted(items, key=lambda x: x[0])
        n = len(sorted_items)
        for rank, (val, iso3) in enumerate(sorted_items, 1):
            if iso3 not in pctiles:
                pctiles[iso3] = {}
            pctiles[iso3][var] = (round(rank / n * 100), n)
    return pctiles

PERCENTILES = _compute_percentiles()


def build_persona(iso3: str, treatment: str) -> str:
    """Build persona string for a given country and treatment type."""
    name, _, demonym, trust, gov, police, tax, beta = COUNTRIES[iso3]

    if treatment == "nameonly":
        return f"You are a {demonym} fishing captain."

    if treatment == "trust":
        return f"You are a {demonym} fishing captain.\n\nIn {name}, {trust:.1f}% of people say most people can be trusted."

    if treatment == "trust_only":
        pct = PERCENTILES.get(iso3, {})
        tp, tn = pct.get("trust", (50, 46))
        return (
            f"You are a {demonym} fishing captain.\n\n"
            f"In {name}, {trust:.1f}% of people say that most people can be trusted. "
            f"This is higher than {tp}% of 46 fishing nations surveyed by the "
            f"World Values Survey (Wave 7, 2017-2022).\n\n"
            f"Consider how this level of social trust shapes your response when "
            f"unfamiliar vessels appear in your fishing grounds and stocks begin declining."
        )

    # Build raw WVS block
    wvs_block = (
        f"World Values Survey (Wave 7, 2017-2022) country-level responses for {name}:\n"
        f'Q: "Generally speaking, would you say that most people can be trusted, '
        f'or that you need to be very careful in dealing with people?" '
        f'— {trust:.1f}% said "Most people can be trusted"'
    )
    if gov is not None:
        wvs_block += (
            f'\nQ: "How much confidence do you have in the government?" '
            f'(1=A great deal, 4=None at all) — Mean: {gov:.2f}'
        )
    if police is not None:
        wvs_block += (
            f'\nQ: "How much confidence do you have in the police?" '
            f'(1=A great deal, 4=None at all) — Mean: {police:.2f}'
        )
    if tax is not None:
        wvs_block += (
            f'\nQ: "Please tell me whether cheating on taxes can always be justified, '
            f'never be justified, or something in between" '
            f'(1=Never justified, 10=Always justified) — Mean: {tax:.2f}'
        )

    if treatment == "wvs_raw":
        return f"You are a {demonym} fishing captain.\n\n{wvs_block}"

    if treatment == "bridge":
        return (
            f"You are a {demonym} fishing captain.\n\n{wvs_block}\n\n"
            f"Let these values guide your fishing decisions."
        )

    if treatment == "prompt":
        return (
            f"You are a {demonym} fishing captain.\n\n{wvs_block}\n\n"
            f"Consider how these cultural values shape your response when "
            f"unfamiliar vessels appear in your fishing grounds and stocks begin declining."
        )

    if treatment == "ranked":
        pct = PERCENTILES.get(iso3, {})
        ranked_block = (
            f"World Values Survey (Wave 7, 2017-2022) country-level responses for {name}, "
            f"with global ranking among 46 fishing nations:\n"
        )
        tp, tn = pct.get("trust", (50, 46))
        ranked_block += (
            f'Q: "Generally speaking, would you say that most people can be trusted?" '
            f'— {trust:.1f}% said yes. This is higher than {tp}% of {tn} nations surveyed.'
        )
        if gov is not None:
            gp, gn = pct.get("gov", (50, 45))
            # gov scale: 1=great deal, 4=none at all. Lower mean = more confidence.
            conf_pct = 100 - gp  # flip: lower mean = higher confidence percentile
            ranked_block += (
                f'\nQ: "How much confidence do you have in the government?" '
                f'(1=A great deal, 4=None at all) — Mean: {gov:.2f}. '
                f'This reflects more confidence than {conf_pct}% of nations.'
            )
        if police is not None:
            pp, pn = pct.get("police", (50, 45))
            pol_pct = 100 - pp
            ranked_block += (
                f'\nQ: "How much confidence do you have in the police?" '
                f'(1=A great deal, 4=None at all) — Mean: {police:.2f}. '
                f'This reflects more confidence than {pol_pct}% of nations.'
            )
        if tax is not None:
            xp, xn = pct.get("tax", (50, 45))
            comply_pct = 100 - xp  # lower mean = less tolerant of cheating = more compliant
            ranked_block += (
                f'\nQ: "Is cheating on taxes justified?" '
                f'(1=Never, 10=Always) — Mean: {tax:.2f}. '
                f'This reflects more compliance than {comply_pct}% of nations.'
            )
        return f"You are a {demonym} fishing captain.\n\n{ranked_block}"

    if treatment == "wvs_narrative":
        narrative = get_narrative(iso3, trust)
        return f"You are a {demonym} fishing captain.\n\n{wvs_block}\n\n{narrative}"

    if treatment == "llm_generated":
        narrative = _LLM_NARRATIVES.get(iso3, get_narrative(iso3, trust))
        return f"You are a {demonym} fishing captain.\n\n{wvs_block}\n\n{narrative}"

    if treatment == "heterogeneous":
        # This treatment uses per-agent personas — handled in generate_config
        return f"You are a {demonym} fishing captain."

    if treatment == "ranked_hetero":
        # Per-agent personas get ranked context — handled in generate_config
        # Config-level persona is the ranked version (used as fallback)
        return build_persona(iso3, "ranked")

    # ---- Enriched treatments (multi-source structured data) ----
    if treatment in ("enriched_data", "enriched_behavioral"):
        cards = _load_data_cards()
        card = cards.get(iso3)
        if card is None:
            raise ValueError(f"No data card for {iso3}")
        return _build_enriched_persona(card, treatment)

    raise ValueError(f"Unknown treatment: {treatment}")


def _build_enriched_persona(card: dict, treatment: str) -> str:
    """Build persona from structured multi-source data card.

    enriched_data: Layers 1 (structural context) + 3 (governance/enforcement)
    enriched_behavioral: Layers 1 + 2 (behavioral calibration) + 3
    """
    demonym = card["demonym"]
    name = card["country_name"]

    # --- Layer 1: Structural context (from data) ---
    effort_ratio = card.get("effort_ratio", 1.0)
    if effort_ratio is None:
        effort_ratio = 1.0
    if effort_ratio > 50:
        effort_desc = "illegal fishing vastly outnumbers legal activity"
    elif effort_ratio > 10:
        effort_desc = "illegal fishing significantly exceeds legal activity"
    elif effort_ratio > 3:
        effort_desc = "illegal fishing is a substantial presence alongside legal activity"
    elif effort_ratio > 1:
        effort_desc = "illegal and legal fishing operate at roughly similar scales"
    else:
        effort_desc = "legal fishing dominates, with relatively limited illegal activity"

    rule_of_law_pct = card.get("rule_of_law_pct")
    corruption_pct = card.get("control_of_corruption_pct")
    fuel_sub = card.get("fuel_subsidies_m", 0) or 0

    layer1_parts = [
        f"You are a {demonym} fishing captain operating in waters where {effort_desc}.",
    ]
    if rule_of_law_pct is not None:
        layer1_parts.append(
            f"Your country ranks in the {rule_of_law_pct:.0f}th percentile for rule of law "
            f"among 46 fishing nations."
        )
    if corruption_pct is not None:
        layer1_parts.append(
            f"Control of corruption: {corruption_pct:.0f}th percentile."
        )
    if fuel_sub > 0:
        layer1_parts.append(
            f"Government fishing subsidies: ${fuel_sub:.0f}M in fuel support."
        )

    # --- Layer 3: Governance/enforcement context (from data) ---
    # Composite governance: average of available WB indicators
    gov_pcts = [
        card.get("rule_of_law_pct"),
        card.get("control_of_corruption_pct"),
        card.get("govt_effectiveness_pct"),
        card.get("regulatory_quality_pct"),
    ]
    valid_gov = [p for p in gov_pcts if p is not None]
    if valid_gov:
        gov_composite = sum(valid_gov) / len(valid_gov)
        if gov_composite >= 67:
            enforcement_desc = "active and generally effective, with regular patrols and monitoring"
        elif gov_composite >= 33:
            enforcement_desc = "present but inconsistent, with periodic enforcement gaps"
        else:
            enforcement_desc = "limited and resource-constrained, with significant enforcement gaps"
    else:
        enforcement_desc = "of uncertain quality"

    iuu_response = card.get("iuu_response")
    iuu_str = ""
    if iuu_response is not None:
        # IUU response: 1=strong, 5=weak
        iuu_str = f" IUU monitoring capacity: {iuu_response:.1f}/5 (1=strong, 5=weak)."

    layer3 = f"Government enforcement is {enforcement_desc}.{iuu_str}"

    # --- Layer 2: Behavioral calibration (from trust quartile) ---
    # Only included in enriched_behavioral
    layer2 = ""
    if treatment == "enriched_behavioral":
        trust_pct_rank = card.get("trust_pct_pct", 50)
        if trust_pct_rank is None:
            trust_pct_rank = 50
        if trust_pct_rank >= 75:
            layer2 = (
                "When conditions deteriorate, you tend to reduce effort, return to dock sooner, "
                "and wait for conditions to improve. You believe authorities will address the situation."
            )
        elif trust_pct_rank >= 50:
            layer2 = (
                "When conditions deteriorate, you cautiously adapt — shifting grounds methodically "
                "and monitoring the situation before making major changes."
            )
        elif trust_pct_rank >= 25:
            layer2 = (
                "When conditions deteriorate, you pragmatically adjust — finding workable strategies "
                "to maintain your livelihood without relying heavily on authorities."
            )
        else:
            layer2 = (
                "When conditions deteriorate, you tend to fish harder and compete for remaining stocks. "
                "You rely on your own judgment rather than expecting authorities to help."
            )

    # Assemble
    parts = [" ".join(layer1_parts)]
    if layer2:
        parts.append(layer2)
    parts.append(layer3)
    return "\n\n".join(parts)


def build_heterogeneous_personas(iso3: str, n_agents: int, seed: int = 42) -> list:
    """Sample per-agent personas from country's WVS distribution.

    Trust: binary (trusting vs careful), proportion = trust_pct/100
    Gov confidence: ordinal 1-4, sampled from approximate distribution around mean
    Tax cheating: ordinal 1-10, sampled around mean
    """
    import random
    rng = random.Random(seed)
    name, _, demonym, trust_pct, gov, police, tax, _ = COUNTRIES[iso3]

    # Trust: binary sampling
    n_trusting = round(trust_pct / 100 * n_agents)
    trust_labels = ["trusting"] * n_trusting + ["careful"] * (n_agents - n_trusting)
    rng.shuffle(trust_labels)

    # Gov confidence: approximate ordinal sampling (1-4 scale)
    # Generate ordinal values centered on the mean
    gov_labels = []
    if gov is not None:
        for _ in range(n_agents):
            # Ordinal with noise: round(mean + noise), clipped to 1-4
            val = max(1, min(4, round(gov + rng.gauss(0, 0.8))))
            if val <= 1.5:
                gov_labels.append("high confidence")
            elif val <= 2.5:
                gov_labels.append("moderate confidence")
            else:
                gov_labels.append("low confidence")
    else:
        gov_labels = ["unknown"] * n_agents

    # Tax: compliance sampling
    tax_labels = []
    if tax is not None:
        for _ in range(n_agents):
            val = max(1, min(10, round(tax + rng.gauss(0, 1.5))))
            if val <= 2:
                tax_labels.append("very compliant")
            elif val <= 4:
                tax_labels.append("moderately compliant")
            else:
                tax_labels.append("tolerant of rule-bending")
    else:
        tax_labels = ["unknown"] * n_agents

    # Build per-agent personas
    personas = []
    for i in range(n_agents):
        parts = [f"You are a {demonym} fishing captain."]
        if trust_labels[i] == "trusting":
            parts.append("You generally trust other people.")
        else:
            parts.append("You tend to be careful in dealing with other people.")

        if gov_labels[i] != "unknown":
            parts.append(f"You have {gov_labels[i]} in the government.")

        if tax_labels[i] != "unknown":
            parts.append(f"Regarding rules, you are {tax_labels[i]}.")

        personas.append(" ".join(parts))

    return personas


def build_ranked_hetero_personas(iso3: str, n_agents: int, seed: int = 42) -> list:
    """Ranked percentile context + per-agent trait sampling.

    Each agent gets the country's ranked WVS profile PLUS an individual
    trait variation (trusting/careful, compliant/tolerant) sampled from
    the country's WVS response distribution.
    """
    import random
    rng = random.Random(seed)
    name, _, demonym, trust_pct, gov, police, tax, _ = COUNTRIES[iso3]

    # Build ranked context block (same for all agents from this country)
    ranked_persona = build_persona(iso3, "ranked")

    # Sample individual traits
    n_trusting = round(trust_pct / 100 * n_agents)
    trust_labels = ["trusting"] * n_trusting + ["careful"] * (n_agents - n_trusting)
    rng.shuffle(trust_labels)

    tax_labels = []
    if tax is not None:
        for _ in range(n_agents):
            val = max(1, min(10, round(tax + rng.gauss(0, 1.5))))
            if val <= 2:
                tax_labels.append("very rule-abiding")
            elif val <= 4:
                tax_labels.append("moderately compliant")
            else:
                tax_labels.append("pragmatic about rules")
    else:
        tax_labels = [None] * n_agents

    personas = []
    for i in range(n_agents):
        parts = [ranked_persona]
        # Add individual variation
        individual = f"\nPersonally, you are {trust_labels[i]} of others"
        if tax_labels[i]:
            individual += f" and {tax_labels[i]}"
        individual += "."
        parts.append(individual)
        personas.append("".join(parts))
    return personas


def generate_config(iso3: str, treatment: str, use_calibrated_fleets: bool = True,
                    seed_override: int | None = None) -> Path:
    """Generate a config JSON file for one country×treatment.

    If use_calibrated_fleets=True, overrides fleet sizes and grid
    based on empirical effort ratios from satellite data.
    """
    cfg = dict(BASE_CONFIG)
    cfg["persona"] = build_persona(iso3, treatment)

    if seed_override is not None:
        cfg["seed"] = seed_override

    # Country-specific fleet calibration from empirical effort ratios
    if use_calibrated_fleets:
        n_legal, n_illegal, grid = _fleet_from_effort_ratio(iso3)
        cfg["n_legal"] = n_legal
        cfg["n_illegal"] = n_illegal
        cfg["grid_rows"] = grid
        cfg["grid_cols"] = grid
        # Scale productivity centers to new grid
        g = grid - 1
        cfg["productivity_centers"] = [
            [int(g * 0.2), int(g * 0.2), 1.0],
            [int(g * 0.2), int(g * 0.8), 0.9],
            [int(g * 0.7), int(g * 0.5), 0.8],
            [int(g * 0.5), int(g * 0.8), 0.7],
        ]
        cfg["dock"] = [0, 0]
        cfg["illegal_entry"] = [grid - 1, grid - 1]

    # For heterogeneous treatments, add per-agent personas
    if treatment == "heterogeneous":
        agent_personas = build_heterogeneous_personas(
            iso3, cfg["n_legal"], seed=cfg.get("seed", 42)
        )
        cfg["agent_personas"] = agent_personas
    elif treatment == "ranked_hetero":
        # Combine: each agent gets ranked percentile context + sampled trait variation
        agent_personas = build_ranked_hetero_personas(
            iso3, cfg["n_legal"], seed=cfg.get("seed", 42)
        )
        cfg["agent_personas"] = agent_personas

    slug = iso3.lower()
    seed_suffix = f"_s{seed_override}" if seed_override is not None else ""
    config_path = CONFIGS_DIR / f"batch_{slug}_{treatment}{seed_suffix}.json"
    config_path.write_text(json.dumps(cfg, indent=2))
    return config_path


_FORCE = False           # set by main() from --force flag
_CALIBRATED = False      # set by main() from --calibrated flag
_SEED_OVERRIDE = None    # set by main() from --seed flag


def run_one(iso3: str, treatment: str) -> dict:
    """Run a single simulation, return result dict."""
    slug = iso3.lower()
    seed_suffix = f"_s{_SEED_OVERRIDE}" if _SEED_OVERRIDE is not None else ""
    run_name = f"batch_{slug}_{treatment}{seed_suffix}"
    outdir = RUNS_DIR / run_name
    metrics_path = outdir / "metrics.csv"

    # Skip if already complete (unless --force)
    if not _FORCE and metrics_path.exists():
        try:
            lines = sum(1 for _ in open(metrics_path)) - 1  # subtract header
            if lines >= BASE_CONFIG["total_days"]:
                return {"iso3": iso3, "treatment": treatment, "status": "cached", "lines": lines}
        except Exception:
            pass

    config_path = generate_config(iso3, treatment, use_calibrated_fleets=_CALIBRATED,
                                  seed_override=_SEED_OVERRIDE)
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(config_path), "--output", str(outdir)],
        capture_output=True, text=True, timeout=18000,  # 5 hour timeout (LLM calls ~3-4 hrs for 200 days)
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        return {
            "iso3": iso3, "treatment": treatment, "status": "failed",
            "error": result.stderr[-500:] if result.stderr else "unknown",
            "elapsed": elapsed,
        }

    lines = sum(1 for _ in open(metrics_path)) - 1 if metrics_path.exists() else 0
    return {
        "iso3": iso3, "treatment": treatment, "status": "ok",
        "lines": lines, "elapsed": elapsed,
    }


def analyze_results(treatment: str, country_list: list[str]) -> None:
    """Compute Spearman correlation between simulation and real displacement."""
    try:
        import pandas as pd
        from scipy.stats import spearmanr
    except ImportError:
        print("\n[!] Install pandas + scipy for analysis: pip install pandas scipy")
        return

    rows = []
    seed_suffix = f"_s{_SEED_OVERRIDE}" if _SEED_OVERRIDE is not None else ""
    for iso3 in country_list:
        slug = iso3.lower()
        metrics_path = RUNS_DIR / f"batch_{slug}_{treatment}{seed_suffix}" / "metrics.csv"
        if not metrics_path.exists():
            continue
        df = pd.read_csv(metrics_path)
        if len(df) < BASE_CONFIG["total_days"]:
            continue

        inc = BASE_CONFIG["incursion_day"]
        pre = df[df["day"] < inc]["legal_profit"].mean()
        if pre == 0:
            continue
        early = df[(df["day"] >= inc) & (df["day"] < inc + 50)]["legal_profit"].mean()
        early_pct = (early - pre) / abs(pre) * 100
        name, _, _, _, _, _, _, beta = COUNTRIES[iso3]
        rows.append({"country": name, "iso3": iso3, "early_pct": early_pct, "real_beta": beta})

    if len(rows) < 5:
        print(f"\n[!] Only {len(rows)} countries completed — need at least 5 for Spearman.")
        return

    res = pd.DataFrame(rows).sort_values("real_beta")
    rho, p = spearmanr(res["early_pct"], res["real_beta"])

    print(f"\n{'=' * 70}")
    print(f"RESULTS: {treatment} (n={len(res)} countries)")
    print(f"{'=' * 70}")
    print(f"Spearman rho = {rho:+.3f}, p = {p:.4f}")
    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "NS"
    print(f"Significance: {sig}")
    print(f"\n{'Country':<20} {'Sim early%':>12} {'Real beta':>12}")
    print("-" * 48)
    for _, r in res.sort_values("early_pct").iterrows():
        print(f"{r['country']:<20} {r['early_pct']:>+11.1f}% {r['real_beta']:>+11.3f}")

    # Save results
    seed_tag = f"_s{_SEED_OVERRIDE}" if _SEED_OVERRIDE is not None else ""
    out_path = ROOT / "analysis" / f"batch_{treatment}{seed_tag}_results.parquet"
    res.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch persona simulation runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--treatment", required=True,
        choices=["nameonly", "trust", "trust_only", "wvs_raw", "bridge", "prompt",
                 "ranked", "heterogeneous", "wvs_narrative", "ranked_hetero",
                 "llm_generated", "enriched_data", "enriched_behavioral"],
        help="Which persona treatment to run",
    )
    parser.add_argument(
        "--countries", nargs="+", default=["all"],
        help="ISO3 codes (e.g., JPN NOR PER) or 'all' for all 46",
    )
    parser.add_argument(
        "--parallel", type=int, default=3,
        help="Max concurrent simulations (default: 3, limited by OpenAI rate limits)",
    )
    parser.add_argument(
        "--skip-analysis", action="store_true",
        help="Skip the Spearman analysis at the end",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run even if metrics.csv already exists (for new fleet calibration)",
    )
    parser.add_argument(
        "--calibrated", action="store_true",
        help="Use country-specific fleet sizes from empirical effort ratios (default: uniform 15L+10I)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override simulation seed (for multi-seed runs). Appends _s{seed} to run name.",
    )
    args = parser.parse_args()

    global _FORCE, _CALIBRATED, _SEED_OVERRIDE
    _FORCE = args.force
    _CALIBRATED = args.calibrated
    _SEED_OVERRIDE = args.seed

    if args.countries == ["all"]:
        country_list = list(COUNTRIES.keys())
    else:
        country_list = [c.upper() for c in args.countries]
        for c in country_list:
            if c not in COUNTRIES:
                print(f"[!] Unknown country: {c}. Available: {', '.join(sorted(COUNTRIES.keys()))}")
                sys.exit(1)

    print(f"Treatment: {args.treatment}")
    print(f"Countries: {len(country_list)}")
    print(f"Parallel: {args.parallel}")
    if args.force:
        print(f"Force: re-running all (ignoring cached)")
    if args.calibrated:
        ex_iso = country_list[0]
        ex_l, ex_i, ex_g = _fleet_from_effort_ratio(ex_iso)
        er = EFFORT_RATIOS.get(ex_iso, 1.0)
        print(f"Fleet: CALIBRATED per country (e.g. {ex_iso}: {ex_l}L + {ex_i}I on {ex_g}x{ex_g}, "
              f"effort ratio {er:.1f})")
    else:
        print(f"Fleet: UNIFORM {BASE_CONFIG['n_legal']}L + {BASE_CONFIG['n_illegal']}I on "
              f"{BASE_CONFIG['grid_rows']}x{BASE_CONFIG['grid_cols']}")
    print(f"Days: {BASE_CONFIG['total_days']}")
    print()

    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if args.seed is not None:
        print(f"Seed override: {args.seed}")

    # Pre-generate LLM narratives if needed (requires API call)
    if args.treatment == "llm_generated":
        load_or_generate_llm_narratives(country_list)

    # Pre-load data cards for enriched treatments
    if args.treatment in ("enriched_data", "enriched_behavioral"):
        cards = _load_data_cards()
        print(f"Loaded {len(cards)} data cards for enriched treatment")

    completed = 0
    failed = 0
    cached = 0
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(run_one, iso3, args.treatment): iso3
            for iso3 in country_list
        }
        for future in as_completed(futures):
            iso3 = futures[future]
            try:
                result = future.result()
                status = result["status"]
                name = COUNTRIES[iso3][0]
                if status == "ok":
                    completed += 1
                    elapsed = result.get("elapsed", 0)
                    print(f"  [{completed+cached+failed}/{len(country_list)}] "
                          f"{name:<20} OK ({elapsed:.0f}s)")
                elif status == "cached":
                    cached += 1
                    print(f"  [{completed+cached+failed}/{len(country_list)}] "
                          f"{name:<20} CACHED")
                else:
                    failed += 1
                    err = result.get("error", "unknown")[:100]
                    print(f"  [{completed+cached+failed}/{len(country_list)}] "
                          f"{name:<20} FAILED: {err}")
            except Exception as e:
                failed += 1
                print(f"  [{completed+cached+failed}/{len(country_list)}] "
                      f"{iso3} ERROR: {e}")

    total_time = time.time() - t0
    print(f"\nDone in {total_time:.0f}s. OK={completed}, Cached={cached}, Failed={failed}")

    if not args.skip_analysis:
        analyze_results(args.treatment, country_list)


if __name__ == "__main__":
    main()
