#!/usr/bin/env python3
"""Classify EEZs into displacement archetypes and run matched ABM scenarios.

The three archetypes (from the case studies):
  1. PARTITION (Chile): Large EEZ, illegal fleet offshore, legal fleet coastal.
     Minimal spatial overlap. Legal fleet loses peripheral grounds.
  2. DEPLETION (Guinea): Compact EEZ, both fleets in same waters.
     High overlap, heavy stock depletion, resource degradation.
  3. OVERWHELM (Philippines): Small EEZ, illegal fleet vastly outnumbers legal.
     Legal fleet compressed to near-dock cells.

Classification uses empirical features from the country data cards.

Usage:
  python archetype_classifier.py --output analysis/archetype_classifications.json
  python archetype_classifier.py --country NGA  # classify and run one country
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

from policy_sandbox import load_country_card, country_to_baseline_config


# --- Archetype definitions ---

# Each archetype maps to a characteristic ABM configuration.
# These are calibrated to the case study prototypes, not individual countries.

ARCHETYPE_CONFIGS = {
    "partition": {
        # Chile-type: large grid, moderate illegal fleet, spread out
        "grid_rows": 18,
        "grid_cols": 18,
        "n_legal": 15,
        "n_illegal": 10,
        "productivity_centers": [[14, 14, 0.9], [12, 16, 0.8], [16, 10, 0.7]],
        "productivity_sigma": 4.0,
        "description": "Large waters, spatial partition between fleets",
    },
    "depletion": {
        # Guinea-type: compact grid, similar fleet sizes, heavy overlap
        "grid_rows": 12,
        "grid_cols": 12,
        "n_legal": 12,
        "n_illegal": 10,
        "productivity_centers": [[8, 8, 0.9], [6, 10, 0.8]],
        "productivity_sigma": 3.0,
        "description": "Compact waters, heavy overlap, resource degradation",
    },
    "overwhelm": {
        # Philippines-type: small grid, illegal fleet outnumbers legal
        "grid_rows": 10,
        "grid_cols": 10,
        "n_legal": 8,
        "n_illegal": 20,
        "productivity_centers": [[7, 7, 0.9], [8, 5, 0.7]],
        "productivity_sigma": 2.5,
        "description": "Small waters, illegal fleet dominates",
    },
}


def classify_country(card: dict) -> Tuple[str, dict]:
    """Classify a country into a displacement archetype.

    Decision rules (based on empirical patterns from case studies):
      - effort_ratio > 5.0 → OVERWHELM (illegal fleet dominates)
      - effort_ratio < 1.0 AND rule_of_law_pct > 50 → PARTITION (organized, large waters)
      - else → DEPLETION (compact, overlapping, degraded)

    The effort_ratio is the primary discriminator: it captures the
    fleet size asymmetry that distinguishes the three archetypes.
    """
    effort_ratio = card.get("effort_ratio") or 1.0
    rule_of_law_pct = card.get("rule_of_law_pct") or 50
    sar_dark_rate = card.get("sar_dark_rate") or 0.005

    features = {
        "effort_ratio": effort_ratio,
        "rule_of_law_pct": rule_of_law_pct,
        "sar_dark_rate": sar_dark_rate,
    }

    if effort_ratio > 5.0:
        archetype = "overwhelm"
        reason = f"Effort ratio {effort_ratio:.1f} >> 5.0: illegal fleet dominates"
    elif effort_ratio < 1.0 and rule_of_law_pct > 50:
        archetype = "partition"
        reason = f"Effort ratio {effort_ratio:.1f} < 1.0, rule of law {rule_of_law_pct:.0f}th pct: organized, large waters"
    elif effort_ratio < 1.0:
        archetype = "depletion"
        reason = f"Effort ratio {effort_ratio:.1f} < 1.0, weak governance: compact overlap"
    else:
        archetype = "depletion"
        reason = f"Effort ratio {effort_ratio:.1f} in 1-5 range: moderate overlap and degradation"

    return archetype, {"features": features, "reason": reason}


def archetype_to_config(archetype: str, card: dict, seed: int = 42) -> dict:
    """Build ABM config from archetype template + country-specific adjustments."""
    template = dict(ARCHETYPE_CONFIGS[archetype])
    description = template.pop("description")

    # Start with archetype template
    cfg = {
        "total_days": 200,
        "incursion_day": 60,
        "base_biomass": 250,
        "catchability": 0.03,
        "price": 1200,
        "fixed_cost": 120,
        "travel_cost": 30,
        "max_days_at_sea": 30,
        "depletion_rate": 0.012,
        "regrowth_rate": 0.005,
        "seed": seed,
        "policy": "greedy",
        "dock": [0, 0],
        "productivity_background": 0.15,
        "_label": f"{archetype}_{card['iso3']}",
        "_archetype": archetype,
        "_archetype_description": description,
    }
    cfg.update(template)
    cfg["illegal_entry"] = [cfg["grid_rows"] - 1, cfg["grid_cols"] - 1]

    # Country-specific adjustments to fleet sizes based on effort ratio
    effort_ratio = card.get("effort_ratio", 1.0)
    if archetype == "overwhelm":
        # Scale illegal fleet by log of effort ratio
        cfg["n_illegal"] = max(15, min(25, int(math.log1p(effort_ratio) * 4)))
    elif archetype == "partition":
        # Moderate illegal fleet
        cfg["n_illegal"] = max(5, min(12, int(math.log1p(effort_ratio) * 5)))

    return cfg


def classify_all(cards_path: Path = None) -> Dict[str, dict]:
    """Classify all countries in the data cards."""
    if cards_path is None:
        cards_path = Path(__file__).parent / "country_data_cards.json"
    cards = json.loads(cards_path.read_text())

    results = {}
    counts = {"partition": 0, "depletion": 0, "overwhelm": 0}

    for iso3, card in sorted(cards.items()):
        archetype, info = classify_country(card)
        counts[archetype] += 1
        results[iso3] = {
            "country_name": card["country_name"],
            "archetype": archetype,
            "reason": info["reason"],
            "features": info["features"],
        }

    return results, counts


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Classify EEZs into displacement archetypes")
    parser.add_argument("--country", type=str, default=None,
                        help="Classify and run single country (ISO3)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output path for classification results")
    parser.add_argument("--list-all", action="store_true",
                        help="List all classifications")
    args = parser.parse_args()

    if args.country:
        card = load_country_card(args.country.upper())
        archetype, info = classify_country(card)
        print(f"{card['country_name']} ({card['iso3']}): {archetype.upper()}")
        print(f"  Reason: {info['reason']}")
        print(f"  Features: {json.dumps(info['features'], indent=4)}")

        cfg = archetype_to_config(archetype, card)
        print(f"\n  ABM config:")
        print(f"    Grid: {cfg['grid_rows']}x{cfg['grid_cols']}")
        print(f"    Fleet: {cfg['n_legal']} legal + {cfg['n_illegal']} illegal")
        print(f"    Archetype: {cfg['_archetype_description']}")

    elif args.list_all:
        results, counts = classify_all()
        print(f"Classification summary: {json.dumps(counts)}")
        print()
        for archetype in ["partition", "depletion", "overwhelm"]:
            countries = [f"{r['country_name']}" for iso3, r in results.items()
                         if r["archetype"] == archetype]
            print(f"{archetype.upper()} ({len(countries)}):")
            for c in countries:
                print(f"  - {c}")
            print()

    if args.output:
        results, counts = classify_all()
        output_data = {"counts": counts, "classifications": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output_data, indent=2))
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
