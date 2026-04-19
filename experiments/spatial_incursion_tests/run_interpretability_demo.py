#!/usr/bin/env python3
"""Interpretability demo: run a single policy scenario and display the full
4-agent reasoning chain.

Usage:
    python3 experiments/spatial_incursion_tests/run_interpretability_demo.py

Shows the complete reasoning chain for 3 representative scenarios:
  1. fuel_subsidy_china — structural-economic (correct: decrease)
  2. psma_ratification — institutional-diplomatic (correct: null)
  3. enforcement_deployment — enforcement-operational (correct: decrease)

Each scenario displays all 4 agent responses (Legal Fisher, IUU Operator,
Enforcement Commander, Policy Analyst) with full reasoning text.
"""

from __future__ import annotations
import sys
from pathlib import Path

# Add parent dirs to path
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from comprehensive_validation import (
    COUNTRY_EEZ_MAP,
    VALIDATION_SCENARIOS,
    HARD_SCENARIOS,
    BLIND_SCENARIOS,
    _load_eez_profile,
    _format_profile_text,
    _run_llm_simulation,
    _call_llm,
    _get_api_for_provider,
)


def get_api_client():
    """Get API client using the same env loading as comprehensive_validation."""
    client, prov = _get_api_for_provider("openai")
    if client is None:
        client, prov = _get_api_for_provider("anthropic")
    if client is None:
        print("ERROR: No API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env")
        sys.exit(1)
    return client, prov


def run_single_scenario_verbose(client, prov, scenario_dict):
    """Run a scenario and return full agent chain with reasoning."""
    sc = scenario_dict
    scenario_text = sc["scenario"]
    eez_name = sc.get("eez_name", "Global average")

    # Load EEZ profile
    eez_id = sc.get("eez_id")
    if eez_id is None:
        # Try to resolve from scenario text
        text_lower = scenario_text.lower()
        for country, eid in sorted(COUNTRY_EEZ_MAP.items(), key=lambda x: len(x[0]), reverse=True):
            if country in text_lower:
                eez_id = eid
                break

    if eez_id:
        profile = _load_eez_profile(eez_id)
    else:
        profile = {}

    if not profile:
        # Minimal fallback profile
        profile = {
            "eez_id": eez_id or 0,
            "n_cells": 1000,
            "n_months": 96,
            "mean_dfi": 0.5,
            "mean_sar": 0.001,
            "mean_z_sar": 0.0,
            "mean_z_viirs": 0.0,
            "mean_z_s2": 0.0,
            "dfi_trend": "stable",
            "surge_frac": 0.5,
            "chinese_share": 0.1,
            "chinese_hours": 0,
            "lat_center": 0,
            "total_catch_annual": 0,
            "total_rev_annual": 0,
            "iuu_rev_annual": 0,
            "tier1": False,
            "displacement_beta": None,
            "displacement_t": None,
            "displacement_p": None,
        }

    profile_text = _format_profile_text(profile, eez_name)

    # Run the full 4-agent simulation
    result = _run_llm_simulation(client, prov, scenario_text, eez_name, profile_text)

    return result, profile_text


def print_agent_chain(scenario_dict, result, profile_text):
    """Pretty-print the full agent reasoning chain."""
    sc = scenario_dict
    truth = sc["ground_truth"]

    print("\n" + "=" * 80)
    print(f"SCENARIO: {sc['id']}")
    print(f"  Text: {sc['scenario']}")
    print(f"  Ground truth: {truth['direction']} ({truth['magnitude_pct']:+.0f}%)")
    print("=" * 80)

    # Agent 1: Legal Fisher
    lf = result["legal_fisher"]
    print(f"\n--- AGENT 1: Legal Fishing Captain ---")
    print(f"  Action:    {lf['action']}")
    print(f"  Magnitude: {lf['magnitude']:+.0f}%")
    print(f"  Reasoning: {lf['reasoning']}")

    # Agent 2: IUU Operator
    iuu = result["iuu_operator"]
    print(f"\n--- AGENT 2: IUU Operator ---")
    print(f"  Action:    {iuu['action']}")
    print(f"  Magnitude: {iuu['magnitude']:+.0f}%")
    print(f"  Reasoning: {iuu['reasoning']}")

    # Agent 3: Enforcement Commander
    enf = result["enforcement"]
    print(f"\n--- AGENT 3: Enforcement Commander ---")
    print(f"  Patrol change: {enf['patrol_change']:+.0f}%")
    print(f"  Capacity gap:  {enf['capacity_gap']}")
    print(f"  Reasoning:     {enf['reasoning']}")

    # Agent 4: Policy Analyst (synthesizer)
    an = result["analyst"]
    print(f"\n--- AGENT 4: Policy Analyst (Synthesizer) ---")
    print(f"  Direction: {an['direction']}")
    print(f"  Magnitude: {an['magnitude']:+.1f}%")
    print(f"  Reasoning: {an['reasoning']}")

    # Verdict
    predicted_dir = result["direction"]
    truth_dir = truth["direction"]
    correct = predicted_dir == truth_dir
    print(f"\n--- VERDICT ---")
    print(f"  Predicted: {predicted_dir} ({result['predicted_pct']:+.1f}%)")
    print(f"  Truth:     {truth_dir} ({truth['magnitude_pct']:+.0f}%)")
    print(f"  Correct:   {'YES' if correct else 'NO'}")
    print("=" * 80)

    return correct


def main():
    # Select 3 representative scenarios from VALIDATION_SCENARIOS
    all_scenarios = VALIDATION_SCENARIOS + HARD_SCENARIOS + BLIND_SCENARIOS
    target_ids = ["fuel_subsidy_china", "psma_west_africa", "sierra_leone_patrols"]
    scenarios = [s for s in all_scenarios if s["id"] in target_ids]

    if not scenarios:
        print("ERROR: Could not find target scenarios in VALIDATION_SCENARIOS")
        sys.exit(1)

    client, prov = get_api_client()

    print("AGENT INTERPRETABILITY DEMO")
    print("Showing full 4-agent reasoning chain for 3 representative scenarios")
    print(f"Each scenario makes 4 API calls (3 stakeholders + 1 analyst)")

    correct_count = 0
    for sc in scenarios:
        result, profile_text = run_single_scenario_verbose(client, prov, sc)
        ok = print_agent_chain(sc, result, profile_text)
        if ok:
            correct_count += 1

    print(f"\n\nSUMMARY: {correct_count}/{len(scenarios)} correct")


if __name__ == "__main__":
    main()
