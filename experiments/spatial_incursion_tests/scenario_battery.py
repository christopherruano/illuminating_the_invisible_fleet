#!/usr/bin/env python3
"""Counterfactual scenario battery for IUU policy evaluation.

Runs a systematic grid of policy interventions for a given country,
producing a comparison table of displacement reduction, fishery health,
and cost-effectiveness across all scenarios.

This is the computational backbone for the "policy sandbox" argument:
a developing country's fisheries ministry can see, for their specific
configuration, which combination of interventions performs best.

Usage:
  python scenario_battery.py --country NGA --seeds 3
  python scenario_battery.py --country PER --seeds 5 --output results/peru_battery

The battery tests 5 policy dimensions independently + key combinations:
  1. MPA placement (4 strategies × 3 coverage levels)
  2. Enforcement intensity (0-5 patrol boats × 4 strategies)
  3. PSMA port closure (0%, 50%, 100%)
  4. Fuel subsidy reform (subsidized, partial, none)
  5. Information access (0%, 25%, 50%, 100%)
  6. Key combinations (MPA+enforcement, info+PSMA, full package)
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import List, Dict, Any

from policy_sandbox import (
    load_country_card,
    country_to_baseline_config,
    apply_policy_params,
    _load_metrics,
)
from run_minimal import MinimalSim


# --- Scenario definitions ---

def build_scenario_grid() -> List[Dict[str, Any]]:
    """Build the full grid of policy scenarios to test.

    Returns list of (label, params) dicts. Each scenario modifies
    only the relevant policy lever(s), leaving others at baseline.
    """
    scenarios = []

    # 0. Baseline (no intervention)
    scenarios.append({"label": "baseline", "params": {}})

    # 1. MPA — strategy × coverage
    for strategy in ["productivity", "boundary", "random"]:
        for frac in [0.10, 0.20, 0.30]:
            scenarios.append({
                "label": f"mpa_{strategy}_{int(frac*100)}pct",
                "params": {"mpa_strategy": strategy, "mpa_fraction": frac},
            })

    # 2. Enforcement — n_patrols × strategy
    for n in [1, 3, 5]:
        for strat in ["random", "hotspot", "adaptive"]:
            scenarios.append({
                "label": f"enforce_{n}boats_{strat}",
                "params": {
                    "n_patrols": n,
                    "patrol_strategy": strat,
                    "patrol_detection_prob": 0.6,
                    "patrol_penalty": "eject",
                },
            })

    # 3. PSMA port closure
    for frac in [0.5, 1.0]:
        scenarios.append({
            "label": f"psma_{int(frac*100)}pct",
            "params": {
                "psma_closed_fraction": frac,
                "illegal_max_hold": 80,
            },
        })

    # 4. Fuel subsidy reform
    for cost, label in [(45, "partial_reform"), (60, "half_subsidy"), (120, "no_subsidy")]:
        scenarios.append({
            "label": f"fuel_{label}",
            "params": {"illegal_travel_cost": cost},
        })

    # 5. Information access (satellite data sharing)
    for prob in [0.25, 0.50, 0.75, 1.0]:
        scenarios.append({
            "label": f"info_{int(prob*100)}pct",
            "params": {"info_detection_prob": prob},
        })

    # 6. Key combinations
    scenarios.append({
        "label": "combo_mpa_enforce",
        "params": {
            "mpa_strategy": "productivity", "mpa_fraction": 0.15,
            "n_patrols": 3, "patrol_strategy": "mpa",
            "patrol_detection_prob": 0.6, "patrol_penalty": "eject",
        },
    })
    scenarios.append({
        "label": "combo_info_psma",
        "params": {
            "info_detection_prob": 0.5,
            "psma_closed_fraction": 1.0, "illegal_max_hold": 80,
        },
    })
    scenarios.append({
        "label": "combo_full_package",
        "params": {
            "mpa_strategy": "productivity", "mpa_fraction": 0.15,
            "n_patrols": 3, "patrol_strategy": "mpa",
            "patrol_detection_prob": 0.6, "patrol_penalty": "eject",
            "psma_closed_fraction": 1.0, "illegal_max_hold": 80,
            "illegal_travel_cost": 60,
            "info_detection_prob": 0.5,
        },
    })

    return scenarios


def run_single_scenario(base_cfg: dict, scenario: dict, outdir: Path) -> dict:
    """Run one scenario and return metrics summary."""
    policy_cfg = apply_policy_params(base_cfg, scenario["params"])
    policy_cfg["_label"] = scenario["label"]

    sdir = outdir / scenario["label"]
    sdir.mkdir(parents=True, exist_ok=True)

    sim = MinimalSim(policy_cfg, sdir)
    sim.run()

    metrics = _load_metrics(sdir / "metrics.csv")
    incursion_day = base_cfg["incursion_day"]

    pre = [m for m in metrics if m["day"] < incursion_day]
    post = [m for m in metrics if m["day"] >= incursion_day + 10]

    pre_profit = statistics.mean(m["legal_profit"] for m in pre) if pre else 0
    post_profit = statistics.mean(m["legal_profit"] for m in post) if post else 0
    pct_change = ((post_profit - pre_profit) / abs(pre_profit) * 100) if pre_profit else 0

    return {
        "label": scenario["label"],
        "pre_profit": round(pre_profit, 1),
        "post_profit": round(post_profit, 1),
        "profit_change_pct": round(pct_change, 1),
        "mean_depletion": round(
            statistics.mean(m["mean_depletion"] for m in post), 5
        ) if post else 0,
        "max_depletion": round(
            max(m["max_depletion"] for m in post), 4
        ) if post else 0,
        "legal_cells_post": round(
            statistics.mean(m["legal_cells"] for m in post), 1
        ) if post else 0,
    }


def run_battery(iso3: str, seeds: int = 1, outdir: Path = None) -> dict:
    """Run full scenario battery for a country."""
    card = load_country_card(iso3)
    scenarios = build_scenario_grid()

    if outdir is None:
        outdir = Path("experiments/spatial_incursion_tests/runs") / f"battery_{iso3.lower()}"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"=== Scenario Battery: {card['country_name']} ({iso3}) ===")
    print(f"Effort ratio: {card.get('effort_ratio', 'N/A')}")
    print(f"Scenarios: {len(scenarios)}")
    print(f"Seeds: {seeds}")
    print(f"Total runs: {len(scenarios) * seeds}")
    print()

    # Collect results across seeds
    all_results = {s["label"]: [] for s in scenarios}

    for seed_i in range(seeds):
        seed = 42 + seed_i * 7
        base_cfg = country_to_baseline_config(card, seed=seed)
        seed_dir = outdir / f"seed_{seed}"

        print(f"--- Seed {seed_i + 1}/{seeds} (seed={seed}) ---")
        t0 = time.time()

        for i, scenario in enumerate(scenarios):
            result = run_single_scenario(base_cfg, scenario, seed_dir)
            all_results[scenario["label"]].append(result)

            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0
                print(f"  [{i+1}/{len(scenarios)}] {elapsed:.0f}s")

    # Aggregate across seeds
    summary = []
    baseline_change = statistics.mean(
        r["profit_change_pct"] for r in all_results["baseline"]
    )

    for label, results_list in all_results.items():
        avg = {
            "label": label,
            "profit_change_pct": round(
                statistics.mean(r["profit_change_pct"] for r in results_list), 1
            ),
            "displacement_reduction_pp": round(
                statistics.mean(r["profit_change_pct"] for r in results_list) - baseline_change, 1
            ),
            "mean_depletion": round(
                statistics.mean(r["mean_depletion"] for r in results_list), 5
            ),
            "max_depletion": round(
                statistics.mean(r["max_depletion"] for r in results_list), 4
            ),
            "legal_cells": round(
                statistics.mean(r["legal_cells_post"] for r in results_list), 1
            ),
            "n_seeds": len(results_list),
        }
        summary.append(avg)

    # Sort by displacement reduction
    summary.sort(key=lambda x: -x["displacement_reduction_pp"])

    # Save
    results_path = outdir / "battery_results.json"
    results_path.write_text(json.dumps({
        "country": iso3,
        "country_name": card["country_name"],
        "effort_ratio": card.get("effort_ratio"),
        "seeds": seeds,
        "n_scenarios": len(scenarios),
        "baseline_profit_change_pct": round(baseline_change, 1),
        "scenarios": summary,
    }, indent=2))

    # Print summary table
    print(f"\n{'='*80}")
    print(f"SCENARIO BATTERY RESULTS: {card['country_name']}")
    print(f"Baseline displacement: {baseline_change:.1f}%")
    print(f"{'='*80}")
    print(f"{'Scenario':<35} {'Δ Profit':>10} {'vs Base':>10} {'Depletion':>10} {'Cells':>8}")
    print(f"{'-'*73}")
    for s in summary:
        marker = " ***" if s["displacement_reduction_pp"] > 10 else \
                 " **" if s["displacement_reduction_pp"] > 5 else \
                 " *" if s["displacement_reduction_pp"] > 2 else ""
        print(f"{s['label']:<35} {s['profit_change_pct']:>9.1f}% "
              f"{s['displacement_reduction_pp']:>+9.1f}pp "
              f"{s['mean_depletion']:>10.5f} "
              f"{s['legal_cells']:>7.1f}{marker}")

    print(f"\nResults saved to {results_path}")
    return {"summary": summary, "baseline_change": baseline_change}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Counterfactual scenario battery")
    parser.add_argument("--country", required=True, help="ISO3 country code")
    parser.add_argument("--seeds", type=int, default=1, help="Monte Carlo seeds")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_battery(args.country.upper(), args.seeds, args.output)


if __name__ == "__main__":
    main()
