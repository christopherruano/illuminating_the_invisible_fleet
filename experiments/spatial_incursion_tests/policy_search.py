#!/usr/bin/env python3
"""Monte Carlo optimal policy search for IUU displacement ABM.

Randomly samples policy combinations and identifies the Pareto frontier
of displacement reduction vs. enforcement cost. This is computational
mechanism design: the ABM replaces closed-form solutions.

Usage:
  python policy_search.py --country NGA --n-samples 100 --seeds 1
  python policy_search.py --country PER --n-samples 500 --seeds 3

Each sample draws from the full policy space:
  - MPA: strategy in {none, productivity, boundary, random}, fraction ∈ [0, 0.3]
  - Patrols: n ∈ {0..5}, strategy, detection prob ∈ [0.3, 0.9]
  - PSMA: port closure ∈ [0, 1]
  - Fuel: illegal travel cost ∈ [30, 120]
  - Info: detection prob ∈ [0, 1]

Each policy has an associated "cost" (patrol boats, monitoring, port enforcement).
The Pareto frontier shows the best displacement reduction achievable at each cost level.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import List, Dict

from policy_sandbox import (
    load_country_card,
    country_to_baseline_config,
    apply_policy_params,
    _load_metrics,
)
from run_minimal import MinimalSim


def sample_policy(rng: random.Random) -> dict:
    """Draw a random policy from the continuous policy space."""
    params = {}

    # MPA (50% chance of having any MPA)
    if rng.random() < 0.5:
        params["mpa_strategy"] = rng.choice(["productivity", "boundary", "random", "coastal"])
        params["mpa_fraction"] = round(rng.uniform(0.05, 0.30), 2)

    # Enforcement (60% chance)
    if rng.random() < 0.6:
        params["n_patrols"] = rng.randint(1, 5)
        params["patrol_strategy"] = rng.choice(["random", "hotspot", "mpa", "adaptive"])
        params["patrol_detection_prob"] = round(rng.uniform(0.3, 0.9), 2)
        params["patrol_penalty"] = rng.choice(["eject", "fine", "both"])

    # PSMA (40% chance)
    if rng.random() < 0.4:
        params["psma_closed_fraction"] = round(rng.uniform(0.3, 1.0), 2)
        params["illegal_max_hold"] = rng.choice([50, 80, 120])

    # Fuel reform (30% chance)
    if rng.random() < 0.3:
        params["illegal_travel_cost"] = rng.randint(35, 120)

    # Information (50% chance)
    if rng.random() < 0.5:
        params["info_detection_prob"] = round(rng.uniform(0.1, 1.0), 2)

    return params


def estimate_policy_cost(params: dict) -> float:
    """Estimate relative cost of a policy package (arbitrary units).

    This is a simplified cost model. Real costs would depend on
    country-specific factors (coast length, GDP, existing infrastructure).

    Cost components (relative units):
      - Patrol boats: 10 per boat
      - MPA monitoring: 5 per 10% coverage
      - PSMA enforcement: 3 per port
      - Satellite data access: 2 per 25% detection
      - Fuel reform: 0 (revenue-neutral in theory)
    """
    cost = 0.0

    # Patrol boats
    cost += params.get("n_patrols", 0) * 10

    # MPA monitoring
    mpa_frac = params.get("mpa_fraction", 0)
    cost += (mpa_frac / 0.10) * 5

    # PSMA
    psma_frac = params.get("psma_closed_fraction", 0)
    cost += psma_frac * 6  # ~2 ports × 3 per port

    # Satellite data
    info_prob = params.get("info_detection_prob", 0)
    cost += (info_prob / 0.25) * 2

    return round(cost, 1)


def evaluate_policy(base_cfg: dict, params: dict, outdir: Path) -> dict:
    """Run a single policy and return displacement metrics."""
    policy_cfg = apply_policy_params(base_cfg, params)
    policy_cfg["_label"] = "policy_sample"

    outdir.mkdir(parents=True, exist_ok=True)
    sim = MinimalSim(policy_cfg, outdir)
    sim.run()

    metrics = _load_metrics(outdir / "metrics.csv")
    incursion_day = base_cfg["incursion_day"]

    pre = [m for m in metrics if m["day"] < incursion_day]
    post = [m for m in metrics if m["day"] >= incursion_day + 10]

    pre_profit = statistics.mean(m["legal_profit"] for m in pre) if pre else 0
    post_profit = statistics.mean(m["legal_profit"] for m in post) if post else 0
    pct_change = ((post_profit - pre_profit) / abs(pre_profit) * 100) if pre_profit else 0

    return {
        "profit_change_pct": round(pct_change, 1),
        "mean_depletion": round(
            statistics.mean(m["mean_depletion"] for m in post), 5
        ) if post else 0,
        "post_profit": round(post_profit, 1),
    }


def find_pareto_frontier(points: List[dict]) -> List[dict]:
    """Find Pareto-optimal points (max displacement_reduction at min cost)."""
    # Sort by cost ascending
    sorted_pts = sorted(points, key=lambda p: p["cost"])
    frontier = []
    best_reduction = float("-inf")

    for pt in sorted_pts:
        if pt["displacement_reduction_pp"] > best_reduction:
            frontier.append(pt)
            best_reduction = pt["displacement_reduction_pp"]

    return frontier


def run_search(iso3: str, n_samples: int = 100, seeds: int = 1,
               outdir: Path = None) -> dict:
    """Run Monte Carlo policy search."""
    card = load_country_card(iso3)
    rng = random.Random(12345)

    if outdir is None:
        outdir = Path("experiments/spatial_incursion_tests/runs") / f"search_{iso3.lower()}"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"=== Policy Search: {card['country_name']} ({iso3}) ===")
    print(f"Samples: {n_samples}, Seeds: {seeds}")

    # Run baseline first
    print("Running baseline...")
    base_cfgs = []
    baseline_changes = []
    for si in range(seeds):
        seed = 42 + si * 7
        cfg = country_to_baseline_config(card, seed=seed)
        base_cfgs.append(cfg)
        result = evaluate_policy(cfg, {}, outdir / f"baseline_s{seed}")
        baseline_changes.append(result["profit_change_pct"])
    baseline_avg = statistics.mean(baseline_changes)
    print(f"Baseline displacement: {baseline_avg:.1f}%")

    # Sample and evaluate policies
    results = []
    t0 = time.time()

    for i in range(n_samples):
        params = sample_policy(rng)
        cost = estimate_policy_cost(params)

        seed_results = []
        for si in range(seeds):
            seed = 42 + si * 7
            sample_dir = outdir / f"sample_{i}_s{seed}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            r = evaluate_policy(base_cfgs[si], params, sample_dir)
            seed_results.append(r)

        avg_change = statistics.mean(r["profit_change_pct"] for r in seed_results)
        reduction = avg_change - baseline_avg

        results.append({
            "sample_id": i,
            "params": params,
            "cost": cost,
            "profit_change_pct": round(avg_change, 1),
            "displacement_reduction_pp": round(reduction, 1),
            "mean_depletion": round(
                statistics.mean(r["mean_depletion"] for r in seed_results), 5
            ),
        })

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            best = max(results, key=lambda r: r["displacement_reduction_pp"])
            print(f"  [{i+1}/{n_samples}] {elapsed:.0f}s | "
                  f"best: {best['displacement_reduction_pp']:+.1f}pp at cost={best['cost']}")

    # Find Pareto frontier
    frontier = find_pareto_frontier(results)

    # Print results
    print(f"\n{'='*80}")
    print(f"PARETO FRONTIER ({len(frontier)} points)")
    print(f"{'='*80}")
    print(f"{'Cost':>8} {'Δ Displ':>10} {'Depletion':>10}  Policy")
    print(f"{'-'*70}")
    for pt in frontier:
        # Summarize policy
        parts = []
        p = pt["params"]
        if "mpa_strategy" in p:
            parts.append(f"MPA:{p['mpa_strategy']}@{p.get('mpa_fraction',0):.0%}")
        if "n_patrols" in p:
            parts.append(f"patrol:{p['n_patrols']}×{p.get('patrol_strategy','')}")
        if "psma_closed_fraction" in p:
            parts.append(f"PSMA:{p['psma_closed_fraction']:.0%}")
        if "illegal_travel_cost" in p:
            parts.append(f"fuel:${p['illegal_travel_cost']}")
        if "info_detection_prob" in p:
            parts.append(f"info:{p['info_detection_prob']:.0%}")
        policy_str = ", ".join(parts) if parts else "(none)"

        print(f"{pt['cost']:>8.1f} {pt['displacement_reduction_pp']:>+9.1f}pp "
              f"{pt['mean_depletion']:>10.5f}  {policy_str}")

    # Save
    out_path = outdir / "search_results.json"
    out_path.write_text(json.dumps({
        "country": iso3,
        "n_samples": n_samples,
        "seeds": seeds,
        "baseline_displacement_pct": round(baseline_avg, 1),
        "pareto_frontier": frontier,
        "all_results": results,
    }, indent=2))
    print(f"\nResults saved to {out_path}")

    return {"frontier": frontier, "all_results": results}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Monte Carlo optimal policy search")
    parser.add_argument("--country", required=True, help="ISO3 country code")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_search(args.country.upper(), args.n_samples, args.seeds, args.output)


if __name__ == "__main__":
    main()
