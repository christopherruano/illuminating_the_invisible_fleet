#!/usr/bin/env python3
"""Approximate Bayesian Computation (ABC) for ABM parameter calibration.

Uses rejection sampling ABC to find parameter combinations that reproduce
the observed empirical displacement betas. This turns the "toy model" into
a "structurally estimated toy model" with uncertainty quantification.

The ABC algorithm:
  1. Draw parameters from prior distributions
  2. Run ABM simulation with those parameters
  3. Compute summary statistic (simulated displacement metric)
  4. Accept if |simulated - observed| < epsilon
  5. The accepted parameters form the approximate posterior

Usage:
  python abc_calibration.py --country NGA --n-draws 200 --epsilon 0.2
  python abc_calibration.py --country JPN --n-draws 500 --epsilon 0.15

Summary statistics:
  - Primary: early profit change (% change in first 50 days post-incursion)
  - Secondary: spatial spread, depletion, overlap
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

from policy_sandbox import load_country_card, _load_metrics
from run_minimal import MinimalSim


# --- Prior distributions ---

PARAM_PRIORS = {
    # Parameter: (min, max, distribution)
    # These are the key parameters that control displacement dynamics.
    "catchability": (0.01, 0.06),
    "depletion_rate": (0.005, 0.025),
    "regrowth_rate": (0.002, 0.010),
    "travel_cost": (10, 60),
    "n_illegal": (3, 20),
    "productivity_sigma": (2.0, 5.0),
}


def draw_params(rng: random.Random) -> dict:
    """Draw parameters from uniform priors."""
    return {
        k: round(rng.uniform(lo, hi), 4)
        for k, (lo, hi) in PARAM_PRIORS.items()
    }


def build_config(drawn: dict, card: dict, seed: int) -> dict:
    """Build ABM config from drawn parameters + country data card."""
    n_illegal = max(3, min(20, int(drawn["n_illegal"])))
    n_legal = 15
    total = n_legal + n_illegal
    grid_size = max(10, min(18, int(math.sqrt(total) * 3.5)))

    prng = random.Random(seed + 42)
    centers = []
    for _ in range(3):
        r = prng.randint(max(2, grid_size // 3), grid_size - 1)
        c = prng.randint(max(2, grid_size // 3), grid_size - 1)
        centers.append([r, c, prng.uniform(0.6, 1.0)])

    return {
        "grid_rows": grid_size,
        "grid_cols": grid_size,
        "total_days": 150,
        "incursion_day": 50,
        "n_legal": n_legal,
        "n_illegal": n_illegal,
        "base_biomass": 250,
        "catchability": drawn["catchability"],
        "price": 1200,
        "fixed_cost": 120,
        "travel_cost": drawn["travel_cost"],
        "max_days_at_sea": 30,
        "depletion_rate": drawn["depletion_rate"],
        "regrowth_rate": drawn["regrowth_rate"],
        "seed": seed,
        "policy": "greedy",
        "dock": [0, 0],
        "illegal_entry": [grid_size - 1, grid_size - 1],
        "productivity_centers": centers,
        "productivity_sigma": drawn["productivity_sigma"],
        "productivity_background": 0.15,
        "_label": "abc_draw",
    }


def compute_summary_stats(metrics_path: Path, incursion_day: int) -> dict:
    """Compute summary statistics from a simulation run."""
    metrics = _load_metrics(metrics_path)

    pre = [m for m in metrics if m["day"] < incursion_day]
    post_early = [m for m in metrics if incursion_day + 5 <= m["day"] <= incursion_day + 55]
    post_late = [m for m in metrics if m["day"] > incursion_day + 55]

    pre_profit = statistics.mean(m["legal_profit"] for m in pre) if pre else 0
    early_profit = statistics.mean(m["legal_profit"] for m in post_early) if post_early else 0
    late_profit = statistics.mean(m["legal_profit"] for m in post_late) if post_late else 0

    early_pct = ((early_profit - pre_profit) / abs(pre_profit) * 100) if pre_profit else 0

    early_depletion = statistics.mean(m["mean_depletion"] for m in post_early) if post_early else 0
    early_cells = statistics.mean(m["legal_cells"] for m in post_early) if post_early else 0
    early_overlap = statistics.mean(m["overlap_rate"] for m in post_early) if post_early else 0

    return {
        "early_profit_change_pct": round(early_pct, 1),
        "early_depletion": round(early_depletion, 5),
        "early_cells": round(early_cells, 1),
        "early_overlap": round(early_overlap, 3),
    }


def multi_distance(stats: dict, targets: dict) -> Tuple[float, dict]:
    """Compute multi-dimensional distance between simulated and observed summary stats.

    targets: dict mapping stat name to observed value (None = skip).
    Returns (scalar_distance, per_stat_distances).
    """
    per_stat = {}
    for stat_name, observed in targets.items():
        if observed is None or stat_name not in stats:
            continue
        simulated = stats[stat_name]
        # Normalize by |observed| (avoid division by zero)
        norm = max(abs(observed), 1.0)
        per_stat[stat_name] = abs(simulated - observed) / norm

    if not per_stat:
        return 10.0, {}

    # L2 norm of normalized per-stat distances
    total = math.sqrt(sum(d ** 2 for d in per_stat.values()) / len(per_stat))
    return total, per_stat


def abc_rejection_sampling(
    iso3: str,
    n_draws: int = 200,
    epsilon: float = 0.2,
    target_stat: str = "early_profit_change_pct",
    joint_matching: bool = False,
    outdir: Path = None,
) -> dict:
    """Run ABC rejection sampling.

    Args:
      epsilon: acceptance threshold (in same units as target stat).
               For profit change %: epsilon=0.2 means accept if
               |simulated - observed| < 20 percentage points.
      joint_matching: if True, use multi-dimensional distance across all
               summary statistics (profit change, overlap, depletion, spread).
               Accept only if joint distance < epsilon.
    """
    card = load_country_card(iso3)
    observed_beta = card.get("real_beta", 0.0)
    # Convert displacement beta to approximate profit change %
    # beta ~ -0.07 means 7% decline; scale to comparable metric
    observed_target = observed_beta * -100  # beta=-0.07 → +7% (displacement)

    # Multi-dimensional targets (used when joint_matching=True)
    multi_targets = {
        "early_profit_change_pct": observed_target,
        "early_overlap": card.get("observed_overlap", None),
        "early_depletion": card.get("observed_depletion", None),
        "early_cells": card.get("observed_cells", None),
    }

    if outdir is None:
        outdir = Path("experiments/spatial_incursion_tests/runs") / f"abc_{iso3.lower()}"
    outdir.mkdir(parents=True, exist_ok=True)

    mode_str = "joint" if joint_matching else "univariate"
    print(f"=== ABC Calibration: {card['country_name']} ({iso3}) [{mode_str}] ===")
    print(f"Observed displacement beta: {observed_beta:.3f}")
    print(f"Target {target_stat}: {observed_target:.1f}")
    if joint_matching:
        active_targets = {k: v for k, v in multi_targets.items() if v is not None}
        print(f"Joint targets: {list(active_targets.keys())}")
    print(f"Epsilon: {epsilon * 100:.0f} pp")
    print(f"Draws: {n_draws}")

    rng = random.Random(99999)
    accepted = []
    all_draws = []
    t0 = time.time()

    for i in range(n_draws):
        drawn = draw_params(rng)
        seed = 42 + i * 3
        cfg = build_config(drawn, card, seed)

        draw_dir = outdir / f"draw_{i}"
        draw_dir.mkdir(parents=True, exist_ok=True)

        sim = MinimalSim(cfg, draw_dir)
        sim.run()

        stats = compute_summary_stats(draw_dir / "metrics.csv", cfg["incursion_day"])

        if joint_matching:
            distance, per_stat_dist = multi_distance(stats, multi_targets)
        else:
            simulated = stats[target_stat]
            distance = abs(simulated - observed_target) / 100  # normalize to [0, ~1]
            per_stat_dist = {target_stat: distance}

        is_accepted = distance < epsilon

        draw_record = {
            "draw_id": i,
            "params": drawn,
            "stats": stats,
            "distance": round(distance, 4),
            "per_stat_distance": {k: round(v, 4) for k, v in per_stat_dist.items()},
            "accepted": is_accepted,
        }
        all_draws.append(draw_record)
        if is_accepted:
            accepted.append(draw_record)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{n_draws}] {elapsed:.0f}s | "
                  f"accepted: {len(accepted)}/{i+1} ({len(accepted)/(i+1)*100:.0f}%)")

    # Compute posterior summary
    acceptance_rate = len(accepted) / n_draws if n_draws > 0 else 0

    posterior = {}
    if accepted:
        for param in PARAM_PRIORS:
            values = [a["params"][param] for a in accepted]
            posterior[param] = {
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0,
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "n": len(values),
            }

    # Print results
    print(f"\n{'='*60}")
    print(f"ABC POSTERIOR: {card['country_name']}")
    print(f"{'='*60}")
    print(f"Acceptance rate: {acceptance_rate:.1%} ({len(accepted)}/{n_draws})")
    if posterior:
        print(f"\n{'Parameter':<22} {'Prior':>16} {'Posterior':>16} {'±1 SD':>12}")
        print(f"{'-'*66}")
        for param, (lo, hi) in PARAM_PRIORS.items():
            p = posterior[param]
            print(f"{param:<22} [{lo:.3f}, {hi:.3f}]  "
                  f"{p['mean']:>8.4f}       ±{p['std']:.4f}")
    else:
        print("No accepted draws. Consider increasing epsilon or n_draws.")

    # Posterior predictive check: summary stats distribution of accepted draws
    if accepted:
        print(f"\nPosterior predictive summary:")
        for stat_name in ["early_profit_change_pct", "early_overlap", "early_depletion", "early_cells"]:
            vals = [a["stats"][stat_name] for a in accepted]
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0
            print(f"  {stat_name:<28} mean={mu:>8.2f}  sd={sd:>8.2f}")

    # Save
    results = {
        "country": iso3,
        "observed_beta": observed_beta,
        "observed_target": observed_target,
        "joint_matching": joint_matching,
        "epsilon": epsilon,
        "n_draws": n_draws,
        "acceptance_rate": round(acceptance_rate, 4),
        "n_accepted": len(accepted),
        "posterior": posterior,
        "accepted_draws": accepted,
        "all_draws_summary": [
            {"draw_id": d["draw_id"], "distance": d["distance"], "accepted": d["accepted"]}
            for d in all_draws
        ],
    }
    results_path = outdir / "abc_results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {results_path}")

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ABC calibration for ABM")
    parser.add_argument("--country", required=True, help="ISO3 country code")
    parser.add_argument("--n-draws", type=int, default=200)
    parser.add_argument("--epsilon", type=float, default=0.2,
                        help="Acceptance threshold (normalized distance)")
    parser.add_argument("--joint", action="store_true",
                        help="Use multi-dimensional joint matching")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    abc_rejection_sampling(
        args.country.upper(),
        n_draws=args.n_draws,
        epsilon=args.epsilon,
        joint_matching=args.joint,
        outdir=args.output,
    )


if __name__ == "__main__":
    main()
