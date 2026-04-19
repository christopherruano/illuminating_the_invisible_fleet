#!/usr/bin/env python3
"""Bayesian optimization calibration using Gaussian Process surrogate.

Replaces ABC rejection sampling with sequential model-based optimization.
Uses a GP to model the mapping from parameters to distance metric, then
selects the next evaluation point by maximizing expected improvement.

Converges in 50-100 evaluations vs ABC's 500+, making it practical for
higher-dimensional parameter spaces.

Requires: scikit-optimize (pip install scikit-optimize)

Usage:
  python bayesian_calibration.py --country NGA --n-calls 100
  python bayesian_calibration.py --country JPN --n-calls 50
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path

try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer
    HAS_SKOPT = True
except ImportError:
    HAS_SKOPT = False

from policy_sandbox import load_country_card, _load_metrics
from run_minimal import MinimalSim


# Search space matching ABC priors (deferred construction if skopt unavailable)
PARAM_NAMES = ["catchability", "depletion_rate", "regrowth_rate",
               "travel_cost", "n_illegal", "productivity_sigma"]
PARAM_BOUNDS = {
    "catchability": (0.01, 0.06),
    "depletion_rate": (0.005, 0.025),
    "regrowth_rate": (0.002, 0.010),
    "travel_cost": (10, 60),
    "n_illegal": (3, 20),
    "productivity_sigma": (2.0, 5.0),
}


def _build_search_space():
    """Build skopt search space (deferred to avoid import error at module level)."""
    return [
        Real(0.01, 0.06, name="catchability"),
        Real(0.005, 0.025, name="depletion_rate"),
        Real(0.002, 0.010, name="regrowth_rate"),
        Real(10, 60, name="travel_cost"),
        Integer(3, 20, name="n_illegal"),
        Real(2.0, 5.0, name="productivity_sigma"),
    ]


def build_config(params: list, seed: int) -> dict:
    """Build ABM config from parameter vector."""
    catchability, depletion_rate, regrowth_rate, travel_cost, n_illegal, productivity_sigma = params
    n_illegal = int(n_illegal)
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
        "grid_rows": grid_size, "grid_cols": grid_size,
        "total_days": 150, "incursion_day": 50,
        "n_legal": n_legal, "n_illegal": n_illegal,
        "base_biomass": 250, "catchability": catchability,
        "price": 1200, "fixed_cost": 120, "travel_cost": travel_cost,
        "max_days_at_sea": 30,
        "depletion_rate": depletion_rate, "regrowth_rate": regrowth_rate,
        "seed": seed, "policy": "greedy",
        "dock": [0, 0], "illegal_entry": [grid_size - 1, grid_size - 1],
        "productivity_centers": centers,
        "productivity_sigma": productivity_sigma,
        "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": "bo_eval",
    }


def compute_multi_distance(metrics_path: Path, incursion_day: int, targets: dict) -> float:
    """Compute weighted multi-dimensional distance to empirical targets.

    targets: dict with optional keys:
      profit_change_pct, overlap, depletion, fleet_spread
    Each target is weighted equally (L2 distance in normalized space).
    """
    metrics = _load_metrics(metrics_path)
    pre = [m for m in metrics if m["day"] < incursion_day]
    post = [m for m in metrics if incursion_day + 5 <= m["day"] <= incursion_day + 55]

    if not pre or not post:
        return 10.0  # penalty for failed simulation

    pre_profit = statistics.mean(m["legal_profit"] for m in pre)
    post_profit = statistics.mean(m["legal_profit"] for m in post)
    profit_pct = ((post_profit - pre_profit) / abs(pre_profit) * 100) if pre_profit else 0

    overlap = statistics.mean(m["overlap_rate"] for m in post)
    depletion = statistics.mean(m["mean_depletion"] for m in post)
    cells = statistics.mean(m["legal_cells"] for m in post)

    simulated = {
        "profit_change_pct": profit_pct,
        "overlap": overlap,
        "depletion": depletion,
        "fleet_spread": cells,
    }

    # Normalized L2 distance across available targets
    total_sq = 0.0
    n_targets = 0
    for key, target_val in targets.items():
        if key in simulated and target_val is not None:
            # Normalize by target magnitude (avoid division by zero)
            norm = max(abs(target_val), 1.0)
            diff = (simulated[key] - target_val) / norm
            total_sq += diff ** 2
            n_targets += 1

    return math.sqrt(total_sq / max(1, n_targets))


def bayesian_calibration(
    iso3: str,
    n_calls: int = 100,
    n_seeds_per_eval: int = 3,
    outdir: Path = None,
) -> dict:
    """Run Bayesian optimization calibration.

    Uses 3 seeds per evaluation (default) to reduce noise in the objective.
    GP surrogate learns faster from less-noisy observations.
    """
    if not HAS_SKOPT:
        raise ImportError("scikit-optimize required: pip install scikit-optimize")

    card = load_country_card(iso3)
    observed_beta = card.get("real_beta", 0.0)
    targets = {
        "profit_change_pct": observed_beta * -100,
    }

    if outdir is None:
        outdir = Path("experiments/spatial_incursion_tests/runs") / f"bo_{iso3.lower()}"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"=== Bayesian Optimization Calibration: {card['country_name']} ({iso3}) ===")
    print(f"Target profit change: {targets['profit_change_pct']:.1f}%")
    print(f"Evaluations: {n_calls}")

    eval_count = [0]
    eval_log = []
    t0 = time.time()

    def objective(params):
        """Objective function: average distance across seeds."""
        eval_count[0] += 1
        distances = []
        for seed_offset in range(n_seeds_per_eval):
            seed = 42 + eval_count[0] * 10 + seed_offset
            cfg = build_config(params, seed)

            eval_dir = outdir / f"eval_{eval_count[0]}_s{seed_offset}"
            eval_dir.mkdir(parents=True, exist_ok=True)

            sim = MinimalSim(cfg, eval_dir)
            sim.run()

            dist = compute_multi_distance(
                eval_dir / "metrics.csv", cfg["incursion_day"], targets,
            )
            distances.append(dist)

        mean_dist = statistics.mean(distances)
        eval_log.append({
            "eval": eval_count[0],
            "params": {name: round(float(val), 4) for name, val in zip(PARAM_NAMES, params)},
            "distance": round(mean_dist, 4),
        })

        if eval_count[0] % 10 == 0:
            elapsed = time.time() - t0
            print(f"  [{eval_count[0]}/{n_calls}] {elapsed:.0f}s | best dist so far: "
                  f"{min(e['distance'] for e in eval_log):.4f}")

        return mean_dist

    # Run GP-based Bayesian optimization
    search_space = _build_search_space()
    result = gp_minimize(
        objective,
        search_space,
        n_calls=n_calls,
        n_initial_points=min(20, n_calls // 3),
        random_state=42,
        verbose=False,
    )

    # Extract best parameters
    best_params = {name: round(float(val), 4)
                   for name, val in zip(PARAM_NAMES, result.x)}
    best_distance = round(float(result.fun), 4)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"BAYESIAN OPTIMIZATION RESULTS: {card['country_name']}")
    print(f"{'='*60}")
    print(f"Best distance: {best_distance}")
    print(f"Evaluations: {n_calls} ({elapsed:.0f}s)")
    print(f"\nBest parameters:")
    for name, val in best_params.items():
        lo, hi = PARAM_BOUNDS[name]
        print(f"  {name:<22} {val:>8.4f}  [{lo}, {hi}]")

    # Convergence trajectory: running minimum distance
    convergence = []
    running_min = float("inf")
    for e in eval_log:
        running_min = min(running_min, e["distance"])
        convergence.append(round(running_min, 4))

    # How much improvement GP gives over random (first n_initial_points are random)
    n_random = min(20, n_calls // 3)
    if len(convergence) > n_random:
        random_best = convergence[n_random - 1] if n_random > 0 else convergence[0]
        gp_best = convergence[-1]
        gp_improvement = (random_best - gp_best) / random_best * 100 if random_best > 0 else 0
        print(f"\nConvergence:")
        print(f"  After {n_random} random evals: best dist = {random_best:.4f}")
        print(f"  After {n_calls} total evals:   best dist = {gp_best:.4f}")
        print(f"  GP improvement: {gp_improvement:.1f}%")
    else:
        gp_improvement = 0.0

    # Save results
    output = {
        "country": iso3,
        "targets": targets,
        "n_calls": n_calls,
        "n_seeds_per_eval": n_seeds_per_eval,
        "best_distance": best_distance,
        "best_params": best_params,
        "convergence": convergence,
        "eval_log": eval_log,
        "elapsed_seconds": round(elapsed, 1),
    }
    results_path = outdir / "bo_results.json"
    results_path.write_text(json.dumps(output, indent=2))
    print(f"\nResults saved to {results_path}")

    return output


def compare_countries(countries: list, n_calls: int = 100, n_seeds: int = 3):
    """Run Bayesian calibration across multiple countries and compare."""
    all_results = {}
    for iso3 in countries:
        print(f"\n{'#'*65}")
        print(f"# COUNTRY: {iso3}")
        print(f"{'#'*65}\n")
        result = bayesian_calibration(iso3, n_calls=n_calls, n_seeds_per_eval=n_seeds)
        all_results[iso3] = result

    # Summary comparison
    print(f"\n{'='*65}")
    print(f"MULTI-COUNTRY COMPARISON ({len(countries)} countries)")
    print(f"{'='*65}")
    print(f"\n  {'Country':<8} {'Best Dist':>10} {'Time (s)':>10} {'Best Params':>40}")
    print(f"  {'-'*68}")
    for iso3, res in all_results.items():
        params_str = ", ".join(f"{k}={v}" for k, v in list(res["best_params"].items())[:3])
        print(f"  {iso3:<8} {res['best_distance']:>10.4f} {res['elapsed_seconds']:>10.0f} {params_str:>40}")

    # Save comparison
    comp_dir = Path("experiments/spatial_incursion_tests/runs/bo_comparison")
    comp_dir.mkdir(parents=True, exist_ok=True)
    comp_path = comp_dir / "bo_comparison.json"
    comp_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nComparison saved to {comp_path}")
    return all_results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Bayesian optimization calibration")
    parser.add_argument("--country", default=None, help="ISO3 country code")
    parser.add_argument("--compare-all", action="store_true",
                        help="Run NGA, JPN, PER comparison")
    parser.add_argument("--n-calls", type=int, default=100)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.compare_all:
        compare_countries(["NGA", "JPN", "PER"], n_calls=args.n_calls,
                          n_seeds=args.n_seeds)
    elif args.country:
        bayesian_calibration(
            args.country.upper(),
            n_calls=args.n_calls,
            n_seeds_per_eval=args.n_seeds,
            outdir=args.output,
        )
    else:
        parser.error("Either --country or --compare-all required")


if __name__ == "__main__":
    main()
