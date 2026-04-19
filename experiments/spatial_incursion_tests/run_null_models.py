#!/usr/bin/env python3
"""Null model comparisons for ABM validation.

Three null models that should FAIL to reproduce observed displacement patterns:
  1. Random walk: fishers choose cells uniformly at random (no optimization)
  2. Perfect information: legal fleet can see all dark vessels (no asymmetry)
  3. Homogeneous productivity: flat productivity surface (no spatial targeting)

If any null model reproduces the displacement signatures, it would undermine the
claim that the model's mechanisms (information asymmetry, spatial heterogeneity,
bounded rationality) are necessary for the observed patterns.

Usage:
  python run_null_models.py
  python run_null_models.py --seeds 5
"""

from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path

from run_minimal import MinimalSim


NULLS = {
    "full_model": {},
    "random_walk": {"policy": "random_walk"},
    "perfect_info": {"info_detection_prob": 1.0},
    "homogeneous": {
        "productivity_background": 1.0,
        "productivity_centers": [],  # no hotspots → flat surface
    },
}


ARCHETYPES = {
    "guinea": {
        "grid_rows": 14, "grid_cols": 14,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 12,
        "base_biomass": 250, "catchability": 0.04,
        "price": 1200, "fixed_cost": 120, "travel_cost": 30,
        "max_days_at_sea": 30,
        "depletion_rate": 0.018, "regrowth_rate": 0.004,
        "policy": "greedy",
        "dock": [0, 0], "illegal_entry": [13, 13],
        "productivity_sigma": 3.5, "productivity_background": 0.15,
        "choice_temperature": 500.0,
    },
    "chile": {
        "grid_rows": 16, "grid_cols": 16,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 8,
        "base_biomass": 250, "catchability": 0.03,
        "price": 1200, "fixed_cost": 120, "travel_cost": 40,
        "max_days_at_sea": 30,
        "depletion_rate": 0.012, "regrowth_rate": 0.005,
        "policy": "greedy",
        "dock": [0, 0], "illegal_entry": [15, 15],
        "productivity_sigma": 3.0, "productivity_background": 0.15,
        "choice_temperature": 500.0,
    },
    "philippines": {
        "grid_rows": 14, "grid_cols": 14,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 18,
        "base_biomass": 250, "catchability": 0.035,
        "price": 1200, "fixed_cost": 120, "travel_cost": 25,
        "max_days_at_sea": 30,
        "depletion_rate": 0.015, "regrowth_rate": 0.004,
        "policy": "greedy",
        "dock": [0, 0], "illegal_entry": [13, 13],
        "productivity_sigma": 3.5, "productivity_background": 0.15,
        "choice_temperature": 500.0,
    },
}


def compute_signatures(metrics_path: Path, incursion_day: int) -> dict:
    """Compute displacement signatures."""
    with open(metrics_path) as f:
        rows = list(csv.DictReader(f))
    pre = [r for r in rows if int(r["day"]) < incursion_day]
    post = [r for r in rows if int(r["day"]) >= incursion_day + 10]

    pre_profit = statistics.mean(float(r["legal_profit"]) for r in pre) if pre else 0
    post_profit = statistics.mean(float(r["legal_profit"]) for r in post) if post else 0
    profit_dd = post_profit - pre_profit

    post_overlap = statistics.mean(float(r["overlap_rate"]) for r in post) if post else 0
    post_depletion = statistics.mean(float(r["mean_depletion"]) for r in post) if post else 0
    post_cells = statistics.mean(int(r["legal_cells"]) for r in post) if post else 0

    return {
        "profit_dd": round(profit_dd, 2),
        "post_overlap": round(post_overlap, 4),
        "post_depletion": round(post_depletion, 5),
        "fleet_spread": round(post_cells, 1),
    }


def run_null_models(n_seeds: int = 5):
    """Run null model comparison."""
    base_dir = Path("experiments/spatial_incursion_tests/runs/null_models")
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_runs = len(NULLS) * len(ARCHETYPES) * n_seeds
    run_idx = 0
    t0 = time.time()

    for arch_name, arch_base in ARCHETYPES.items():
        for null_name, overrides in NULLS.items():
            for seed_i in range(n_seeds):
                run_idx += 1
                seed = 42 + seed_i * 7

                cfg = arch_base.copy()
                cfg["seed"] = seed
                cfg.update(overrides)
                cfg["_label"] = f"{arch_name}_{null_name}_s{seed_i}"

                outdir = base_dir / arch_name / null_name / f"seed_{seed_i}"
                outdir.mkdir(parents=True, exist_ok=True)

                print(f"[{run_idx}/{total_runs}] {arch_name} / {null_name} / seed {seed_i}")

                sim = MinimalSim(cfg, outdir)
                sim.run()

                sigs = compute_signatures(outdir / "metrics.csv", cfg["incursion_day"])
                results.append({
                    "archetype": arch_name,
                    "null_model": null_name,
                    "seed": seed_i,
                    **sigs,
                })

    # Save
    summary_path = base_dir / "null_model_summary.csv"
    if results:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Print comparison
    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"NULL MODEL COMPARISON ({elapsed:.0f}s, {total_runs} runs)")
    print(f"{'='*80}")

    for arch_name in ARCHETYPES:
        print(f"\n--- {arch_name.upper()} ---")
        print(f"{'Model':<20} {'Profit DD':>10} {'Overlap':>10} {'Depletion':>10} {'Spread':>8}")
        print("-" * 58)
        for null_name in NULLS:
            null_rows = [r for r in results
                         if r["archetype"] == arch_name and r["null_model"] == null_name]
            if not null_rows:
                continue
            dd = statistics.mean(r["profit_dd"] for r in null_rows)
            ov = statistics.mean(r["post_overlap"] for r in null_rows)
            dep = statistics.mean(r["post_depletion"] for r in null_rows)
            sp = statistics.mean(r["fleet_spread"] for r in null_rows)
            print(f"{null_name:<20} {dd:>10.1f} {ov:>10.3f} {dep:>10.5f} {sp:>8.1f}")

    print(f"\nResults saved to {summary_path}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Null model comparisons")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    run_null_models(n_seeds=args.seeds)


if __name__ == "__main__":
    main()
