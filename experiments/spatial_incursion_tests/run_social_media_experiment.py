#!/usr/bin/env python3
"""Social media communication network experiment.

8-arm comparison testing whether organic information sharing among fishers
(modeled on Karagatan Patrol Facebook page) can substitute for, complement,
or exceed satellite-based vessel transparency.

Arms:
  1. Baseline (fully dark): info_detection_prob=0, network=none
  2. Satellite only: info_detection_prob=0.5, network=none
  3. Social: random network: info=0, network=random
  4. Social: small-world: info=0, network=small_world
  5. Social: scale-free: info=0, network=scale_free
  6. Social: broadcast: info=0, network=broadcast
  7. Combined: satellite + broadcast: info=0.5, network=broadcast
  8. Combined: satellite + small-world: info=0.5, network=small_world

Run across 3 archetypes x 5 seeds = 120 total runs.

Usage:
  python run_social_media_experiment.py
  python run_social_media_experiment.py --seeds 3 --days 100
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

from run_minimal import MinimalSim


# --- Experiment arms ---

ARMS = {
    "baseline": {"info_detection_prob": 0.0, "network_type": "none"},
    "satellite_only": {"info_detection_prob": 0.5, "network_type": "none"},
    "social_random": {"info_detection_prob": 0.0, "network_type": "random"},
    "social_small_world": {"info_detection_prob": 0.0, "network_type": "small_world"},
    "social_scale_free": {"info_detection_prob": 0.0, "network_type": "scale_free"},
    "social_broadcast": {"info_detection_prob": 0.0, "network_type": "broadcast"},
    "combined_broadcast": {"info_detection_prob": 0.5, "network_type": "broadcast"},
    "combined_small_world": {"info_detection_prob": 0.5, "network_type": "small_world"},
}


# --- Archetype configs (calibrated from thesis empirics) ---

def guinea_config(seed: int) -> dict:
    """Guinea / depletion archetype: high overlap, biomass decline."""
    return {
        "grid_rows": 14, "grid_cols": 14,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 12,
        "base_biomass": 250, "catchability": 0.04,
        "price": 1200, "fixed_cost": 120, "travel_cost": 30,
        "max_days_at_sea": 30,
        "depletion_rate": 0.018, "regrowth_rate": 0.004,
        "seed": seed, "policy": "greedy",
        "dock": [0, 0], "illegal_entry": [13, 13],
        "productivity_sigma": 3.5, "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": "guinea",
    }


def chile_config(seed: int) -> dict:
    """Chile / partition archetype: spatial separation, low overlap."""
    return {
        "grid_rows": 16, "grid_cols": 16,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 8,
        "base_biomass": 250, "catchability": 0.03,
        "price": 1200, "fixed_cost": 120, "travel_cost": 40,
        "max_days_at_sea": 30,
        "depletion_rate": 0.012, "regrowth_rate": 0.005,
        "seed": seed, "policy": "greedy",
        "dock": [0, 0], "illegal_entry": [15, 15],
        "productivity_sigma": 3.0, "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": "chile",
    }


def philippines_config(seed: int) -> dict:
    """Philippines / overwhelm archetype: large illegal fleet, high displacement."""
    return {
        "grid_rows": 14, "grid_cols": 14,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 18,
        "base_biomass": 250, "catchability": 0.035,
        "price": 1200, "fixed_cost": 120, "travel_cost": 25,
        "max_days_at_sea": 30,
        "depletion_rate": 0.015, "regrowth_rate": 0.004,
        "seed": seed, "policy": "greedy",
        "dock": [0, 0], "illegal_entry": [13, 13],
        "productivity_sigma": 3.5, "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": "philippines",
    }


ARCHETYPES = {
    "guinea": guinea_config,
    "chile": chile_config,
    "philippines": philippines_config,
}


def compute_displacement_dd(metrics_path: Path, incursion_day: int) -> dict:
    """Compute displacement difference-in-differences from metrics CSV."""
    with open(metrics_path) as f:
        rows = list(csv.DictReader(f))

    pre = [r for r in rows if int(r["day"]) < incursion_day]
    post = [r for r in rows if int(r["day"]) >= incursion_day + 10]

    pre_profit = statistics.mean(float(r["legal_profit"]) for r in pre) if pre else 0
    post_profit = statistics.mean(float(r["legal_profit"]) for r in post) if post else 0
    profit_dd = post_profit - pre_profit

    pre_overlap = statistics.mean(float(r["overlap_rate"]) for r in pre) if pre else 0
    post_overlap = statistics.mean(float(r["overlap_rate"]) for r in post) if post else 0

    post_depletion = statistics.mean(float(r["mean_depletion"]) for r in post) if post else 0

    # Network-specific metrics
    has_network = "reports_generated" in rows[0] if rows else False
    total_reports = 0
    mean_beliefs = 0.0
    if has_network:
        post_net = [r for r in rows if int(r["day"]) >= incursion_day]
        total_reports = sum(int(r["reports_generated"]) for r in post_net)
        mean_beliefs = statistics.mean(float(r["beliefs_active"]) for r in post_net) if post_net else 0

    return {
        "profit_dd": round(profit_dd, 2),
        "pre_profit": round(pre_profit, 2),
        "post_profit": round(post_profit, 2),
        "pre_overlap": round(pre_overlap, 4),
        "post_overlap": round(post_overlap, 4),
        "post_depletion": round(post_depletion, 5),
        "total_reports": total_reports,
        "mean_beliefs_active": round(mean_beliefs, 1),
    }


def run_experiment(n_seeds: int = 5, total_days: int = 200):
    """Run full 8-arm x 3-archetype x n_seeds experiment."""
    base_dir = Path("experiments/spatial_incursion_tests/runs/social_media")
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_runs = len(ARMS) * len(ARCHETYPES) * n_seeds
    run_idx = 0
    t0 = time.time()

    for arch_name, config_fn in ARCHETYPES.items():
        for arm_name, arm_overrides in ARMS.items():
            for seed_i in range(n_seeds):
                run_idx += 1
                seed = 42 + seed_i * 7

                cfg = config_fn(seed)
                cfg["total_days"] = total_days
                cfg.update(arm_overrides)
                cfg["_label"] = f"{arch_name}_{arm_name}_s{seed_i}"

                outdir = base_dir / arch_name / arm_name / f"seed_{seed_i}"
                outdir.mkdir(parents=True, exist_ok=True)

                print(f"\n[{run_idx}/{total_runs}] {arch_name} / {arm_name} / seed {seed_i}")

                sim = MinimalSim(cfg, outdir)
                sim.run()

                dd = compute_displacement_dd(outdir / "metrics.csv", cfg["incursion_day"])
                results.append({
                    "archetype": arch_name,
                    "arm": arm_name,
                    "seed": seed_i,
                    "info_detection_prob": arm_overrides["info_detection_prob"],
                    "network_type": arm_overrides["network_type"],
                    **dd,
                })

    # Save summary
    summary_path = base_dir / "experiment_summary.csv"
    if results:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Print summary table
    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"SOCIAL MEDIA EXPERIMENT COMPLETE ({elapsed:.0f}s, {total_runs} runs)")
    print(f"{'='*80}")

    for arch_name in ARCHETYPES:
        print(f"\n--- {arch_name.upper()} ---")
        print(f"{'Arm':<28} {'Profit DD':>10} {'Overlap':>10} {'Depletion':>10} {'Reports':>10}")
        print("-" * 68)
        for arm_name in ARMS:
            arm_results = [r for r in results
                           if r["archetype"] == arch_name and r["arm"] == arm_name]
            if not arm_results:
                continue
            mean_dd = statistics.mean(r["profit_dd"] for r in arm_results)
            mean_overlap = statistics.mean(r["post_overlap"] for r in arm_results)
            mean_dep = statistics.mean(r["post_depletion"] for r in arm_results)
            mean_reports = statistics.mean(r["total_reports"] for r in arm_results)
            print(f"{arm_name:<28} {mean_dd:>10.1f} {mean_overlap:>10.3f} "
                  f"{mean_dep:>10.5f} {mean_reports:>10.0f}")

    print(f"\nSummary saved to {summary_path}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Social media network experiment")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds per arm")
    parser.add_argument("--days", type=int, default=200, help="Total simulation days")
    args = parser.parse_args()

    run_experiment(n_seeds=args.seeds, total_days=args.days)


if __name__ == "__main__":
    main()
