#!/usr/bin/env python3
"""Ablation experiments: remove one mechanism at a time from the validated baseline.

Tests which model components are necessary for reproducing the three displacement
signatures (partitioning, overlap, retreat).

Ablation arms:
  baseline        — full model with all mechanisms
  no_logit_noise  — choice_temperature=0 (deterministic greedy → herding)
  global_eval     — evaluation_scope="global" (whole grid → phase-locking)
  symmetric_crowd — illegal counts all vessels in crowding (not just own fleet)
  perfect_info    — info_detection_prob=1.0 (legal sees all dark vessels)
  no_distance     — travel_cost=0 (dock advantage vanishes)
  no_network      — network_type="none" (remove social media, if baseline has it)

Usage:
  python run_ablation.py
  python run_ablation.py --seeds 5 --archetype guinea
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

from run_minimal import MinimalSim


# --- Ablation definitions ---

ABLATIONS = {
    "baseline": {},
    "no_logit_noise": {"choice_temperature": 0.0},
    "global_eval": {"evaluation_scope": "global"},
    "perfect_info": {"info_detection_prob": 1.0},
    "no_distance": {"travel_cost": 0.0},
}


def archetype_config(name: str, seed: int) -> dict:
    """Return calibrated archetype config."""
    configs = {
        "guinea": {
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
        },
        "chile": {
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
        },
        "philippines": {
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
        },
    }
    cfg = configs[name].copy()
    cfg["_label"] = name
    return cfg


def compute_signatures(metrics_path: Path, incursion_day: int) -> dict:
    """Compute displacement signatures from metrics CSV."""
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


def run_ablation(archetypes: list = None, n_seeds: int = 5):
    """Run ablation experiment."""
    if archetypes is None:
        archetypes = ["guinea", "chile", "philippines"]

    base_dir = Path("experiments/spatial_incursion_tests/runs/ablation")
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_runs = len(ABLATIONS) * len(archetypes) * n_seeds
    run_idx = 0
    t0 = time.time()

    for arch_name in archetypes:
        for abl_name, overrides in ABLATIONS.items():
            for seed_i in range(n_seeds):
                run_idx += 1
                seed = 42 + seed_i * 7

                cfg = archetype_config(arch_name, seed)
                cfg.update(overrides)
                cfg["_label"] = f"{arch_name}_{abl_name}_s{seed_i}"

                outdir = base_dir / arch_name / abl_name / f"seed_{seed_i}"
                outdir.mkdir(parents=True, exist_ok=True)

                print(f"[{run_idx}/{total_runs}] {arch_name} / {abl_name} / seed {seed_i}")

                sim = MinimalSim(cfg, outdir)
                sim.run()

                sigs = compute_signatures(outdir / "metrics.csv", cfg["incursion_day"])
                results.append({
                    "archetype": arch_name,
                    "ablation": abl_name,
                    "seed": seed_i,
                    **sigs,
                })

    # Save summary
    summary_path = base_dir / "ablation_summary.csv"
    if results:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Print summary
    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"ABLATION EXPERIMENT COMPLETE ({elapsed:.0f}s, {total_runs} runs)")
    print(f"{'='*80}")

    for arch_name in archetypes:
        print(f"\n--- {arch_name.upper()} ---")
        print(f"{'Ablation':<20} {'Profit DD':>10} {'Overlap':>10} {'Depletion':>10} {'Spread':>8}")
        print("-" * 58)
        for abl_name in ABLATIONS:
            abl_rows = [r for r in results
                        if r["archetype"] == arch_name and r["ablation"] == abl_name]
            if not abl_rows:
                continue
            dd = statistics.mean(r["profit_dd"] for r in abl_rows)
            ov = statistics.mean(r["post_overlap"] for r in abl_rows)
            dep = statistics.mean(r["post_depletion"] for r in abl_rows)
            sp = statistics.mean(r["fleet_spread"] for r in abl_rows)
            print(f"{abl_name:<20} {dd:>10.1f} {ov:>10.3f} {dep:>10.5f} {sp:>8.1f}")

    print(f"\nResults saved to {summary_path}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ABM ablation experiments")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--archetype", type=str, default=None,
                        help="Single archetype to run (default: all three)")
    args = parser.parse_args()

    archetypes = [args.archetype] if args.archetype else None
    run_ablation(archetypes=archetypes, n_seeds=args.seeds)


if __name__ == "__main__":
    main()
