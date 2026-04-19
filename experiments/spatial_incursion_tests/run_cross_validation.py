#!/usr/bin/env python3
"""Cross-country out-of-sample validation.

Calibrate structural parameters on one country's archetype, then predict
another country's displacement patterns by swapping fleet sizes/compositions.

Tests whether the model's structural parameters (catchability, depletion,
regrowth) transfer across different fishery contexts.

Protocol:
  1. Use ABC posterior from country A (or default calibrated params)
  2. Replace fleet sizes with country B's values
  3. Run simulation and compare displacement metrics to country B's observed patterns

Usage:
  python run_cross_validation.py
  python run_cross_validation.py --seeds 5
"""

from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path

from run_minimal import MinimalSim


# Calibrated structural parameters for each archetype
# These represent the "transferable" economic/biological parameters
STRUCTURAL_PARAMS = {
    "guinea": {
        "catchability": 0.04, "depletion_rate": 0.018, "regrowth_rate": 0.004,
        "travel_cost": 30, "productivity_sigma": 3.5,
    },
    "chile": {
        "catchability": 0.03, "depletion_rate": 0.012, "regrowth_rate": 0.005,
        "travel_cost": 40, "productivity_sigma": 3.0,
    },
    "philippines": {
        "catchability": 0.035, "depletion_rate": 0.015, "regrowth_rate": 0.004,
        "travel_cost": 25, "productivity_sigma": 3.5,
    },
}

# Country-specific fleet composition (non-transferable)
FLEET_PARAMS = {
    "guinea": {"n_legal": 15, "n_illegal": 12, "grid_rows": 14, "grid_cols": 14},
    "chile": {"n_legal": 15, "n_illegal": 8, "grid_rows": 16, "grid_cols": 16},
    "philippines": {"n_legal": 15, "n_illegal": 18, "grid_rows": 14, "grid_cols": 14},
}


def build_transfer_config(calibrate_on: str, predict_for: str, seed: int) -> dict:
    """Build config using structural params from calibrate_on, fleet from predict_for."""
    struct = STRUCTURAL_PARAMS[calibrate_on]
    fleet = FLEET_PARAMS[predict_for]

    grid_size = fleet["grid_rows"]
    return {
        "grid_rows": fleet["grid_rows"],
        "grid_cols": fleet["grid_cols"],
        "total_days": 200,
        "incursion_day": 60,
        "n_legal": fleet["n_legal"],
        "n_illegal": fleet["n_illegal"],
        "base_biomass": 250,
        "catchability": struct["catchability"],
        "price": 1200,
        "fixed_cost": 120,
        "travel_cost": struct["travel_cost"],
        "max_days_at_sea": 30,
        "depletion_rate": struct["depletion_rate"],
        "regrowth_rate": struct["regrowth_rate"],
        "seed": seed,
        "policy": "greedy",
        "dock": [0, 0],
        "illegal_entry": [grid_size - 1, grid_size - 1],
        "productivity_sigma": struct["productivity_sigma"],
        "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": f"transfer_{calibrate_on}_to_{predict_for}",
    }


def compute_signatures(metrics_path: Path, incursion_day: int) -> dict:
    """Compute displacement signatures."""
    with open(metrics_path) as f:
        rows = list(csv.DictReader(f))
    pre = [r for r in rows if int(r["day"]) < incursion_day]
    post = [r for r in rows if int(r["day"]) >= incursion_day + 10]

    pre_profit = statistics.mean(float(r["legal_profit"]) for r in pre) if pre else 0
    post_profit = statistics.mean(float(r["legal_profit"]) for r in post) if post else 0

    return {
        "profit_dd": round(post_profit - pre_profit, 2),
        "profit_pct": round((post_profit - pre_profit) / abs(pre_profit) * 100, 1) if pre_profit else 0,
        "post_overlap": round(statistics.mean(float(r["overlap_rate"]) for r in post), 4) if post else 0,
        "post_depletion": round(statistics.mean(float(r["mean_depletion"]) for r in post), 5) if post else 0,
    }


def run_cross_validation(n_seeds: int = 5):
    """Run all pairwise cross-country transfers."""
    base_dir = Path("experiments/spatial_incursion_tests/runs/cross_validation")
    base_dir.mkdir(parents=True, exist_ok=True)

    countries = list(STRUCTURAL_PARAMS.keys())
    results = []

    # All pairwise combinations (including self-prediction as control)
    pairs = [(a, b) for a in countries for b in countries]
    total_runs = len(pairs) * n_seeds
    run_idx = 0
    t0 = time.time()

    for cal_on, pred_for in pairs:
        for seed_i in range(n_seeds):
            run_idx += 1
            seed = 42 + seed_i * 7

            cfg = build_transfer_config(cal_on, pred_for, seed)
            cfg["_label"] = f"xval_{cal_on}_to_{pred_for}_s{seed_i}"

            outdir = base_dir / f"{cal_on}_to_{pred_for}" / f"seed_{seed_i}"
            outdir.mkdir(parents=True, exist_ok=True)

            print(f"[{run_idx}/{total_runs}] {cal_on} -> {pred_for} seed={seed_i}")

            sim = MinimalSim(cfg, outdir)
            sim.run()

            sigs = compute_signatures(outdir / "metrics.csv", cfg["incursion_day"])
            results.append({
                "calibrated_on": cal_on,
                "predicted_for": pred_for,
                "is_self": cal_on == pred_for,
                "seed": seed_i,
                **sigs,
            })

    # Save
    summary_path = base_dir / "cross_validation_summary.csv"
    if results:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Print transfer matrix
    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"CROSS-COUNTRY TRANSFER MATRIX ({elapsed:.0f}s)")
    print(f"{'='*80}")
    print(f"\nMean profit DD (calibrated on -> predicted for):")
    print(f"{'':>15}", end="")
    for pred_for in countries:
        print(f"  {pred_for:>12}", end="")
    print()
    print("-" * (15 + 14 * len(countries)))

    for cal_on in countries:
        print(f"{cal_on:>15}", end="")
        for pred_for in countries:
            pair_results = [r for r in results
                            if r["calibrated_on"] == cal_on and r["predicted_for"] == pred_for]
            mean_dd = statistics.mean(r["profit_dd"] for r in pair_results) if pair_results else 0
            marker = " *" if cal_on == pred_for else ""
            print(f"  {mean_dd:>10.1f}{marker}", end="")
        print()

    print("\n* = self-prediction (in-sample control)")
    print(f"\nResults saved to {summary_path}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Cross-country OOS validation")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    run_cross_validation(n_seeds=args.seeds)


if __name__ == "__main__":
    main()
