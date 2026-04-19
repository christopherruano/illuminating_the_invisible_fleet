#!/usr/bin/env python3
"""Generate falsifiable predictions from ABM perturbation experiments.

Runs perturbation experiments (fleet size changes, coverage changes, etc.) and
generates quantitative predictions that can be tested against empirical data.

Predictions take the form:
  "If X increases by Y%, then Z changes by [A, B]% (95% CI across seeds)"

Usage:
  python testable_predictions.py
  python testable_predictions.py --seeds 10
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from pathlib import Path

from run_minimal import MinimalSim


BASELINE_CONFIG = {
    "grid_rows": 14, "grid_cols": 14,
    "total_days": 200, "incursion_day": 60,
    "n_legal": 15, "n_illegal": 10,
    "base_biomass": 250, "catchability": 0.035,
    "price": 1200, "fixed_cost": 120, "travel_cost": 30,
    "max_days_at_sea": 30,
    "depletion_rate": 0.015, "regrowth_rate": 0.005,
    "policy": "greedy",
    "dock": [0, 0], "illegal_entry": [13, 13],
    "productivity_sigma": 3.5, "productivity_background": 0.15,
    "choice_temperature": 500.0,
    "info_detection_prob": 0.0,
}


# Perturbation experiments: (name, config_overrides, description)
PERTURBATIONS = [
    ("baseline", {}, "No perturbation"),
    ("fleet_plus50", {"n_illegal": 15}, "Illegal fleet +50% (10 -> 15)"),
    ("fleet_plus100", {"n_illegal": 20}, "Illegal fleet +100% (10 -> 20)"),
    ("fleet_minus50", {"n_illegal": 5}, "Illegal fleet -50% (10 -> 5)"),
    ("coverage_25", {"info_detection_prob": 0.25}, "25% satellite coverage"),
    ("coverage_50", {"info_detection_prob": 0.50}, "50% satellite coverage"),
    ("coverage_75", {"info_detection_prob": 0.75}, "75% satellite coverage"),
    ("coverage_100", {"info_detection_prob": 1.0}, "100% satellite coverage"),
    ("high_depletion", {"depletion_rate": 0.025}, "High depletion rate (+67%)"),
    ("high_regrowth", {"regrowth_rate": 0.010}, "High regrowth rate (+100%)"),
    ("high_travel_cost", {"travel_cost": 60}, "High travel cost (+100%)"),
    ("low_travel_cost", {"travel_cost": 15}, "Low travel cost (-50%)"),
]


def compute_outcomes(metrics_path: Path, incursion_day: int) -> dict:
    """Compute outcome variables from simulation."""
    with open(metrics_path) as f:
        rows = list(csv.DictReader(f))

    pre = [r for r in rows if int(r["day"]) < incursion_day]
    post = [r for r in rows if int(r["day"]) >= incursion_day + 10]

    pre_profit = statistics.mean(float(r["legal_profit"]) for r in pre) if pre else 0
    post_profit = statistics.mean(float(r["legal_profit"]) for r in post) if post else 0
    profit_dd = post_profit - pre_profit
    profit_pct = (profit_dd / abs(pre_profit) * 100) if pre_profit else 0

    post_overlap = statistics.mean(float(r["overlap_rate"]) for r in post) if post else 0
    post_depletion = statistics.mean(float(r["mean_depletion"]) for r in post) if post else 0
    post_cells = statistics.mean(int(r["legal_cells"]) for r in post) if post else 0

    # Late-period metrics (stability check)
    late = [r for r in rows if int(r["day"]) >= 150]
    late_profit = statistics.mean(float(r["legal_profit"]) for r in late) if late else 0
    late_depletion = statistics.mean(float(r["mean_depletion"]) for r in late) if late else 0

    return {
        "profit_dd": round(profit_dd, 2),
        "profit_pct_change": round(profit_pct, 1),
        "post_overlap": round(post_overlap, 4),
        "post_depletion": round(post_depletion, 5),
        "fleet_spread": round(post_cells, 1),
        "late_profit": round(late_profit, 2),
        "late_depletion": round(late_depletion, 5),
    }


def ci_95(values: list) -> tuple:
    """Compute 95% CI assuming normal approximation."""
    if len(values) < 2:
        return (values[0] if values else 0, values[0] if values else 0)
    mu = statistics.mean(values)
    se = statistics.stdev(values) / math.sqrt(len(values))
    return (round(mu - 1.96 * se, 2), round(mu + 1.96 * se, 2))


def run_predictions(n_seeds: int = 5):
    """Run all perturbation experiments and generate predictions."""
    base_dir = Path("experiments/spatial_incursion_tests/runs/predictions")
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_runs = len(PERTURBATIONS) * n_seeds
    run_idx = 0
    t0 = time.time()

    for pert_name, overrides, description in PERTURBATIONS:
        for seed_i in range(n_seeds):
            run_idx += 1
            seed = 42 + seed_i * 7

            cfg = BASELINE_CONFIG.copy()
            cfg["seed"] = seed
            cfg.update(overrides)
            cfg["_label"] = f"pred_{pert_name}_s{seed_i}"

            outdir = base_dir / pert_name / f"seed_{seed_i}"
            outdir.mkdir(parents=True, exist_ok=True)

            print(f"[{run_idx}/{total_runs}] {pert_name} seed={seed_i}")

            sim = MinimalSim(cfg, outdir)
            sim.run()

            outcomes = compute_outcomes(outdir / "metrics.csv", cfg["incursion_day"])
            results.append({
                "perturbation": pert_name,
                "description": description,
                "seed": seed_i,
                **outcomes,
            })

    # Save raw results
    raw_path = base_dir / "perturbation_results.csv"
    if results:
        with open(raw_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Generate predictions
    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"TESTABLE PREDICTIONS ({elapsed:.0f}s, {total_runs} runs)")
    print(f"{'='*80}")

    baseline_dds = [r["profit_dd"] for r in results if r["perturbation"] == "baseline"]
    baseline_mean = statistics.mean(baseline_dds) if baseline_dds else 0

    predictions = []
    for pert_name, overrides, description in PERTURBATIONS:
        pert_results = [r for r in results if r["perturbation"] == pert_name]
        if not pert_results:
            continue

        dds = [r["profit_dd"] for r in pert_results]
        overlaps = [r["post_overlap"] for r in pert_results]
        depletions = [r["post_depletion"] for r in pert_results]

        dd_ci = ci_95(dds)
        ov_ci = ci_95(overlaps)
        dep_ci = ci_95(depletions)

        pred = {
            "perturbation": pert_name,
            "description": description,
            "profit_dd_mean": round(statistics.mean(dds), 1),
            "profit_dd_ci_lo": dd_ci[0],
            "profit_dd_ci_hi": dd_ci[1],
            "overlap_mean": round(statistics.mean(overlaps), 3),
            "overlap_ci_lo": ov_ci[0],
            "overlap_ci_hi": ov_ci[1],
            "depletion_mean": round(statistics.mean(depletions), 5),
        }
        predictions.append(pred)

        # Readable prediction
        dd_vs_baseline = statistics.mean(dds) - baseline_mean
        direction = "increases" if dd_vs_baseline > 0 else "decreases"
        print(f"\n  {description}:")
        print(f"    Profit DD: {statistics.mean(dds):.1f} [{dd_ci[0]}, {dd_ci[1]}]")
        print(f"    vs baseline: {direction} by {abs(dd_vs_baseline):.1f}")
        print(f"    Overlap: {statistics.mean(overlaps):.3f} [{ov_ci[0]}, {ov_ci[1]}]")

    # Save predictions
    pred_path = base_dir / "predictions_summary.json"
    pred_path.write_text(json.dumps(predictions, indent=2))
    print(f"\nPredictions saved to {pred_path}")

    return predictions


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ABM testable predictions")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    run_predictions(n_seeds=args.seeds)


if __name__ == "__main__":
    main()
