#!/usr/bin/env python3
"""Moment matching: validate ABM beyond mean displacement.

Matches higher-order moments of simulated data against empirical targets:
  - Mean displacement DD (primary)
  - Variance of daily profits (distributional)
  - Moran's I of catch distribution (spatial autocorrelation)
  - Gini coefficient of catch (inequality)

Requires track_agents=True for per-agent distributional analysis.

Usage:
  python run_moment_matching.py
  python run_moment_matching.py --seeds 5 --archetype guinea
"""

from __future__ import annotations

import csv
import math
import statistics
import time
from pathlib import Path

from run_minimal import MinimalSim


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


def gini_coefficient(values: list) -> float:
    """Compute Gini coefficient of a list of non-negative values."""
    if not values or all(v == 0 for v in values):
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    total = sum(sorted_vals)
    if total == 0:
        return 0.0
    cum = 0.0
    gini_sum = 0.0
    for i, val in enumerate(sorted_vals):
        cum += val
        gini_sum += (2 * (i + 1) - n - 1) * val
    return gini_sum / (n * total)


def morans_i(positions: list, values: list, grid_rows: int, grid_cols: int) -> float:
    """Compute Moran's I spatial autocorrelation for catch distribution on grid.

    Uses queen contiguity (8 neighbors).
    positions: list of (row, col) tuples
    values: corresponding catch values
    """
    if len(positions) < 2:
        return 0.0

    # Build cell -> value map
    cell_val = {}
    for pos, val in zip(positions, values):
        cell_val[pos] = cell_val.get(pos, 0) + val

    cells = list(cell_val.keys())
    vals = [cell_val[c] for c in cells]
    n = len(cells)
    if n < 2:
        return 0.0

    mean_val = statistics.mean(vals)
    if all(v == mean_val for v in vals):
        return 0.0

    # Queen contiguity weights
    cell_idx = {c: i for i, c in enumerate(cells)}
    deviations = [v - mean_val for v in vals]
    var_sum = sum(d * d for d in deviations)

    if var_sum == 0:
        return 0.0

    w_sum = 0.0
    cross_sum = 0.0
    for i, (r, c) in enumerate(cells):
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                neighbor = (r + dr, c + dc)
                j = cell_idx.get(neighbor)
                if j is not None:
                    w_sum += 1
                    cross_sum += deviations[i] * deviations[j]

    if w_sum == 0:
        return 0.0

    return (n / w_sum) * (cross_sum / var_sum)


def compute_moments(agent_path: Path, metrics_path: Path, incursion_day: int,
                    grid_rows: int, grid_cols: int) -> dict:
    """Compute full moment vector from agent history and metrics."""
    # Load metrics for aggregate DD
    with open(metrics_path) as f:
        metrics = list(csv.DictReader(f))
    pre = [r for r in metrics if int(r["day"]) < incursion_day]
    post = [r for r in metrics if int(r["day"]) >= incursion_day + 10]

    pre_profit = statistics.mean(float(r["legal_profit"]) for r in pre) if pre else 0
    post_profit = statistics.mean(float(r["legal_profit"]) for r in post) if post else 0
    profit_dd = post_profit - pre_profit

    # Load agent history for distributional moments
    if not agent_path.exists():
        return {
            "profit_dd": round(profit_dd, 2),
            "profit_variance": 0.0,
            "catch_gini": 0.0,
            "morans_i": 0.0,
        }

    with open(agent_path) as f:
        agents = list(csv.DictReader(f))

    # Post-incursion legal fisher data
    post_legal = [a for a in agents
                  if int(a["day"]) >= incursion_day + 10 and a["role"] == "legal"]

    # Profit variance across fisher-days
    if post_legal:
        daily_profits = [float(a["daily_profit"]) for a in post_legal]
        profit_var = statistics.variance(daily_profits) if len(daily_profits) > 1 else 0
    else:
        daily_profits = []
        profit_var = 0

    # Gini coefficient of cumulative catch per fisher
    fisher_catch = {}
    for a in post_legal:
        fid = a["fisher_id"]
        fisher_catch[fid] = fisher_catch.get(fid, 0) + float(a["daily_catch"])
    catch_vals = list(fisher_catch.values())
    catch_gini = gini_coefficient(catch_vals) if catch_vals else 0

    # Moran's I of daily catch on grid (average over post-incursion days)
    # Sample every 10th day to avoid excessive computation
    morans_samples = []
    sampled_days = set(range(incursion_day + 10, max(int(a["day"]) for a in agents) + 1, 10)) if agents else set()
    for target_day in sampled_days:
        day_data = [a for a in post_legal if int(a["day"]) == target_day]
        if len(day_data) < 2:
            continue
        positions = [(int(a["row"]), int(a["col"])) for a in day_data]
        catches = [float(a["daily_catch"]) for a in day_data]
        mi = morans_i(positions, catches, grid_rows, grid_cols)
        morans_samples.append(mi)

    avg_morans = statistics.mean(morans_samples) if morans_samples else 0

    return {
        "profit_dd": round(profit_dd, 2),
        "profit_variance": round(profit_var, 1),
        "catch_gini": round(catch_gini, 4),
        "morans_i": round(avg_morans, 4),
    }


def run_moment_matching(archetypes: list = None, n_seeds: int = 5):
    """Run moment matching analysis."""
    if archetypes is None:
        archetypes = list(ARCHETYPES.keys())

    base_dir = Path("experiments/spatial_incursion_tests/runs/moment_matching")
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_runs = len(archetypes) * n_seeds
    run_idx = 0
    t0 = time.time()

    for arch_name in archetypes:
        arch_base = ARCHETYPES[arch_name]
        for seed_i in range(n_seeds):
            run_idx += 1
            seed = 42 + seed_i * 7

            cfg = arch_base.copy()
            cfg["seed"] = seed
            cfg["track_agents"] = True  # required for distributional analysis
            cfg["_label"] = f"moments_{arch_name}_s{seed_i}"

            outdir = base_dir / arch_name / f"seed_{seed_i}"
            outdir.mkdir(parents=True, exist_ok=True)

            print(f"[{run_idx}/{total_runs}] {arch_name} seed={seed_i}")

            sim = MinimalSim(cfg, outdir)
            sim.run()

            moments = compute_moments(
                outdir / "agent_history.csv",
                outdir / "metrics.csv",
                cfg["incursion_day"],
                cfg["grid_rows"],
                cfg["grid_cols"],
            )
            results.append({
                "archetype": arch_name,
                "seed": seed_i,
                **moments,
            })

    # Save
    summary_path = base_dir / "moment_summary.csv"
    if results:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Print summary
    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"MOMENT MATCHING ({elapsed:.0f}s, {total_runs} runs)")
    print(f"{'='*80}")

    for arch_name in archetypes:
        arch_results = [r for r in results if r["archetype"] == arch_name]
        if not arch_results:
            continue
        print(f"\n--- {arch_name.upper()} ---")
        for moment in ["profit_dd", "profit_variance", "catch_gini", "morans_i"]:
            vals = [r[moment] for r in arch_results]
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0
            print(f"  {moment:<20} mean={mu:>10.3f}  sd={sd:>8.3f}")

    print(f"\nResults saved to {summary_path}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Moment matching validation")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--archetype", type=str, default=None)
    args = parser.parse_args()

    archetypes = [args.archetype] if args.archetype else None
    run_moment_matching(archetypes=archetypes, n_seeds=args.seeds)


if __name__ == "__main__":
    main()
