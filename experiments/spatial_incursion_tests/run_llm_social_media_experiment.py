#!/usr/bin/env python3
"""LLM vs Greedy agents: social media communication experiment.

Tests whether LLM-powered fishing agents respond differently to social media
network reports than the greedy (McFadden logit) baseline. The greedy agent
mechanically subtracts danger_penalty_weight from cells with reported activity.
The LLM agent reads natural-language reports and reasons about them.

Design:
  - 1 archetype: Guinea (depletion — high overlap, most interesting)
  - 4 arms: baseline, broadcast, small_world, combined_broadcast
  - 2 policies: greedy, llm
  - 3 seeds
  = 24 total runs (12 greedy + 12 LLM)

Key hypothesis: LLM agents may respond MORE to social media reports (reasoning
about trust, danger) or LESS (discounting stale reports), producing different
displacement dynamics than the mechanical penalty.

Usage:
  python run_llm_social_media_experiment.py
  python run_llm_social_media_experiment.py --seeds 3 --archetype guinea
  python run_llm_social_media_experiment.py --greedy-only  # skip LLM for comparison
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

from run_minimal import MinimalSim


# Arms: subset of the full 8-arm design, focused on the key contrasts
ARMS = {
    "baseline":             {"info_detection_prob": 0.0, "network_type": "none"},
    "social_broadcast":     {"info_detection_prob": 0.0, "network_type": "broadcast"},
    "social_small_world":   {"info_detection_prob": 0.0, "network_type": "small_world"},
    "combined_broadcast":   {"info_detection_prob": 0.5, "network_type": "broadcast"},
}


def guinea_config(seed: int, policy: str = "greedy") -> dict:
    """Guinea / depletion archetype: high overlap, biomass decline."""
    cfg = {
        "grid_rows": 14, "grid_cols": 14,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 12,
        "base_biomass": 250, "catchability": 0.04,
        "price": 1200, "fixed_cost": 120, "travel_cost": 30,
        "max_days_at_sea": 30,
        "depletion_rate": 0.018, "regrowth_rate": 0.004,
        "seed": seed, "policy": policy,
        "dock": [0, 0], "illegal_entry": [13, 13],
        "productivity_sigma": 3.5, "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": "guinea",
    }
    if policy == "llm":
        cfg["llm_model"] = "gpt-4o-mini"
        cfg["llm_frequency"] = 3       # LLM decides every 3rd day (cost control)
        cfg["llm_temperature"] = 0.3   # low temp for reproducibility
    return cfg


def chile_config(seed: int, policy: str = "greedy") -> dict:
    """Chile / partition archetype: spatial separation, low overlap."""
    cfg = {
        "grid_rows": 16, "grid_cols": 16,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 8,
        "base_biomass": 250, "catchability": 0.03,
        "price": 1200, "fixed_cost": 120, "travel_cost": 40,
        "max_days_at_sea": 30,
        "depletion_rate": 0.012, "regrowth_rate": 0.005,
        "seed": seed, "policy": policy,
        "dock": [0, 0], "illegal_entry": [15, 15],
        "productivity_sigma": 3.0, "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": "chile",
    }
    if policy == "llm":
        cfg["llm_model"] = "gpt-4o-mini"
        cfg["llm_frequency"] = 3
        cfg["llm_temperature"] = 0.3
    return cfg


def philippines_config(seed: int, policy: str = "greedy") -> dict:
    """Philippines / overwhelm archetype: large illegal fleet, high displacement."""
    cfg = {
        "grid_rows": 14, "grid_cols": 14,
        "total_days": 200, "incursion_day": 60,
        "n_legal": 15, "n_illegal": 18,
        "base_biomass": 250, "catchability": 0.035,
        "price": 1200, "fixed_cost": 120, "travel_cost": 25,
        "max_days_at_sea": 30,
        "depletion_rate": 0.015, "regrowth_rate": 0.004,
        "seed": seed, "policy": policy,
        "dock": [0, 0], "illegal_entry": [13, 13],
        "productivity_sigma": 3.5, "productivity_background": 0.15,
        "choice_temperature": 500.0,
        "_label": "philippines",
    }
    if policy == "llm":
        cfg["llm_model"] = "gpt-4o-mini"
        cfg["llm_frequency"] = 3
        cfg["llm_temperature"] = 0.3
    return cfg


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
        mean_beliefs = statistics.mean(
            float(r["beliefs_active"]) for r in post_net
        ) if post_net else 0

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


def run_experiment(
    archetypes: list[str] | None = None,
    n_seeds: int = 3,
    policies: list[str] | None = None,
):
    """Run LLM vs Greedy social media experiment."""
    if archetypes is None:
        archetypes = ["guinea"]
    if policies is None:
        policies = ["greedy", "llm"]

    base_dir = Path("experiments/spatial_incursion_tests/runs/llm_social_media")
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_runs = len(archetypes) * len(ARMS) * len(policies) * n_seeds
    run_idx = 0
    t0 = time.time()

    for arch_name in archetypes:
        config_fn = ARCHETYPES[arch_name]
        for arm_name, arm_overrides in ARMS.items():
            for policy in policies:
                for seed_i in range(n_seeds):
                    run_idx += 1
                    seed = 42 + seed_i * 7

                    cfg = config_fn(seed, policy=policy)
                    cfg.update(arm_overrides)
                    cfg["_label"] = f"{arch_name}_{arm_name}_{policy}_s{seed_i}"

                    outdir = (base_dir / arch_name / arm_name
                              / policy / f"seed_{seed_i}")
                    outdir.mkdir(parents=True, exist_ok=True)

                    elapsed = time.time() - t0
                    print(f"\n[{run_idx}/{total_runs}] {elapsed:.0f}s | "
                          f"{arch_name}/{arm_name}/{policy}/seed{seed_i}")

                    sim = MinimalSim(cfg, outdir)
                    sim.run()

                    dd = compute_displacement_dd(
                        outdir / "metrics.csv", cfg["incursion_day"]
                    )
                    llm_calls = getattr(sim, "llm_call_count", 0)

                    results.append({
                        "archetype": arch_name,
                        "arm": arm_name,
                        "policy": policy,
                        "seed": seed_i,
                        "info_detection_prob": arm_overrides["info_detection_prob"],
                        "network_type": arm_overrides["network_type"],
                        "llm_calls": llm_calls,
                        **dd,
                    })

    # Save summary
    summary_path = base_dir / "experiment_summary.csv"
    if results:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Print comparison table
    elapsed = time.time() - t0
    print(f"\n{'='*90}")
    print(f"LLM vs GREEDY SOCIAL MEDIA EXPERIMENT ({elapsed:.0f}s, {total_runs} runs)")
    print(f"{'='*90}")

    for arch_name in archetypes:
        print(f"\n--- {arch_name.upper()} ---")
        print(f"{'Arm':<24} {'Policy':<8} {'Profit DD':>10} {'Overlap':>8} "
              f"{'Depletion':>10} {'Reports':>8} {'LLM calls':>10}")
        print("-" * 78)
        for arm_name in ARMS:
            for policy in policies:
                arm_results = [
                    r for r in results
                    if r["archetype"] == arch_name
                    and r["arm"] == arm_name
                    and r["policy"] == policy
                ]
                if not arm_results:
                    continue
                mean_dd = statistics.mean(r["profit_dd"] for r in arm_results)
                mean_overlap = statistics.mean(r["post_overlap"] for r in arm_results)
                mean_dep = statistics.mean(r["post_depletion"] for r in arm_results)
                mean_reports = statistics.mean(r["total_reports"] for r in arm_results)
                mean_llm = statistics.mean(r["llm_calls"] for r in arm_results)
                print(f"{arm_name:<24} {policy:<8} {mean_dd:>10.1f} "
                      f"{mean_overlap:>8.3f} {mean_dep:>10.5f} "
                      f"{mean_reports:>8.0f} {mean_llm:>10.0f}")

    # Compute differential response to social media
    print(f"\n{'='*90}")
    print("DIFFERENTIAL RESPONSE TO SOCIAL MEDIA (vs baseline)")
    print(f"{'='*90}")

    for arch_name in archetypes:
        print(f"\n--- {arch_name.upper()} ---")
        print(f"{'Arm':<24} {'Greedy DD':>10} {'LLM DD':>10} {'Diff':>10} "
              f"{'Interpretation':<30}")
        print("-" * 84)

        for policy in policies:
            baseline = [
                r for r in results
                if r["archetype"] == arch_name
                and r["arm"] == "baseline"
                and r["policy"] == policy
            ]
            if baseline:
                baseline_dd = statistics.mean(r["profit_dd"] for r in baseline)
                break
        else:
            continue

        greedy_baselines = {
            arm: statistics.mean(
                r["profit_dd"] for r in results
                if r["archetype"] == arch_name
                and r["arm"] == arm
                and r["policy"] == "greedy"
            )
            for arm in ARMS
            if any(r for r in results
                   if r["archetype"] == arch_name
                   and r["arm"] == arm
                   and r["policy"] == "greedy")
        }
        llm_baselines = {
            arm: statistics.mean(
                r["profit_dd"] for r in results
                if r["archetype"] == arch_name
                and r["arm"] == arm
                and r["policy"] == "llm"
            )
            for arm in ARMS
            if any(r for r in results
                   if r["archetype"] == arch_name
                   and r["arm"] == arm
                   and r["policy"] == "llm")
        }

        for arm_name in ARMS:
            if arm_name == "baseline":
                continue
            g_dd = greedy_baselines.get(arm_name)
            l_dd = llm_baselines.get(arm_name)
            if g_dd is not None and l_dd is not None:
                diff = l_dd - g_dd
                if abs(diff) < 5:
                    interp = "Similar response"
                elif diff > 0:
                    interp = "LLM benefits MORE from info"
                else:
                    interp = "LLM benefits LESS from info"
                print(f"{arm_name:<24} {g_dd:>10.1f} {l_dd:>10.1f} {diff:>+10.1f} "
                      f"{interp:<30}")

    print(f"\nSummary saved to {summary_path}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="LLM vs Greedy social media experiment"
    )
    parser.add_argument("--seeds", type=int, default=3,
                        help="Seeds per arm (default: 3)")
    parser.add_argument("--archetype", nargs="+", default=["guinea"],
                        choices=["guinea", "chile", "philippines"],
                        help="Archetypes to run (default: guinea)")
    parser.add_argument("--greedy-only", action="store_true",
                        help="Run greedy only (no LLM calls)")
    args = parser.parse_args()

    policies = ["greedy"] if args.greedy_only else ["greedy", "llm"]
    run_experiment(
        archetypes=args.archetype,
        n_seeds=args.seeds,
        policies=policies,
    )


if __name__ == "__main__":
    main()
