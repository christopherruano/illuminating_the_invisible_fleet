#!/usr/bin/env python3
"""Transfer learning: hierarchical priors from multi-country ABC posteriors.

Uses posteriors from countries with good data to build informative priors for
new countries with sparse data. The hierarchical structure:

  Level 1 (global): theta ~ Normal(mu_global, sigma_global)
  Level 2 (country): theta_c | theta ~ Normal(theta, sigma_country)

Implementation via empirical Bayes:
  1. Run ABC on 2-3 well-characterized countries
  2. Pool accepted parameter draws to estimate mu_global, sigma_global
  3. Use pooled posterior as informative prior for new countries
  4. Run ABC with narrower prior → faster convergence

Usage:
  python transfer_learning.py --source NGA JPN PER --target CHL
  python transfer_learning.py --source NGA JPN --target PHL --n-draws 200
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path

from policy_sandbox import load_country_card, _load_metrics
from run_minimal import MinimalSim
from abc_calibration import (
    PARAM_PRIORS, draw_params, build_config,
    compute_summary_stats, multi_distance, abc_rejection_sampling,
)


def load_or_run_abc(iso3: str, n_draws: int = 500, epsilon: float = 0.05) -> dict:
    """Load existing ABC results or run new calibration.

    Only loads cached results if they match the requested epsilon.
    This prevents reusing results from a generous epsilon (0.2)
    when a tight epsilon (0.05) is needed.
    """
    results_path = (Path("experiments/spatial_incursion_tests/runs")
                    / f"abc_{iso3.lower()}" / "abc_results.json")
    if results_path.exists():
        cached = json.loads(results_path.read_text())
        cached_eps = cached.get("epsilon", 0.2)
        if abs(cached_eps - epsilon) < 0.001:
            print(f"  Loading existing ABC posterior for {iso3} (epsilon={cached_eps})")
            return cached
        else:
            print(f"  Cached ABC for {iso3} has epsilon={cached_eps}, "
                  f"need epsilon={epsilon}. Re-running...")

    print(f"  Running ABC for {iso3} ({n_draws} draws, epsilon={epsilon})...")
    outdir = (Path("experiments/spatial_incursion_tests/runs")
              / f"abc_{iso3.lower()}_eps{int(epsilon*100):02d}")
    return abc_rejection_sampling(iso3, n_draws=n_draws, epsilon=epsilon, outdir=outdir)


def build_hierarchical_prior(source_results: list) -> dict:
    """Build hierarchical prior from multiple country posteriors.

    For each parameter, compute:
      - Grand mean: weighted average of country posterior means
      - Grand std: inflated pooled standard deviation
      - Prior range: mu ± 2*sigma (clipped to original prior bounds)
    """
    hierarchical = {}

    for param, (orig_lo, orig_hi) in PARAM_PRIORS.items():
        country_means = []
        country_stds = []
        country_ns = []

        for result in source_results:
            post = result.get("posterior", {}).get(param, {})
            if post and post.get("n", 0) > 0:
                country_means.append(post["mean"])
                country_stds.append(post.get("std", 0))
                country_ns.append(post["n"])

        if not country_means:
            # No data: fall back to original prior
            hierarchical[param] = {
                "mean": (orig_lo + orig_hi) / 2,
                "std": (orig_hi - orig_lo) / 4,
                "lo": orig_lo,
                "hi": orig_hi,
                "source": "original_prior",
            }
            continue

        # Weighted grand mean (by number of accepted draws)
        total_n = sum(country_ns)
        grand_mean = sum(m * n for m, n in zip(country_means, country_ns)) / total_n

        # Pooled variance: between-country + within-country
        between_var = statistics.variance(country_means) if len(country_means) > 1 else 0
        within_var = statistics.mean(s ** 2 for s in country_stds) if country_stds else 0
        grand_std = math.sqrt(between_var + within_var)

        # Informative prior: mu ± 2*sigma, clipped to original bounds
        prior_lo = max(orig_lo, grand_mean - 2 * grand_std)
        prior_hi = min(orig_hi, grand_mean + 2 * grand_std)

        # Ensure non-degenerate range
        if prior_hi - prior_lo < (orig_hi - orig_lo) * 0.1:
            prior_lo = max(orig_lo, grand_mean - (orig_hi - orig_lo) * 0.1)
            prior_hi = min(orig_hi, grand_mean + (orig_hi - orig_lo) * 0.1)

        hierarchical[param] = {
            "mean": round(grand_mean, 4),
            "std": round(grand_std, 4),
            "lo": round(prior_lo, 4),
            "hi": round(prior_hi, 4),
            "source": "hierarchical",
            "n_countries": len(country_means),
        }

    return hierarchical


def draw_from_hierarchical(rng: random.Random, hierarchical_prior: dict) -> dict:
    """Draw parameters from the hierarchical prior (truncated normal approx as uniform)."""
    drawn = {}
    for param, prior in hierarchical_prior.items():
        # Use narrowed uniform prior (hierarchical bounds)
        drawn[param] = round(rng.uniform(prior["lo"], prior["hi"]), 4)
    return drawn


def transfer_abc(
    source_countries: list,
    target_country: str,
    n_draws_source: int = 500,
    n_draws_target: int = 500,
    epsilon: float = 0.05,
) -> dict:
    """Run transfer learning ABC: build hierarchical prior from sources, apply to target.

    Key improvement over v1: tighter epsilon (0.05 vs 0.2). With epsilon=0.2,
    acceptance rate was ~62% even with flat priors — no room for the hierarchical
    prior to help. At epsilon=0.05, flat prior acceptance drops to ~5-15%,
    leaving room for the informative prior to improve efficiency.
    """
    base_dir = Path("experiments/spatial_incursion_tests/runs/transfer_v2")
    base_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"TRANSFER LEARNING ABC v2")
    print(f"Source countries: {source_countries}")
    print(f"Target country: {target_country}")
    print(f"Epsilon: {epsilon}")
    print(f"{'='*60}")

    t0 = time.time()

    # Step 1: Get ABC posteriors from source countries (use tighter epsilon)
    print("\n--- Step 1: Source country posteriors ---")
    source_results = []
    for iso3 in source_countries:
        result = load_or_run_abc(iso3, n_draws=n_draws_source, epsilon=epsilon)
        source_results.append(result)

    # Step 2: Build hierarchical prior
    print("\n--- Step 2: Hierarchical prior ---")
    hierarchical = build_hierarchical_prior(source_results)

    print(f"\n{'Parameter':<22} {'Original Prior':>18} {'Hierarchical Prior':>22} {'Narrowed?':>10}")
    print("-" * 72)
    any_narrowed = False
    for param, (orig_lo, orig_hi) in PARAM_PRIORS.items():
        h = hierarchical[param]
        orig_width = orig_hi - orig_lo
        hier_width = h['hi'] - h['lo']
        narrowed = hier_width < orig_width * 0.95
        if narrowed:
            any_narrowed = True
        print(f"{param:<22} [{orig_lo:.3f}, {orig_hi:.3f}]   "
              f"[{h['lo']:.4f}, {h['hi']:.4f}]  {'YES' if narrowed else 'no':>6}")

    if not any_narrowed:
        print("\n  WARNING: No parameters narrowed. Between-country variance exceeds within.")
        print("  This is an honest null: source countries are too heterogeneous to inform target.")

    # Step 3: Run ABC on target with hierarchical prior
    print(f"\n--- Step 3: Target ABC ({target_country}) with hierarchical prior ---")
    card = load_country_card(target_country)
    observed_beta = card.get("real_beta", 0.0)
    observed_target = observed_beta * -100

    outdir = base_dir / target_country.lower()
    outdir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(99999)
    accepted_transfer = []
    all_draws = []

    for i in range(n_draws_target):
        drawn = draw_from_hierarchical(rng, hierarchical)
        seed = 42 + i * 3
        cfg = build_config(drawn, card, seed)

        draw_dir = outdir / f"draw_{i}"
        draw_dir.mkdir(parents=True, exist_ok=True)

        sim = MinimalSim(cfg, draw_dir)
        sim.run()

        stats = compute_summary_stats(draw_dir / "metrics.csv", cfg["incursion_day"])
        simulated = stats["early_profit_change_pct"]
        distance = abs(simulated - observed_target) / 100

        is_accepted = distance < epsilon
        record = {
            "draw_id": i,
            "params": drawn,
            "stats": stats,
            "distance": round(distance, 4),
            "accepted": is_accepted,
        }
        all_draws.append(record)
        if is_accepted:
            accepted_transfer.append(record)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{n_draws_target}] {elapsed:.0f}s | "
                  f"accepted: {len(accepted_transfer)}/{i+1} "
                  f"({len(accepted_transfer)/(i+1)*100:.0f}%)")

    # Step 4: Also run baseline ABC (flat prior) for comparison
    print(f"\n--- Step 4: Baseline ABC (flat prior) for comparison ---")
    baseline_dir = base_dir / f"{target_country.lower()}_baseline"
    baseline_result = abc_rejection_sampling(
        target_country, n_draws=n_draws_target, epsilon=epsilon,
        outdir=baseline_dir,
    )
    baseline_rate = baseline_result.get("acceptance_rate", 0)

    # Compute transfer acceptance rate
    transfer_rate = len(accepted_transfer) / n_draws_target if n_draws_target > 0 else 0

    # Transfer posterior
    transfer_posterior = {}
    if accepted_transfer:
        for param in PARAM_PRIORS:
            values = [a["params"][param] for a in accepted_transfer]
            transfer_posterior[param] = {
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0,
                "n": len(values),
            }

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"TRANSFER LEARNING RESULTS: {target_country}")
    print(f"{'='*60}")
    print(f"Epsilon: {epsilon}")
    print(f"Baseline acceptance rate: {baseline_rate:.1%} "
          f"({baseline_result.get('n_accepted', 0)}/{n_draws_target})")
    print(f"Transfer acceptance rate: {transfer_rate:.1%} "
          f"({len(accepted_transfer)}/{n_draws_target})")
    if baseline_rate > 0:
        improvement = (transfer_rate / baseline_rate - 1) * 100
        print(f"Efficiency gain: {improvement:+.0f}%")
    else:
        improvement = float("inf") if transfer_rate > 0 else 0.0
        print(f"Baseline accepts zero — transfer {'does' if transfer_rate > 0 else 'also does not'} accept")

    if transfer_posterior:
        print(f"\n{'Parameter':<22} {'Baseline':>12} {'Transfer':>12}")
        print("-" * 46)
        for param in PARAM_PRIORS:
            bp = baseline_result.get("posterior", {}).get(param, {})
            tp = transfer_posterior.get(param, {})
            b_mean = bp.get("mean", "N/A")
            t_mean = tp.get("mean", "N/A")
            b_str = f"{b_mean:.4f}" if isinstance(b_mean, (int, float)) else b_mean
            t_str = f"{t_mean:.4f}" if isinstance(t_mean, (int, float)) else t_mean
            print(f"{param:<22} {b_str:>12} {t_str:>12}")

    # Save
    output = {
        "source_countries": source_countries,
        "target_country": target_country,
        "epsilon": epsilon,
        "n_draws": n_draws_target,
        "hierarchical_prior": hierarchical,
        "baseline_acceptance_rate": round(baseline_rate, 4),
        "transfer_acceptance_rate": round(transfer_rate, 4),
        "n_accepted_transfer": len(accepted_transfer),
        "n_accepted_baseline": baseline_result.get("n_accepted", 0),
        "efficiency_gain_pct": round(improvement, 1) if isinstance(improvement, float) and improvement != float("inf") else None,
        "transfer_posterior": transfer_posterior,
        "elapsed_seconds": round(elapsed, 1),
    }
    results_path = outdir / "transfer_results.json"
    results_path.write_text(json.dumps(output, indent=2))
    print(f"\nResults saved to {results_path}")

    return output


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Transfer learning for ABM calibration")
    parser.add_argument("--source", nargs="+", required=True, help="Source country ISO3 codes")
    parser.add_argument("--target", required=True, help="Target country ISO3 code")
    parser.add_argument("--n-draws", type=int, default=500)
    parser.add_argument("--epsilon", type=float, default=0.05)
    args = parser.parse_args()

    transfer_abc(
        source_countries=[s.upper() for s in args.source],
        target_country=args.target.upper(),
        n_draws_target=args.n_draws,
        epsilon=args.epsilon,
    )


if __name__ == "__main__":
    main()
