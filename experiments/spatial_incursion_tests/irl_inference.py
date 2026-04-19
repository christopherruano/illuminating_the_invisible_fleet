#!/usr/bin/env python3
"""Inverse Reinforcement Learning: infer utility weights from observed trajectories.

Under the ABM's logit choice model (McFadden 1974), we can estimate the utility
weights that rationalize observed fishing trajectories. This provides an empirical
check on the ABM's assumed utility structure.

Two specifications:

  Spec A (structural): V_j = w * expected_profit(cell_j)
    Tests whether the ABM's composite utility function is correct.
    If model is well-specified, w ≈ 1.

  Spec B (decomposed): V_j = w_rev * revenue_j - w_cost * cost_j
    Tests whether fishers weight revenue and cost equally.
    If rational, w_rev ≈ w_cost.

Key identification assumption: previous day's vessel positions approximate the
state fishers observe at decision time. This is reasonable because:
  - Fishers make local moves (neighbors only)
  - The ABM's sequential update means some fishers see stale info anyway
  - Gumbel noise already introduces substantial stochasticity

Usage:
  python irl_inference.py --archetype guinea --seeds 3
  python irl_inference.py --archetype chile --seeds 5
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from scipy.optimize import minimize
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from run_minimal import MinimalSim

Coord = Tuple[int, int]


def load_agent_history(path: Path) -> List[dict]:
    """Load agent history CSV."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["day"] = int(r["day"])
        r["fisher_id"] = r["fisher_id"]
        r["row"] = int(r["row"])
        r["col"] = int(r["col"])
        r["daily_profit"] = float(r["daily_profit"])
        r["daily_catch"] = float(r["daily_catch"])
        r["dist_from_dock"] = int(r["dist_from_dock"])
    return rows


def extract_choice_sequences(agent_data: List[dict], role: str = "legal") -> List[List[dict]]:
    """Extract sequences of daily choices for each fisher."""
    filtered = [a for a in agent_data if a["role"] == role]
    by_fisher = {}
    for a in filtered:
        fid = a["fisher_id"]
        by_fisher.setdefault(fid, []).append(a)

    trajectories = []
    for fid, history in by_fisher.items():
        history.sort(key=lambda x: x["day"])
        trajectories.append(history)
    return trajectories


def build_day_positions(agent_data: List[dict]) -> Dict[int, Dict[Coord, int]]:
    """Build vessel count maps for each day from agent history.

    Returns {day: {(row,col): n_vessels}}.
    Uses ALL vessels (legal + illegal) since that's what fishers observe.
    """
    by_day = {}
    for a in agent_data:
        day = a["day"]
        pos = (a["row"], a["col"])
        if day not in by_day:
            by_day[day] = {}
        by_day[day][pos] = by_day[day].get(pos, 0) + 1
    return by_day


# --- Spec A: structural expected profit ---

def nll_structural(
    weights: list,
    choice_data: List[dict],
    tau: float,
) -> float:
    """Negative log-likelihood for structural spec: V = w * expected_profit.

    weights: [w_profit]
    """
    w = weights[0]
    nll = 0.0

    for obs in choice_data:
        v_chosen = w * obs["chosen"]["expected_profit"] / tau

        utilities = [w * alt["expected_profit"] / tau for alt in obs["alternatives"]]

        max_u = max(utilities)
        log_denom = max_u + math.log(sum(math.exp(u - max_u) for u in utilities))
        nll -= (v_chosen - log_denom)

    return nll


# --- Spec B: decomposed revenue vs cost ---

def nll_decomposed(
    weights: list,
    choice_data: List[dict],
    tau: float,
) -> float:
    """Negative log-likelihood for decomposed spec: V = w_rev * revenue - w_cost * cost.

    weights: [w_revenue, w_cost]
    """
    w_rev, w_cost = weights
    nll = 0.0

    for obs in choice_data:
        chosen = obs["chosen"]
        v_chosen = (w_rev * chosen["revenue"] - w_cost * chosen["cost"]) / tau

        utilities = []
        for alt in obs["alternatives"]:
            v = (w_rev * alt["revenue"] - w_cost * alt["cost"]) / tau
            utilities.append(v)

        max_u = max(utilities)
        log_denom = max_u + math.log(sum(math.exp(u - max_u) for u in utilities))
        nll -= (v_chosen - log_denom)

    return nll


# --- Spec C: free tau estimation ---

def nll_free_tau(
    params: list,
    choice_data: List[dict],
) -> float:
    """Negative log-likelihood with free temperature: V = expected_profit / tau.

    params: [log_tau] (log-transform ensures tau > 0)
    Equivalent to Spec A with w=1 and free tau.
    """
    tau = math.exp(params[0])
    nll = 0.0

    for obs in choice_data:
        v_chosen = obs["chosen"]["expected_profit"] / tau

        utilities = [alt["expected_profit"] / tau for alt in obs["alternatives"]]

        max_u = max(utilities)
        log_denom = max_u + math.log(sum(math.exp(u - max_u) for u in utilities))
        nll -= (v_chosen - log_denom)

    return nll


def bootstrap_weights(choice_data: List[dict], tau: float,
                       n_boot: int = 200, seed: int = 42) -> dict:
    """Bootstrap confidence intervals for IRL weight estimates.

    Resamples choice observations with replacement and re-estimates
    weights for each bootstrap sample. Returns means and 95% CIs.
    """
    rng = random.Random(seed)
    n = len(choice_data)

    boot_w_profit = []
    boot_w_rev = []
    boot_w_cost = []

    for b in range(n_boot):
        # Resample with replacement
        sample = [choice_data[rng.randint(0, n - 1)] for _ in range(n)]

        # Spec A
        res_a = minimize(nll_structural, [1.0], args=(sample, tau),
                         method="Nelder-Mead",
                         options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
        boot_w_profit.append(res_a.x[0])

        # Spec B
        res_b = minimize(nll_decomposed, [1.0, 1.0], args=(sample, tau),
                         method="Nelder-Mead",
                         options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
        boot_w_rev.append(res_b.x[0])
        boot_w_cost.append(res_b.x[1])

    boot_w_profit.sort()
    boot_w_rev.sort()
    boot_w_cost.sort()

    lo_idx = int(n_boot * 0.025)
    hi_idx = int(n_boot * 0.975)

    return {
        "w_profit": {
            "mean": round(statistics.mean(boot_w_profit), 4),
            "ci_lo": round(boot_w_profit[lo_idx], 4),
            "ci_hi": round(boot_w_profit[hi_idx], 4),
        },
        "w_revenue": {
            "mean": round(statistics.mean(boot_w_rev), 4),
            "ci_lo": round(boot_w_rev[lo_idx], 4),
            "ci_hi": round(boot_w_rev[hi_idx], 4),
        },
        "w_cost": {
            "mean": round(statistics.mean(boot_w_cost), 4),
            "ci_lo": round(boot_w_cost[lo_idx], 4),
            "ci_hi": round(boot_w_cost[hi_idx], 4),
        },
    }


def compute_cell_features(
    cell: Coord,
    vessel_counts: Dict[Coord, int],
    productivity: Dict[Coord, float],
    depletion: Dict[Coord, float],
    biomass_base: float,
    catchability: float,
    price: float,
    fixed_cost: float,
    travel_cost: float,
    dock: Coord,
) -> dict:
    """Compute features for a candidate cell, matching the ABM's _expected_profit.

    Returns dict with expected_profit, revenue, cost components.
    """
    # Dynamic biomass (matches ABM's _biomass method)
    prod = productivity.get(cell, 0.0)
    dep = depletion.get(cell, 0.0)
    biomass = max(0.0, biomass_base * prod * (1 - dep))

    # Vessel count: use previous day's count + 1 (fisher is considering moving here)
    n_vessels = vessel_counts.get(cell, 0) + 1

    # Revenue and cost (matches ABM's _expected_profit for legal fishers)
    catch = catchability * biomass / max(1, n_vessels)
    revenue = catch * price
    dist = abs(cell[0] - dock[0]) + abs(cell[1] - dock[1])
    cost = fixed_cost + dist * travel_cost
    expected_profit = revenue - cost

    return {
        "expected_profit": expected_profit,
        "revenue": revenue,
        "cost": cost,
        "biomass": biomass,
        "distance": dist,
        "n_vessels": n_vessels,
    }


def infer_weights_from_abm(
    archetype: str = "guinea",
    n_seeds: int = 3,
    tau: float = None,
) -> dict:
    """Run ABM simulations and infer utility weights from resulting trajectories.

    If tau is None, uses the archetype's choice_temperature (matching the DGP).
    """
    if not HAS_SCIPY:
        raise ImportError("scipy required: pip install scipy")

    from run_moment_matching import ARCHETYPES

    base_dir = Path("experiments/spatial_incursion_tests/runs/irl")
    base_dir.mkdir(parents=True, exist_ok=True)

    all_choice_data = []
    t0 = time.time()

    # Use archetype's choice_temperature if tau not specified
    if tau is None:
        tau = ARCHETYPES[archetype].get("choice_temperature", 500.0)
        print(f"  Using archetype choice_temperature: tau={tau}")

    for seed_i in range(n_seeds):
        seed = 42 + seed_i * 7
        cfg = ARCHETYPES[archetype].copy()
        cfg["seed"] = seed
        cfg["track_agents"] = True
        cfg["_label"] = f"irl_{archetype}_s{seed_i}"

        outdir = base_dir / archetype / f"seed_{seed_i}"
        outdir.mkdir(parents=True, exist_ok=True)

        print(f"  Running ABM: {archetype} seed={seed_i}")
        sim = MinimalSim(cfg, outdir)
        sim.run()

        # Extract choice data from agent history
        agent_data = load_agent_history(outdir / "agent_history.csv")
        trajectories = extract_choice_sequences(agent_data, role="legal")

        # Build per-day vessel position maps (for "previous day" state)
        day_positions = build_day_positions(agent_data)

        # Reconstruct choice situations
        grid_rows, grid_cols = cfg["grid_rows"], cfg["grid_cols"]
        dock = (cfg["dock"][0], cfg["dock"][1])

        for traj in trajectories:
            for t in range(1, len(traj)):
                prev = traj[t - 1]
                curr = traj[t]
                prev_pos = (prev["row"], prev["col"])
                curr_pos = (curr["row"], curr["col"])

                # Choice set = neighbors of previous position
                neighbors = [(prev_pos[0] + dr, prev_pos[1] + dc)
                             for dr, dc in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]]
                neighbors = [(r, c) for r, c in neighbors
                             if 0 <= r < grid_rows and 0 <= c < grid_cols]

                if curr_pos not in neighbors:
                    continue  # skip dock resets or other jumps

                # Use PREVIOUS day's vessel positions as decision-time state
                prev_day = prev["day"]
                vessel_counts = day_positions.get(prev_day, {})

                # Use depletion snapshot from decision day
                day_depletion = sim.depletion_history.get(curr["day"], {})

                # Build choice observation with structural features
                alt_features = []
                chosen_features = None
                for cell in neighbors:
                    feat = compute_cell_features(
                        cell, vessel_counts, sim.productivity, day_depletion,
                        sim.biomass_base, sim.q, sim.price,
                        sim.fixed_cost, sim.travel_cost, dock,
                    )
                    alt_features.append(feat)
                    if cell == curr_pos:
                        chosen_features = feat

                if chosen_features is not None:
                    all_choice_data.append({
                        "chosen": chosen_features,
                        "alternatives": alt_features,
                    })

    n_obs = len(all_choice_data)
    print(f"\n  Extracted {n_obs} choice observations from {n_seeds} seeds")

    # --- Spec A: structural (single weight on expected_profit) ---
    print("\n  Spec A: V = w * expected_profit ...")
    result_a = minimize(
        nll_structural,
        [1.0],
        args=(all_choice_data, tau),
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-8},
    )
    w_profit = result_a.x[0]

    # --- Spec B: decomposed (revenue vs cost weights) ---
    print("  Spec B: V = w_rev * revenue - w_cost * cost ...")
    result_b = minimize(
        nll_decomposed,
        [1.0, 1.0],
        args=(all_choice_data, tau),
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-8},
    )
    w_rev, w_cost = result_b.x

    # --- Spec C: free tau (w=1, estimate tau) ---
    print("  Spec C: V = expected_profit / tau (free tau) ...")
    result_c = minimize(
        nll_free_tau,
        [math.log(tau)],  # initialize at archetype's tau
        args=(all_choice_data,),
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-8},
    )
    estimated_tau = math.exp(result_c.x[0])

    elapsed = time.time() - t0

    # Log-likelihood ratio test: Spec B vs Spec A
    ll_a = -result_a.fun
    ll_b = -result_b.fun
    ll_c = -result_c.fun
    lr_stat = 2 * (ll_b - ll_a)  # chi-sq with 1 df

    # McFadden pseudo-R² (vs null model where all weights = 0)
    null_ll = -n_obs * math.log(5)  # ~5 neighbors, uniform choice
    pseudo_r2_a = 1 - (result_a.fun / (-null_ll)) if null_ll != 0 else 0
    pseudo_r2_b = 1 - (result_b.fun / (-null_ll)) if null_ll != 0 else 0
    pseudo_r2_c = 1 - (result_c.fun / (-null_ll)) if null_ll != 0 else 0

    # Bootstrap confidence intervals (200 resamples)
    print("  Running bootstrap (200 resamples)...")
    boot_ci = bootstrap_weights(all_choice_data, tau, n_boot=200)

    elapsed = time.time() - t0

    # Print results
    print(f"\n{'='*65}")
    print(f"IRL INFERENCE RESULTS: {archetype}")
    print(f"{'='*65}")
    print(f"Observations: {n_obs}")
    print(f"Temperature (tau): {tau}")
    print(f"\nSpec A — Structural: V = w * expected_profit")
    print(f"  w_profit:     {w_profit:>8.4f}  95% CI [{boot_ci['w_profit']['ci_lo']:.4f}, "
          f"{boot_ci['w_profit']['ci_hi']:.4f}]")
    print(f"  Converged:    {result_a.success}")
    print(f"  NLL:          {result_a.fun:.2f}  |  Pseudo-R²: {pseudo_r2_a:.4f}")
    print(f"\nSpec B — Decomposed: V = w_rev * revenue - w_cost * cost")
    print(f"  w_revenue:    {w_rev:>8.4f}  95% CI [{boot_ci['w_revenue']['ci_lo']:.4f}, "
          f"{boot_ci['w_revenue']['ci_hi']:.4f}]")
    print(f"  w_cost:       {w_cost:>8.4f}  95% CI [{boot_ci['w_cost']['ci_lo']:.4f}, "
          f"{boot_ci['w_cost']['ci_hi']:.4f}]")
    print(f"  Ratio w_rev/w_cost: {w_rev/w_cost:.3f}")
    print(f"  Converged:    {result_b.success}")
    print(f"  NLL:          {result_b.fun:.2f}  |  Pseudo-R²: {pseudo_r2_b:.4f}")
    print(f"\nSpec C — Free tau: V = expected_profit / tau_hat")
    print(f"  tau_hat:      {estimated_tau:>8.1f}  (DGP tau: {tau})")
    print(f"  Ratio tau_hat/tau: {estimated_tau/tau:.3f}")
    print(f"  NLL:          {result_c.fun:.2f}  |  Pseudo-R²: {pseudo_r2_c:.4f}")
    print(f"  Interpretation: tau_hat > tau means fishers appear noisier than DGP")
    print(f"    (expected — IRL uses proxied state, not true decision-time state)")
    print(f"\nLR test (Spec B vs A): {lr_stat:.3f} (chi²(1), p<0.05 if >3.84)")
    print(f"Elapsed: {elapsed:.1f}s")

    output = {
        "archetype": archetype,
        "n_seeds": n_seeds,
        "n_observations": n_obs,
        "tau": tau,
        "spec_a": {
            "w_profit": round(float(w_profit), 6),
            "nll": round(float(result_a.fun), 2),
            "pseudo_r2": round(pseudo_r2_a, 4),
            "converged": bool(result_a.success),
            "bootstrap_ci": boot_ci["w_profit"],
        },
        "spec_b": {
            "w_revenue": round(float(w_rev), 6),
            "w_cost": round(float(w_cost), 6),
            "ratio": round(float(w_rev / w_cost), 4) if w_cost != 0 else None,
            "nll": round(float(result_b.fun), 2),
            "pseudo_r2": round(pseudo_r2_b, 4),
            "converged": bool(result_b.success),
            "bootstrap_ci_rev": boot_ci["w_revenue"],
            "bootstrap_ci_cost": boot_ci["w_cost"],
        },
        "spec_c": {
            "estimated_tau": round(float(estimated_tau), 1),
            "tau_ratio": round(float(estimated_tau / tau), 3),
            "nll": round(float(result_c.fun), 2),
            "pseudo_r2": round(pseudo_r2_c, 4),
            "converged": bool(result_c.success),
        },
        "lr_stat": round(lr_stat, 3),
        "elapsed_seconds": round(elapsed, 1),
    }

    results_path = base_dir / f"irl_results_{archetype}.json"
    results_path.write_text(json.dumps(output, indent=2))
    print(f"\nResults saved to {results_path}")

    return output


def main():
    import argparse
    parser = argparse.ArgumentParser(description="IRL inference from ABM trajectories")
    parser.add_argument("--archetype", type=str, default="guinea",
                        choices=["guinea", "chile", "philippines"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--tau", type=float, default=None,
                        help="Temperature (default: archetype's choice_temperature)")
    args = parser.parse_args()

    infer_weights_from_abm(
        archetype=args.archetype,
        n_seeds=args.seeds,
        tau=args.tau,
    )


if __name__ == "__main__":
    main()
