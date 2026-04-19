#!/usr/bin/env python3
"""Natural-language policy sandbox for IUU fishing displacement ABM.

The poor country's flight simulator: describe a policy in plain English,
the LLM translates it to ABM parameters, the simulation runs, and results
are compared against a no-policy baseline.

Usage:
  python policy_sandbox.py --country NGA \
    --policy "Establish marine protected areas covering 20% of our most
              productive fishing grounds, and deploy 3 patrol boats to
              guard them" \
    --seeds 5

  python policy_sandbox.py --country PER \
    --policy "Close all ports to IUU landings and share satellite data
              with our artisanal fleet so they can see 50% of dark vessels"

Requires: OPENAI_API_KEY environment variable (for LLM policy interpretation)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import csv
import time
from pathlib import Path
from typing import Dict, Any

from run_minimal import MinimalSim


# --- Country → ABM calibration ---

def load_country_card(iso3: str) -> dict:
    """Load structured data card for a country."""
    cards_path = Path(__file__).parent / "country_data_cards.json"
    if not cards_path.exists():
        raise FileNotFoundError(f"Missing {cards_path}. Run country_data_cards.py first.")
    cards = json.loads(cards_path.read_text())
    if iso3 not in cards:
        raise KeyError(f"Country {iso3} not in data cards. Available: {sorted(cards.keys())}")
    return cards[iso3]


def country_to_baseline_config(card: dict, seed: int = 42) -> dict:
    """Convert a country data card to ABM baseline config (no policy interventions).

    Calibration logic:
      - Effort ratio → illegal fleet size (log-scaled)
      - Grid size → scaled by total fleet
      - Enforcement quality → (nothing in baseline — that's the policy lever)
    """
    effort_ratio = card.get("effort_ratio", 1.0)
    import math
    n_illegal = max(3, min(20, int(math.log1p(effort_ratio) * 3)))
    n_legal = 15  # fixed: the LLM-controlled fleet

    total_fleet = n_legal + n_illegal
    grid_size = max(12, min(20, int(math.sqrt(total_fleet) * 4)))

    # Productivity centers: 3 hotspots biased offshore (away from dock)
    import random
    rng = random.Random(seed + 42)
    centers = []
    for _ in range(3):
        r = rng.randint(max(2, grid_size // 3), grid_size - 1)
        c = rng.randint(max(2, grid_size // 3), grid_size - 1)
        centers.append([r, c, rng.uniform(0.6, 1.0)])

    # Illegal entry: 2 port locations by default (opposite corners from dock)
    illegal_ports = [[grid_size - 1, grid_size - 1], [grid_size - 1, 0]]

    return {
        "grid_rows": grid_size,
        "grid_cols": grid_size,
        "total_days": 200,
        "incursion_day": 60,
        "n_legal": n_legal,
        "n_illegal": n_illegal,
        "base_biomass": 250,
        "catchability": 0.03,
        "price": 1200,
        "fixed_cost": 120,
        "travel_cost": 30,
        "max_days_at_sea": 30,
        "depletion_rate": 0.012,
        "regrowth_rate": 0.005,
        "seed": seed,
        "policy": "greedy",
        "dock": [0, 0],
        "illegal_entry": [grid_size - 1, grid_size - 1],
        "illegal_ports": illegal_ports,
        "productivity_centers": centers,
        "productivity_sigma": 3.5,
        "productivity_background": 0.15,
        # Policy levers: all at zero/off (baseline)
        "mpa_strategy": "none",
        "n_patrols": 0,
        "illegal_travel_cost": 30,  # same as legal (no subsidy differential)
        "info_detection_prob": 0.0,
        "illegal_max_hold": 0,
        "_label": f"baseline_{card['iso3']}",
    }


# --- LLM policy interpretation ---

POLICY_SCHEMA = """\
You are a fisheries policy simulator. Given a natural language policy description,
translate it into simulation parameters. Return a JSON object with ONLY the
parameters that the policy changes (omit unchanged ones).

Available policy levers:

1. MARINE PROTECTED AREAS (MPA):
   - mpa_strategy: "productivity" (protect most productive waters),
                    "boundary" (protect EEZ boundary),
                    "coastal" (protect near-shore),
                    "random" (random placement)
   - mpa_fraction: 0.0 to 0.5 (fraction of ocean cells to protect)

2. ENFORCEMENT PATROLS:
   - n_patrols: 1 to 10 (number of patrol boats)
   - patrol_strategy: "random" (random patrol), "mpa" (guard MPAs),
                      "hotspot" (patrol productive waters), "adaptive" (track illegal vessels)
   - patrol_detection_radius: 1 to 3 (detection range in grid cells)
   - patrol_detection_prob: 0.0 to 1.0 (probability of detecting illegal vessel in range)
   - patrol_penalty: "eject" (remove vessel), "fine" (monetary penalty), "both"

3. PORT STATE MEASURES (PSMA):
   - psma_closed_fraction: 0.0 to 1.0 (fraction of ports closed to illegal landings)
   - illegal_max_hold: 30 to 200 (tons of catch before vessel must offload at port)

4. FUEL SUBSIDY REFORM:
   - illegal_travel_cost: 30 to 120 (cost per grid cell for illegal fleet;
     30 = fully subsidized like today, 60 = halved subsidy, 120 = no subsidy)

5. INFORMATION / SATELLITE DATA SHARING:
   - info_detection_prob: 0.0 to 1.0 (fraction of illegal vessels visible to legal fleet;
     0.0 = fully dark, 0.5 = half visible, 1.0 = perfect information)

Respond with a JSON object only. Example:
{"mpa_strategy": "productivity", "mpa_fraction": 0.2, "n_patrols": 3, "patrol_strategy": "mpa"}
"""


def interpret_policy(policy_text: str, country_card: dict) -> dict:
    """Use LLM to translate natural language policy to ABM parameters."""
    try:
        import openai
    except ImportError:
        raise ImportError("pip install openai>=1.0.0")

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.strip().startswith("OPENAI_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip("\"'")

    client = openai.OpenAI(api_key=api_key)

    country_context = (
        f"Country: {country_card['country_name']} ({country_card['iso3']})\n"
        f"Dark-to-legal fishing effort ratio: {country_card.get('effort_ratio', 'unknown'):.1f}\n"
        f"Rule of law (percentile): {country_card.get('rule_of_law_pct', 'unknown')}\n"
        f"IUU response score (percentile): {country_card.get('iuu_response_pct', 'unknown')}\n"
        f"Fuel subsidies: ${country_card.get('fuel_subsidies_m', 0):.1f}M\n"
    )

    prompt = (
        f"{country_context}\n"
        f"Policy proposal:\n\"{policy_text}\"\n\n"
        f"Translate this policy into simulation parameters."
    )

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": POLICY_SCHEMA},
            {"role": "user", "content": prompt},
        ],
        max_tokens=300,
        temperature=0.1,
    )

    text = resp.choices[0].message.content.strip()
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:-1])
    return json.loads(text)


def apply_policy_params(base_config: dict, policy_params: dict) -> dict:
    """Apply LLM-interpreted policy parameters to a baseline config."""
    cfg = dict(base_config)

    # Direct pass-through parameters
    direct_keys = [
        "mpa_strategy", "mpa_fraction", "n_patrols", "patrol_strategy",
        "patrol_detection_radius", "patrol_detection_prob", "patrol_penalty",
        "illegal_travel_cost", "info_detection_prob", "illegal_max_hold",
    ]
    for k in direct_keys:
        if k in policy_params:
            cfg[k] = policy_params[k]

    # PSMA: convert closed_fraction to actual closed port indices
    if "psma_closed_fraction" in policy_params:
        frac = policy_params["psma_closed_fraction"]
        n_ports = len(cfg.get("illegal_ports", []))
        n_close = max(0, min(n_ports, int(n_ports * frac + 0.5)))
        cfg["psma_closed_ports"] = list(range(n_close))
        if cfg.get("illegal_max_hold", 0) == 0:
            cfg["illegal_max_hold"] = 80  # default hold capacity if PSMA activated

    cfg["_label"] = "policy_" + cfg.get("_label", "run").replace("baseline_", "")
    return cfg


# --- Simulation runner ---

def run_comparison(base_cfg: dict, policy_cfg: dict, outdir: Path) -> dict:
    """Run baseline and policy simulations, return comparison metrics."""
    baseline_dir = outdir / "baseline"
    policy_dir = outdir / "policy"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    policy_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Running BASELINE (no policy) ---")
    sim_base = MinimalSim(base_cfg, baseline_dir)
    sim_base.run()

    print("\n--- Running POLICY scenario ---")
    sim_policy = MinimalSim(policy_cfg, policy_dir)
    sim_policy.run()

    # Load and compare metrics
    base_metrics = _load_metrics(baseline_dir / "metrics.csv")
    policy_metrics = _load_metrics(policy_dir / "metrics.csv")

    incursion_day = base_cfg["incursion_day"]

    results = {}
    for label, metrics in [("baseline", base_metrics), ("policy", policy_metrics)]:
        pre = [m for m in metrics if m["day"] < incursion_day]
        post = [m for m in metrics if m["day"] >= incursion_day + 10]  # skip transition

        pre_profit = statistics.mean(m["legal_profit"] for m in pre) if pre else 0
        post_profit = statistics.mean(m["legal_profit"] for m in post) if post else 0
        pct_change = ((post_profit - pre_profit) / abs(pre_profit) * 100) if pre_profit else 0

        results[label] = {
            "pre_profit": round(pre_profit, 1),
            "post_profit": round(post_profit, 1),
            "profit_change_pct": round(pct_change, 1),
            "mean_depletion_post": round(
                statistics.mean(m["mean_depletion"] for m in post), 4
            ) if post else 0,
            "max_depletion_post": round(
                max(m["max_depletion"] for m in post), 4
            ) if post else 0,
        }

    # Compute policy impact
    base_change = results["baseline"]["profit_change_pct"]
    policy_change = results["policy"]["profit_change_pct"]
    results["policy_impact"] = {
        "displacement_reduction_pp": round(policy_change - base_change, 1),
        "depletion_reduction": round(
            results["baseline"]["mean_depletion_post"] - results["policy"]["mean_depletion_post"], 4
        ),
    }

    return results


def _load_metrics(path: Path) -> list:
    """Load metrics CSV into list of dicts with numeric types."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["day"] = int(r["day"])
        for k in ["legal_catch", "illegal_catch", "legal_profit", "illegal_profit",
                   "legal_dist", "illegal_dist", "overlap_rate",
                   "mean_depletion", "max_depletion"]:
            if k in r:
                r[k] = float(r[k])
        for k in ["legal_cells", "active_legal", "active_illegal"]:
            if k in r:
                r[k] = int(r[k])
    return rows


def summarize_results(country_card: dict, policy_text: str, policy_params: dict,
                      results: dict) -> str:
    """Generate human-readable summary of policy simulation results."""
    lines = [
        f"=== Policy Simulation: {country_card['country_name']} ===",
        f"",
        f"Policy: \"{policy_text}\"",
        f"",
        f"Translated parameters: {json.dumps(policy_params, indent=2)}",
        f"",
        f"--- Results ---",
        f"",
        f"{'Metric':<35} {'Baseline':>12} {'With Policy':>12} {'Impact':>12}",
        f"{'-'*71}",
    ]

    b = results["baseline"]
    p = results["policy"]
    imp = results["policy_impact"]

    lines.append(
        f"{'Legal fleet profit (pre-IUU)':<35} "
        f"{'$' + str(b['pre_profit']):>12} "
        f"{'$' + str(p['pre_profit']):>12} "
        f"{'—':>12}"
    )
    lines.append(
        f"{'Legal fleet profit (post-IUU)':<35} "
        f"{'$' + str(b['post_profit']):>12} "
        f"{'$' + str(p['post_profit']):>12} "
        f"{'—':>12}"
    )
    lines.append(
        f"{'Profit change from IUU (%)':<35} "
        f"{b['profit_change_pct']:>11.1f}% "
        f"{p['profit_change_pct']:>11.1f}% "
        f"{imp['displacement_reduction_pp']:>+11.1f}pp"
    )
    lines.append(
        f"{'Mean depletion (post-IUU)':<35} "
        f"{b['mean_depletion_post']:>12.4f} "
        f"{p['mean_depletion_post']:>12.4f} "
        f"{imp['depletion_reduction']:>+12.4f}"
    )

    # Interpretation
    lines.append("")
    if imp["displacement_reduction_pp"] > 5:
        lines.append(f"The policy substantially reduces displacement by "
                     f"{imp['displacement_reduction_pp']:.1f} percentage points.")
    elif imp["displacement_reduction_pp"] > 0:
        lines.append(f"The policy modestly reduces displacement by "
                     f"{imp['displacement_reduction_pp']:.1f} percentage points.")
    elif imp["displacement_reduction_pp"] > -2:
        lines.append("The policy has negligible impact on displacement.")
    else:
        lines.append(f"WARNING: The policy INCREASES displacement by "
                     f"{abs(imp['displacement_reduction_pp']):.1f} percentage points. "
                     f"Consider alternative approaches.")

    if imp["depletion_reduction"] > 0.001:
        lines.append(f"Fishery health improves (depletion reduced by "
                     f"{imp['depletion_reduction']:.4f}).")

    return "\n".join(lines)


# --- Main ---

def main():
    parser = argparse.ArgumentParser(
        description="Natural-language policy sandbox for IUU fishing ABM"
    )
    parser.add_argument("--country", required=True,
                        help="ISO3 country code (e.g., NGA, PER, PHL)")
    parser.add_argument("--policy", required=True,
                        help="Natural language policy description")
    parser.add_argument("--seeds", type=int, default=1,
                        help="Number of random seeds for Monte Carlo (default 1)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default: runs/sandbox_{iso3})")
    parser.add_argument("--no-llm-interpret", action="store_true",
                        help="Skip LLM interpretation; use --params-json instead")
    parser.add_argument("--params-json", type=str, default=None,
                        help="Direct JSON policy params (bypasses LLM)")
    args = parser.parse_args()

    # Load country data
    card = load_country_card(args.country.upper())
    print(f"Country: {card['country_name']} ({card['iso3']})")
    print(f"  Effort ratio: {card.get('effort_ratio', 'N/A')}")
    print(f"  Rule of law percentile: {card.get('rule_of_law_pct', 'N/A')}")

    # Interpret policy
    if args.params_json:
        policy_params = json.loads(args.params_json)
        print(f"\nDirect policy params: {json.dumps(policy_params, indent=2)}")
    elif args.no_llm_interpret:
        raise ValueError("Must provide --params-json when using --no-llm-interpret")
    else:
        print(f"\nPolicy: \"{args.policy}\"")
        print("Interpreting policy with LLM...")
        policy_params = interpret_policy(args.policy, card)
        print(f"Interpreted params: {json.dumps(policy_params, indent=2)}")

    # Run simulations
    outdir = args.output or Path("experiments/spatial_incursion_tests/runs") / f"sandbox_{card['iso3'].lower()}"

    all_results = []
    for seed_i in range(args.seeds):
        seed = 42 + seed_i * 7
        print(f"\n{'='*60}")
        print(f"Seed {seed_i + 1}/{args.seeds} (seed={seed})")
        print(f"{'='*60}")

        base_cfg = country_to_baseline_config(card, seed=seed)
        policy_cfg = apply_policy_params(base_cfg, policy_params)

        seed_dir = outdir / f"seed_{seed}" if args.seeds > 1 else outdir
        results = run_comparison(base_cfg, policy_cfg, seed_dir)
        all_results.append(results)

    # Aggregate across seeds
    if args.seeds > 1:
        avg_results = {
            "baseline": {
                k: round(statistics.mean(r["baseline"][k] for r in all_results), 1)
                for k in all_results[0]["baseline"]
            },
            "policy": {
                k: round(statistics.mean(r["policy"][k] for r in all_results), 1)
                for k in all_results[0]["policy"]
            },
            "policy_impact": {
                k: round(statistics.mean(r["policy_impact"][k] for r in all_results), 1)
                for k in all_results[0]["policy_impact"]
            },
        }
    else:
        avg_results = all_results[0]

    # Summary
    summary = summarize_results(card, args.policy, policy_params, avg_results)
    print(f"\n{'='*71}")
    print(summary)
    print(f"{'='*71}")

    # Save results
    results_path = outdir / "sandbox_results.json"
    outdir.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps({
        "country": card["iso3"],
        "policy_text": args.policy,
        "policy_params": policy_params,
        "seeds": args.seeds,
        "results": avg_results,
        "all_seed_results": all_results,
    }, indent=2))
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
