#!/usr/bin/env python3
"""Ablation study: mechanical ABM only (no LLM agents).

Runs the same 20 validation scenarios through the ABM with shock_env
but client=None, so agents use default greedy strategies. This isolates
the contribution of the behavioral type mixture model from the
mechanical shock inference logic (_infer_shock_env).

Compares against the full homo silicus results to quantify the LLM
agents' marginal contribution.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from comprehensive_validation import (
    VALIDATION_SCENARIOS, HARD_SCENARIOS,
)
from llm_agent_abm import (
    _infer_shock_env, compute_shock_effect, init_eez_params_heuristic,
    run_homo_silicus_abm,
)

OUT_DIR = Path(__file__).parent / "oos_results"


def run_mechanical_ablation(n_seeds: int = 3, total_months: int = 36,
                             shock_month: int = 12) -> pd.DataFrame:
    """Run all scenarios with mechanical ABM only (no LLM calls)."""

    all_scenarios = VALIDATION_SCENARIOS + HARD_SCENARIOS
    results = []

    print("=" * 80)
    print("  ABLATION: MECHANICAL ABM ONLY (no LLM agents)")
    print(f"  {len(all_scenarios)} scenarios, {n_seeds} seeds, {total_months} months")
    print("=" * 80)

    for idx, sc in enumerate(all_scenarios):
        sc_id = sc["id"]
        scenario_text = sc["scenario"]
        eez_name = sc.get("eez_name", "unknown")
        gt_dir = sc["ground_truth"]["direction"]
        gt_mag = sc["ground_truth"].get("magnitude_pct", 0)
        is_hard = sc.get("hard", False)

        print(f"\n  [{idx+1}/{len(all_scenarios)}] {sc_id} (GT: {gt_dir})")

        # Use default params (same as homo silicus mode)
        params = {"n_legal": 8, "n_illegal": 5, "grid_size": 8,
                  "dark_rate": 0.5, "alpha": 1200.0, "eta": 0.30,
                  "enforcement_rate": 0.0}

        # Infer mechanical shock (same logic as full ABM)
        shock_env = _infer_shock_env(
            scenario_text,
            base_enforcement=params.get("enforcement_rate", 0.0),
            base_dark_rate=params["dark_rate"],
        )

        print(f"    shock_env: {shock_env}")

        # Run with multiple seeds, NO LLM
        all_effects = []
        for s in range(n_seeds):
            run_seed = s * 7 + 13

            # Baseline (no shock)
            baseline = run_homo_silicus_abm(
                eez_name=eez_name, scenario_text="",
                n_legal=params["n_legal"], n_illegal=params["n_illegal"],
                grid_size=params["grid_size"], dark_rate=params["dark_rate"],
                alpha=params["alpha"], eta=params["eta"],
                enforcement_rate=params["enforcement_rate"],
                shock_month=999, total_months=total_months,
                seed=run_seed, client=None, prov="", verbose=False,
            )

            # Shock run (mechanical only, no LLM)
            result = run_homo_silicus_abm(
                eez_name=eez_name, scenario_text=scenario_text,
                n_legal=params["n_legal"], n_illegal=params["n_illegal"],
                grid_size=params["grid_size"], dark_rate=params["dark_rate"],
                alpha=params["alpha"], eta=params["eta"],
                enforcement_rate=params["enforcement_rate"],
                shock_month=shock_month, shock_env=shock_env,
                total_months=total_months,
                seed=run_seed, client=None, prov="", verbose=False,
            )

            effect = compute_shock_effect(
                result["month_records"], baseline["month_records"], shock_month)
            all_effects.append(effect)

        # Aggregate
        illegal_pcts = [e["illegal_catch_change_pct"] for e in all_effects]
        median_illegal = float(np.clip(np.median(illegal_pcts), -40, 40))

        if abs(median_illegal) < 2.0:
            pred_dir = "null"
        elif median_illegal > 0:
            pred_dir = "increase"
        else:
            pred_dir = "decrease"

        direction_correct = (pred_dir == gt_dir)

        # Naive heuristic (same as comprehensive_validation)
        naive_map = {
            "increase": "decrease",
            "decrease": "decrease",
            "null": "null",
        }
        naive_dir = naive_map.get(gt_dir, "decrease")

        print(f"    predicted: {pred_dir} ({median_illegal:+.1f}%)  "
              f"{'✓' if direction_correct else '✗'}")

        results.append({
            "scenario_id": sc_id,
            "ground_truth_direction": gt_dir,
            "ground_truth_magnitude": gt_mag,
            "predicted_pct": median_illegal,
            "predicted_direction": pred_dir,
            "direction_correct": direction_correct,
            "hard": is_hard,
            "shock_env": str(shock_env),
            "all_magnitudes": illegal_pcts,
        })

    df = pd.DataFrame(results)

    # Summary
    print("\n" + "=" * 80)
    n = len(df)
    correct = df["direction_correct"].sum()
    hard_df = df[df["hard"] == True]
    easy_df = df[df["hard"] == False]
    hard_correct = hard_df["direction_correct"].sum() if len(hard_df) > 0 else 0
    easy_correct = easy_df["direction_correct"].sum() if len(easy_df) > 0 else 0

    print(f"  MECHANICAL ABLATION RESULTS:")
    print(f"    Overall:  {correct}/{n} ({100*correct/n:.0f}%)")
    print(f"    Easy:     {easy_correct}/{len(easy_df)}")
    print(f"    Hard:     {hard_correct}/{len(hard_df)}")

    # Compare with homo silicus if available
    hs_path = OUT_DIR / "policy_validation_v2_homo_silicus.parquet"
    if hs_path.exists():
        hs = pd.read_parquet(hs_path)
        hs_correct = hs["tool_direction_correct"].sum()
        hs_hard = hs[hs["hard"] == True]["tool_direction_correct"].sum()
        hs_easy = hs[hs["hard"] == False]["tool_direction_correct"].sum()
        print(f"\n  COMPARISON (homo silicus with LLM agents):")
        print(f"    Overall:  {hs_correct}/{len(hs)} ({100*hs_correct/len(hs):.0f}%)")
        print(f"    Easy:     {hs_easy}/{len(hs[hs['hard']==False])}")
        print(f"    Hard:     {hs_hard}/{len(hs[hs['hard']==True])}")
        print(f"\n  LLM AGENT MARGINAL CONTRIBUTION:")
        print(f"    Overall:  {hs_correct - correct:+d} scenarios")
        print(f"    Easy:     {hs_easy - easy_correct:+d}")
        print(f"    Hard:     {hs_hard - hard_correct:+d}")

    print("=" * 80)

    df.to_parquet(OUT_DIR / "ablation_mechanical_only.parquet", index=False)
    print(f"\n  Saved to {OUT_DIR / 'ablation_mechanical_only.parquet'}")
    return df


if __name__ == "__main__":
    run_mechanical_ablation()
