#!/usr/bin/env python3
"""Neural surrogate model: fast approximation of ABM parameter → outcome mapping.

Trains a neural network (sklearn MLPRegressor) on ABM simulation outputs to create
a fast differentiable approximation. Enables:
  1. Rapid policy exploration (1000x faster than running ABM)
  2. Gradient-based optimization of policy parameters
  3. Sensitivity analysis via partial derivatives

Training data: (parameter_vector) → (summary_statistics_vector)
  Parameters: catchability, depletion_rate, regrowth_rate, travel_cost,
              n_illegal, choice_temperature, info_detection_prob
  Outputs: profit_dd, overlap, depletion, fleet_spread

Usage:
  python neural_surrogate.py --n-train 500
  python neural_surrogate.py --n-train 1000 --optimize
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from pathlib import Path

try:
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score
    import numpy as np
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from run_minimal import MinimalSim


# Parameter space for Latin Hypercube Sampling
PARAM_RANGES = {
    "catchability": (0.01, 0.06),
    "depletion_rate": (0.005, 0.025),
    "regrowth_rate": (0.002, 0.010),
    "travel_cost": (10, 60),
    "n_illegal": (3, 20),
    "choice_temperature": (50, 2000),
    "info_detection_prob": (0.0, 1.0),
}

OUTPUT_NAMES = ["profit_dd", "post_overlap", "post_depletion", "fleet_spread"]


def latin_hypercube_sample(n: int, ranges: dict, seed: int = 42) -> list:
    """Generate Latin Hypercube samples for parameter space exploration.

    More uniform coverage than random sampling for the same sample size.
    """
    rng = random.Random(seed)
    params = list(ranges.keys())
    d = len(params)

    # Generate LHS intervals
    samples = []
    for i in range(n):
        sample = {}
        for j, param in enumerate(params):
            lo, hi = ranges[param]
            # Stratified: each sample occupies a unique interval
            interval_lo = lo + (hi - lo) * i / n
            interval_hi = lo + (hi - lo) * (i + 1) / n
            sample[param] = rng.uniform(interval_lo, interval_hi)
        samples.append(sample)

    # Shuffle each parameter independently (Latin property)
    for param in params:
        vals = [s[param] for s in samples]
        rng.shuffle(vals)
        for i, s in enumerate(samples):
            s[param] = vals[i]

    return samples


def run_abm_sample(params: dict, sample_id: int, base_dir: Path, seed: int = None) -> dict:
    """Run a single ABM simulation and return summary statistics."""
    n_illegal = max(3, min(20, int(params["n_illegal"])))
    grid_size = max(10, min(18, int(math.sqrt(15 + n_illegal) * 3.5)))

    if seed is None:
        seed = 42 + sample_id

    cfg = {
        "grid_rows": grid_size, "grid_cols": grid_size,
        "total_days": 150, "incursion_day": 50,
        "n_legal": 15, "n_illegal": n_illegal,
        "base_biomass": 250,
        "catchability": params["catchability"],
        "price": 1200, "fixed_cost": 120,
        "travel_cost": params["travel_cost"],
        "max_days_at_sea": 30,
        "depletion_rate": params["depletion_rate"],
        "regrowth_rate": params["regrowth_rate"],
        "seed": seed,
        "policy": "greedy",
        "dock": [0, 0],
        "illegal_entry": [grid_size - 1, grid_size - 1],
        "productivity_sigma": 3.5, "productivity_background": 0.15,
        "choice_temperature": params["choice_temperature"],
        "info_detection_prob": params["info_detection_prob"],
        "_label": f"surrogate_{sample_id}",
    }

    outdir = base_dir / f"sample_{sample_id}"
    outdir.mkdir(parents=True, exist_ok=True)

    sim = MinimalSim(cfg, outdir)
    sim.run()

    # Compute summary stats
    with open(outdir / "metrics.csv") as f:
        rows = list(csv.DictReader(f))

    inc = cfg["incursion_day"]
    pre = [r for r in rows if int(r["day"]) < inc]
    post = [r for r in rows if int(r["day"]) >= inc + 10]

    pre_profit = statistics.mean(float(r["legal_profit"]) for r in pre) if pre else 0
    post_profit = statistics.mean(float(r["legal_profit"]) for r in post) if post else 0

    return {
        "profit_dd": post_profit - pre_profit,
        "post_overlap": statistics.mean(float(r["overlap_rate"]) for r in post) if post else 0,
        "post_depletion": statistics.mean(float(r["mean_depletion"]) for r in post) if post else 0,
        "fleet_spread": statistics.mean(int(r["legal_cells"]) for r in post) if post else 0,
    }


def run_abm_sample_averaged(params: dict, sample_id: int, base_dir: Path,
                             n_seeds: int = 3) -> dict:
    """Run ABM with multiple seeds and average summary statistics.

    Averaging over seeds reduces noise from the ABM's stochastic components
    (Gumbel noise, sequential update order), giving the surrogate a cleaner
    signal to learn from. With 3 seeds, noise is reduced by ~sqrt(3) ≈ 1.7x.
    """
    all_stats = []
    for s in range(n_seeds):
        seed = 42 + sample_id * 100 + s * 7
        sub_dir = base_dir / f"sample_{sample_id}_s{s}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        stats = run_abm_sample(params, sample_id * 100 + s, sub_dir, seed=seed)
        all_stats.append(stats)

    # Average across seeds
    averaged = {}
    for key in OUTPUT_NAMES:
        vals = [s[key] for s in all_stats]
        averaged[key] = statistics.mean(vals)
    return averaged


def train_surrogate(n_train: int = 200, n_seeds: int = 3, do_optimize: bool = False):
    """Train neural surrogate with multi-seed averaged training data.

    Each parameter configuration is run n_seeds times and averaged, reducing
    stochastic noise by ~sqrt(n_seeds). This is the key improvement over
    single-seed training — the ABM's Gumbel noise and sequential shuffling
    create high variance that drowns signal at small sample sizes.
    """
    if not HAS_SKLEARN:
        raise ImportError("scikit-learn required: pip install scikit-learn")

    base_dir = Path("experiments/spatial_incursion_tests/runs/surrogate_v2")
    base_dir.mkdir(parents=True, exist_ok=True)

    total_runs = n_train * n_seeds
    print(f"Generating {n_train} configurations × {n_seeds} seeds = {total_runs} ABM runs...")
    t0 = time.time()

    samples = latin_hypercube_sample(n_train, PARAM_RANGES)

    X_data = []
    Y_data = []
    param_names = list(PARAM_RANGES.keys())

    for i, params in enumerate(samples):
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{n_train}] {elapsed:.0f}s")

        stats = run_abm_sample_averaged(params, i, base_dir / "training_data",
                                         n_seeds=n_seeds)

        X_data.append([params[p] for p in param_names])
        Y_data.append([stats[o] for o in OUTPUT_NAMES])

    X = np.array(X_data)
    Y = np.array(Y_data)

    # Standardize
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    Y_scaled = scaler_Y.fit_transform(Y)

    # --- Model 1: MLP ---
    print("\nTraining MLP surrogate...")
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
        learning_rate_init=0.001,
    )
    mlp.fit(X_scaled, Y_scaled)
    mlp_cv = cross_val_score(mlp, X_scaled, Y_scaled, cv=5, scoring="r2")
    mlp_train = mlp.score(X_scaled, Y_scaled)

    # --- Model 2: Random Forest (handles non-linearity better with limited data) ---
    print("Training Random Forest surrogate...")
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_scaled, Y_scaled)
    rf_cv = cross_val_score(rf, X_scaled, Y_scaled, cv=5, scoring="r2")
    rf_train = rf.score(X_scaled, Y_scaled)

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"NEURAL SURROGATE v2 ({n_train} configs × {n_seeds} seeds, {elapsed:.0f}s)")
    print(f"{'='*65}")

    print(f"\nModel comparison:")
    print(f"  {'':20} {'Train R²':>10} {'CV R² (5-fold)':>18}")
    print(f"  {'MLP (64-32-16)':20} {mlp_train:>10.4f} "
          f"{np.mean(mlp_cv):>7.4f} ± {np.std(mlp_cv):.4f}")
    print(f"  {'Random Forest':20} {rf_train:>10.4f} "
          f"{np.mean(rf_cv):>7.4f} ± {np.std(rf_cv):.4f}")

    # Pick best model
    best_model = mlp if np.mean(mlp_cv) >= np.mean(rf_cv) else rf
    best_name = "MLP" if best_model is mlp else "RF"
    best_cv = mlp_cv if best_model is mlp else rf_cv
    print(f"\nBest model: {best_name}")

    # Per-output R² for best model
    Y_pred_scaled = best_model.predict(X_scaled)
    if best_model is mlp:
        Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
    else:
        Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)

    print(f"\nPer-output R² ({best_name}):")
    per_output = {}
    for j, name in enumerate(OUTPUT_NAMES):
        corr = np.corrcoef(Y[:, j], Y_pred[:, j])[0, 1]
        r2 = corr ** 2
        print(f"  {name:20}: r={corr:.3f}, R²={r2:.3f}")
        per_output[name] = {"r": round(float(corr), 4), "r2": round(float(r2), 4)}

    # Feature importance (RF only)
    if best_model is rf:
        print(f"\nFeature importance (RF):")
        # RF gives per-output importances for multi-output
        importances = best_model.feature_importances_
        for idx in np.argsort(importances)[::-1]:
            print(f"  {param_names[idx]:25}: {importances[idx]:.3f}")

    # Policy optimization
    if do_optimize:
        print("\nOptimizing info_detection_prob via surrogate...")
        median_params = {p: (lo + hi) / 2 for p, (lo, hi) in PARAM_RANGES.items()}
        best_info = 0.0
        best_dd = -1e18

        for info_prob in [i / 40 for i in range(41)]:
            test_params = median_params.copy()
            test_params["info_detection_prob"] = info_prob
            x_test = np.array([[test_params[p] for p in param_names]])
            x_test_scaled = scaler_X.transform(x_test)
            y_pred_scaled = best_model.predict(x_test_scaled)
            y_pred = scaler_Y.inverse_transform(y_pred_scaled)
            pred_dd = y_pred[0, 0]

            if pred_dd > best_dd:
                best_dd = pred_dd
                best_info = info_prob

        print(f"  Optimal info_detection_prob: {best_info:.3f}")
        print(f"  Predicted profit DD at optimum: {best_dd:.1f}")

    # Save
    results = {
        "n_train": n_train,
        "n_seeds_per_config": n_seeds,
        "total_abm_runs": total_runs,
        "best_model": best_name,
        "mlp": {
            "train_r2": round(float(mlp_train), 4),
            "cv_r2_mean": round(float(np.mean(mlp_cv)), 4),
            "cv_r2_std": round(float(np.std(mlp_cv)), 4),
        },
        "rf": {
            "train_r2": round(float(rf_train), 4),
            "cv_r2_mean": round(float(np.mean(rf_cv)), 4),
            "cv_r2_std": round(float(np.std(rf_cv)), 4),
        },
        "per_output": per_output,
        "elapsed_seconds": round(elapsed, 1),
    }
    results_path = base_dir / "surrogate_v2_results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {results_path}")

    return best_model, scaler_X, scaler_Y, results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Neural surrogate for ABM")
    parser.add_argument("--n-train", type=int, default=200,
                        help="Number of unique parameter configurations")
    parser.add_argument("--n-seeds", type=int, default=3,
                        help="Seeds per configuration (averaged to reduce noise)")
    parser.add_argument("--optimize", action="store_true",
                        help="Run policy optimization after training")
    args = parser.parse_args()

    train_surrogate(n_train=args.n_train, n_seeds=args.n_seeds,
                    do_optimize=args.optimize)


if __name__ == "__main__":
    main()
