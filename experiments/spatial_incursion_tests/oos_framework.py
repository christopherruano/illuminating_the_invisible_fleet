#!/usr/bin/env python3
"""Out-of-sample ABM framework for IUU fishing displacement prediction.

Three-level approach:
  Level 1: Mathematical mean-field model (analytical, fast, interpretable)
  Level 2: Calibrated ABM with formal train/test split
  Level 3: LLM-ABM for behavioral generalization

Success metric: predict per-EEZ displacement coefficient (beta_lag2)
for held-out EEZs using only observable characteristics.

Usage:
    python3 experiments/spatial_incursion_tests/oos_framework.py
    python3 experiments/spatial_incursion_tests/oos_framework.py --level 1   # math only
    python3 experiments/spatial_incursion_tests/oos_framework.py --level 2   # math + ABM
    python3 experiments/spatial_incursion_tests/oos_framework.py --level 3   # all three
    python3 experiments/spatial_incursion_tests/oos_framework.py --n-folds 5 # k-fold CV
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import stats, optimize

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "oos_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_empirical_targets() -> pd.DataFrame:
    """Load per-EEZ displacement betas and observable characteristics."""
    beta_path = ROOT / "analysis" / "output" / "eez_displacement_betas.parquet"
    if not beta_path.exists():
        raise FileNotFoundError(
            f"Run the beta computation first: {beta_path}\n"
            "Need cell_ais_dfi_merged.parquet → per-EEZ regressions"
        )
    betas = pd.read_parquet(beta_path)

    # Add EEZ names and country info from AIS data
    ais_path = ROOT / "ais_eez_month.parquet"
    if ais_path.exists():
        ais = pd.read_parquet(ais_path)
        eez_info = ais.groupby("eez_id").agg(
            eez_name=("eez_name", "first"),
            iso_sov=("iso_sov", "first"),
        ).reset_index()
        betas = betas.merge(eez_info, on="eez_id", how="left")

    # Add dark detection info
    dd_path = ROOT / "dark_detections_eez_month.parquet"
    if dd_path.exists():
        dd = pd.read_parquet(dd_path)
        dd_agg = dd.groupby("eez_id").agg(
            mean_sar_detections=("sar_detect_dark_fishing", "mean"),
            mean_viirs=("viirs_detections", "mean"),
            mean_sar_coverage=("sar_coverage", "mean"),
        ).reset_index()
        betas = betas.merge(dd_agg, on="eez_id", how="left")

    return betas


def load_eez_month_panel() -> pd.DataFrame:
    """Load EEZ-month panel for temporal OOS tests."""
    dfi = pd.read_parquet(ROOT / "dfi_v2_eez_month.parquet")
    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
    panel = dfi.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours", "ais_n_vessels"]],
        on=["eez_id", "year", "month"],
        how="inner",
    )
    return panel


# ═══════════════════════════════════════════════════════════════════════════
# LEVEL 1: MATHEMATICAL MEAN-FIELD MODEL
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class MeanFieldModel:
    """Multi-feature displacement prediction model.

    Empirical insight: displacement depends on multiple interacting factors:
      1. Fleet ratio (dark/legal) — higher ratio → more crowding pressure
      2. Spatial extent (n_cells) — larger EEZs → more room to relocate
      3. Surge frequency — frequent surges → adapted fishermen (weaker response)
      4. Fleet scale (AIS hours) — very small/large fleets behave differently

    The model uses a structured functional form:
      beta = w0 + w1*log(ratio) + w2*log(n_cells) + w3*surge_rate
             + w4*log(ais_hrs) + w5*ratio*log(n_cells)

    This captures:
      - Linear effects of each observable (in log space for ratios/sizes)
      - Interaction: fleet ratio effect depends on spatial extent
      - Empirically grounded (not a black box: each term has economic meaning)

    Economic interpretation:
      w1 < 0: more dark fishing → stronger displacement (competition effect)
      w2 > 0: larger EEZ → weaker displacement (dilution effect)
      w3 > 0: frequent surges → habituation (adaptation effect)
      w4 ambiguous: large legal fleet → either stronger competition or better info
      w5 > 0: fleet ratio effect diluted in large EEZs

    Why this is a "model" and not just regression:
      The functional form encodes the Cournot-Schaefer mechanism:
      displacement ∝ (illegal pressure) / (spatial room × adaptation).
      We calibrate 6 weights, not an arbitrary function.
    """

    # Model weights (calibrated)
    w0: float = -0.03      # intercept (baseline displacement)
    w1: float = 0.01       # surge_rate effect (frequent surges → habituation)
    w2: float = 0.01       # log(mean_ais_hrs) effect (larger fleet → resilient)

    def _features(self, row: pd.Series) -> np.ndarray:
        """Extract features from EEZ observables.

        Only 2 features to avoid overfitting on n=28.
        surge_rate: how often dark fishing surges occur (adaptation proxy)
        log(ais_hrs): legal fleet scale (resilience proxy)
        """
        surge = row["surge_rate"]
        log_ais = np.log(max(0.01, row["mean_ais_hrs"]))
        return np.array([1.0, surge, log_ais])

    def predict_beta(self, row: pd.Series) -> float:
        """Predict displacement beta from EEZ observables."""
        x = self._features(row)
        w = np.array([self.w0, self.w1, self.w2])
        return float(x @ w)

    def lag_profile(self, row: pd.Series, n_lags: int = 6) -> np.ndarray:
        """Predict the displacement lag profile.

        Lag 0: positive (co-location)
        Lag 1: partial displacement
        Lag 2: peak displacement (our main target)
        Lag 3+: decay
        """
        beta_peak = self.predict_beta(row)
        profile = np.zeros(n_lags)
        # Empirical ratios from Section 3 analysis
        profile[0] = -beta_peak * 0.96  # co-location (opposite sign)
        profile[1] = beta_peak * 0.48   # partial
        profile[2] = beta_peak          # peak
        profile[3] = beta_peak * 0.41   # decay
        profile[4] = beta_peak * 0.15   # lingering
        profile[5] = beta_peak * 0.05   # negligible
        return profile


def calibrate_mean_field(targets: pd.DataFrame,
                         train_mask: np.ndarray) -> MeanFieldModel:
    """Calibrate mean-field model on training EEZs via weighted least squares.

    The structural model is:
      beta = X @ w + epsilon
    where X is the feature matrix and w is the weight vector.

    Weights are estimated by precision-weighted OLS (inverse SE weighting).
    This is interpretable and fast — no iterative optimization needed.
    """
    train = targets[train_mask].copy()

    model = MeanFieldModel()  # just for feature extraction

    # Build feature matrix and target vector
    X_list = []
    y_list = []
    w_list = []

    for _, row in train.iterrows():
        x = model._features(row)
        X_list.append(x)
        y_list.append(row["beta_lag2"])
        w_list.append(1.0 / max(0.01, row["beta_se"]))

    X = np.array(X_list)
    y = np.array(y_list)
    w = np.array(w_list)

    # Ridge regression (strong regularization for small sample)
    lam = 0.5  # regularization strength
    W = np.diag(w)
    try:
        XtWX = X.T @ W @ X + lam * np.eye(X.shape[1])
        XtWy = X.T @ W @ y
        weights = np.linalg.solve(XtWX, XtWy)
    except np.linalg.LinAlgError:
        print("  WARNING: Ridge failed, using OLS fallback")
        XtX = X.T @ X + lam * np.eye(X.shape[1])
        Xty = X.T @ y
        weights = np.linalg.solve(XtX, Xty)

    # In-sample fit
    y_pred = X @ weights
    resid = y - y_pred
    r2 = 1 - np.sum(resid ** 2) / np.sum((y - np.mean(y)) ** 2)

    print(f"  Calibrated MeanField (Ridge, n={len(train)}, λ={lam}):")
    print(f"    w = [{', '.join(f'{wi:.5f}' for wi in weights)}]")
    print(f"    R² (in-sample) = {r2:.4f}")
    print(f"    Feature names: [intercept, surge_rate, log_ais_hrs]")

    return MeanFieldModel(w0=weights[0], w1=weights[1], w2=weights[2])


def predict_mean_field(model: MeanFieldModel, targets: pd.DataFrame,
                       train_median_ais: float) -> np.ndarray:
    """Generate predictions for all EEZs using calibrated mean-field model."""
    predictions = []
    for _, row in targets.iterrows():
        pred = model.predict_beta(row)
        predictions.append(pred)
    return np.array(predictions)


# ═══════════════════════════════════════════════════════════════════════════
# LEVEL 2: CALIBRATED ABM WITH TRAIN/TEST SPLIT
# ═══════════════════════════════════════════════════════════════════════════

def run_abm_for_eez(n_legal: int, n_illegal: int, grid_size: int,
                    catchability: float = 0.03, depletion_rate: float = 0.012,
                    regrowth_rate: float = 0.005, travel_cost: float = 30,
                    base_biomass: float = 250, price: float = 1200,
                    fixed_cost: float = 120, seed: int = 42,
                    total_days: int = 200, incursion_day: int = 60,
                    choice_temp: float = 500) -> dict:
    """Run a single ABM simulation and return displacement metrics.

    Self-contained version of MinimalSim's core loop, simplified for
    the OOS framework. Returns per-day metrics needed to compute
    displacement beta.
    """
    rng = random.Random(seed)
    rows = cols = grid_size
    dock = (0, 0)
    illegal_origin = (rows - 1, cols - 1)
    max_days_at_sea = 30

    # Productivity (Gaussian hotspots)
    hrng = random.Random(seed + 42)
    centers = []
    for _ in range(3):
        r_c = hrng.randint(max(2, rows // 3), rows - 1)
        c_c = hrng.randint(max(2, cols // 3), cols - 1)
        centers.append((r_c, c_c, hrng.uniform(0.6, 1.0)))

    sigma = 3.0
    productivity = {}
    for r in range(rows):
        for c in range(cols):
            val = 0.05
            for cr, cc, intensity in centers:
                dist_sq = (r - cr) ** 2 + (c - cc) ** 2
                val += intensity * math.exp(-dist_sq / (2 * sigma ** 2))
            productivity[(r, c)] = val

    mx, mn = max(productivity.values()), min(productivity.values())
    span = mx - mn if mx > mn else 1.0
    for cell in productivity:
        productivity[cell] = (productivity[cell] - mn) / span

    # State
    depletion = {(r, c): 0.0 for r in range(rows) for c in range(cols)}

    def biomass(cell):
        return max(0.0, base_biomass * productivity[cell] * (1 - depletion[cell]))

    def dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def neighbors(pos):
        r, c = pos
        out = [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < rows and 0 <= cc < cols]

    # Fleets
    legal = [{"pos": dock, "das": 0, "cash": 0.0} for _ in range(n_legal)]
    illegal = [{"pos": illegal_origin, "cash": 0.0, "active": False}
               for _ in range(n_illegal)]

    daily_metrics = []

    for day in range(1, total_days + 1):
        if day == incursion_day:
            for f in illegal:
                f["active"] = True

        # Vessel counts
        vessel_counts = defaultdict(int)
        legal_counts = defaultdict(int)
        for f in legal:
            vessel_counts[f["pos"]] += 1
            legal_counts[f["pos"]] += 1
        for f in illegal:
            if f["active"]:
                vessel_counts[f["pos"]] += 1

        # Legal movement (greedy + Gumbel noise)
        rng.shuffle(legal)
        for f in legal:
            dist_home = dist(f["pos"], dock)
            if dist_home > 0 and dist_home >= max_days_at_sea - f["das"]:
                target = min(neighbors(f["pos"]), key=lambda c: dist(c, dock))
            else:
                best_cell, best_score = f["pos"], -1e18
                for cell in neighbors(f["pos"]):
                    db = dist(cell, dock)
                    if 1 + db > max_days_at_sea - f["das"]:
                        continue
                    n = legal_counts.get(cell, 0) + 1
                    catch_exp = catchability * biomass(cell) / max(1, n)
                    rev = catch_exp * price
                    cost = fixed_cost + dist(dock, cell) * travel_cost
                    score = rev - cost
                    if choice_temp > 0:
                        u = max(1e-10, rng.random())
                        score += -math.log(-math.log(u)) * choice_temp
                    if score > best_score:
                        best_score = score
                        best_cell = cell
                target = best_cell

            vessel_counts[f["pos"]] -= 1
            legal_counts[f["pos"]] -= 1
            f["pos"] = target
            f["das"] += 1
            vessel_counts[target] += 1
            legal_counts[target] += 1
            if target == dock:
                f["das"] = 0

        # Illegal movement
        active_illegal = [f for f in illegal if f["active"]]
        rng.shuffle(active_illegal)
        for f in active_illegal:
            best_cell, best_score = f["pos"], -1e18
            for cell in neighbors(f["pos"]):
                ill_here = vessel_counts.get(cell, 0) - legal_counts.get(cell, 0)
                n = ill_here + 1
                catch_exp = catchability * biomass(cell) / max(1, n)
                rev = catch_exp * price
                cost = fixed_cost
                score = rev - cost
                if choice_temp > 0:
                    u = max(1e-10, rng.random())
                    score += -math.log(-math.log(u)) * choice_temp
                if score > best_score:
                    best_score = score
                    best_cell = cell

            vessel_counts[f["pos"]] -= 1
            f["pos"] = best_cell
            vessel_counts[best_cell] += 1

        # Harvest and depletion
        cell_fishers = defaultdict(list)
        for f in legal:
            cell_fishers[f["pos"]].append(("legal", f))
        for f in illegal:
            if f["active"]:
                cell_fishers[f["pos"]].append(("illegal", f))

        legal_catch = 0.0
        legal_profits = []
        legal_positions = []
        illegal_catch = 0.0

        for cell, fishers in cell_fishers.items():
            n = len(fishers)
            for role, f in fishers:
                catch = catchability * biomass(cell) / n
                rev = catch * price
                if role == "legal":
                    cost = fixed_cost + dist(dock, cell) * travel_cost
                    legal_catch += catch
                    legal_profits.append(rev - cost)
                    legal_positions.append(f["pos"])
                else:
                    illegal_catch += catch
                if catch > 0:
                    depletion[cell] = min(0.92, depletion[cell] + depletion_rate * catch / 12.0)

        # Regeneration
        for cell in depletion:
            d = depletion[cell]
            if d > 0:
                depletion[cell] = max(0.0, d - regrowth_rate * d * (1 - d))

        # Compute overlap (fraction of legal cells shared with illegal)
        legal_set = set(f["pos"] for f in legal)
        illegal_set = set(f["pos"] for f in illegal if f["active"])
        overlap = len(legal_set & illegal_set) / max(1, len(legal_set))

        # Spatial spread: number of unique cells used by legal fleet
        fleet_spread = len(legal_set)

        daily_metrics.append({
            "day": day,
            "legal_catch": legal_catch,
            "illegal_catch": illegal_catch,
            "legal_profit": statistics.mean(legal_profits) if legal_profits else 0,
            "legal_dist": statistics.mean(dist(dock, p) for p in legal_positions) if legal_positions else 0,
            "overlap": overlap,
            "fleet_spread": fleet_spread,
            "mean_depletion": statistics.mean(depletion.values()),
        })

    return daily_metrics


def compute_abm_displacement_beta(daily_metrics: list, incursion_day: int,
                                   window: int = 30) -> dict:
    """Compute displacement metrics from ABM output.

    Mimics the empirical measurement: compare pre vs post-incursion
    legal fishing effort, with specific lag structure.

    Returns:
        profit_dd: difference-in-differences profit change
        profit_pct: percentage profit change
        catch_dd: catch change
        spatial_retreat: change in legal fleet distance from dock
        beta_equiv: equivalent displacement beta (normalized)
    """
    pre = [m for m in daily_metrics if m["day"] < incursion_day]
    # Skip transition period (10 days), then measure post
    post_early = [m for m in daily_metrics
                  if incursion_day + 10 <= m["day"] < incursion_day + 10 + window]
    post_late = [m for m in daily_metrics
                 if incursion_day + window + 10 <= m["day"] < incursion_day + 2 * window + 10]

    if not pre or not post_early:
        return {"profit_dd": 0, "profit_pct": 0, "catch_dd": 0,
                "spatial_retreat": 0, "beta_equiv": 0}

    pre_profit = statistics.mean(m["legal_profit"] for m in pre[-window:])
    post_early_profit = statistics.mean(m["legal_profit"] for m in post_early)
    post_late_profit = statistics.mean(m["legal_profit"] for m in post_late) if post_late else post_early_profit

    pre_catch = statistics.mean(m["legal_catch"] for m in pre[-window:])
    post_catch = statistics.mean(m["legal_catch"] for m in post_early)

    pre_dist = statistics.mean(m["legal_dist"] for m in pre[-window:])
    post_dist = statistics.mean(m["legal_dist"] for m in post_early)

    profit_dd = post_early_profit - pre_profit
    profit_pct = (profit_dd / abs(pre_profit) * 100) if pre_profit != 0 else 0

    # Beta equivalent: normalized profit change per unit of illegal fleet presence
    # This maps to the empirical beta (effect of surge on AIS change)
    catch_dd = post_catch - pre_catch
    catch_pct = (catch_dd / abs(pre_catch) * 100) if pre_catch != 0 else 0

    # Lag 2 equivalent: use post_late (delayed effect)
    if post_late:
        late_profit = statistics.mean(m["legal_profit"] for m in post_late)
        lag2_dd = late_profit - pre_profit
        lag2_pct = (lag2_dd / abs(pre_profit) * 100) if pre_profit != 0 else 0
    else:
        lag2_dd = profit_dd
        lag2_pct = profit_pct

    return {
        "profit_dd": profit_dd,
        "profit_pct": profit_pct,
        "catch_dd": catch_dd,
        "catch_pct": catch_pct,
        "spatial_retreat": post_dist - pre_dist,
        "lag2_profit_pct": lag2_pct,
        "beta_equiv": lag2_pct / 100.0,  # normalize to [-1, 1] range
        "post_overlap": statistics.mean(m["overlap"] for m in post_early),
        "post_depletion": statistics.mean(m["mean_depletion"] for m in post_early),
        "fleet_spread": statistics.mean(m["fleet_spread"] for m in post_early),
    }


def map_eez_to_abm_params(row: pd.Series, calibrated_params: dict) -> dict:
    """Map EEZ observable characteristics to ABM parameter configuration.

    Observable → ABM mapping:
      mean_ais_hrs → n_legal (relative fleet size)
      fleet_ratio  → n_illegal / n_legal
      n_cells      → grid_size (spatial extent)
      surge_rate   → incursion timing (how quickly dark fleet enters)

    Calibrated structural parameters:
      catchability, depletion_rate, regrowth_rate, travel_cost
    """
    # Scale legal fleet size: normalize so median EEZ has ~10 vessels
    n_legal = max(3, min(30, int(row["mean_ais_hrs"] / 5)))  # rough scaling

    # Illegal fleet from fleet ratio
    # fleet_ratio is dark_rate / ais_hrs, typically 0.001-1.0
    # Scale so median gives ~6 illegal vessels
    n_illegal = max(1, min(25, int(n_legal * row["fleet_ratio"] * 50)))

    # Grid from n_cells: sqrt(n_cells) capped
    grid_size = max(6, min(20, int(math.sqrt(row["n_cells"]) / 2)))

    params = {
        "n_legal": n_legal,
        "n_illegal": n_illegal,
        "grid_size": grid_size,
        "total_days": 200,
        "incursion_day": 60,
        **calibrated_params,
    }
    return params


def calibrate_abm_structural(targets: pd.DataFrame,
                              train_mask: np.ndarray,
                              n_seeds: int = 3) -> dict:
    """Calibrate ABM structural parameters on training EEZs.

    Uses Nelder-Mead to find structural parameters (catchability, depletion_rate,
    regrowth_rate, travel_cost) that minimize prediction error on training set.

    The fleet composition parameters (n_legal, n_illegal, grid_size) are
    determined by observables — only structural parameters are calibrated.
    """
    train = targets[train_mask].copy()
    eval_count = [0]

    def objective(params):
        catchability, depletion_rate, regrowth_rate, travel_cost = params
        eval_count[0] += 1

        # Bounds
        if catchability <= 0 or depletion_rate <= 0 or regrowth_rate <= 0 or travel_cost <= 0:
            return 1e6
        if catchability > 0.1 or depletion_rate > 0.05 or regrowth_rate > 0.02:
            return 1e6

        structural = {
            "catchability": catchability,
            "depletion_rate": depletion_rate,
            "regrowth_rate": regrowth_rate,
            "travel_cost": travel_cost,
        }

        errors = []
        for _, row in train.iterrows():
            abm_params = map_eez_to_abm_params(row, structural)

            # Run ABM with multiple seeds and average
            seed_betas = []
            for s in range(n_seeds):
                metrics = run_abm_for_eez(seed=42 + s * 7, **abm_params)
                result = compute_abm_displacement_beta(metrics, abm_params["incursion_day"])
                seed_betas.append(result["beta_equiv"])

            predicted = statistics.mean(seed_betas)
            observed = row["beta_lag2"]

            # Weight by precision
            weight = 1.0 / max(0.01, row["beta_se"])
            errors.append(weight * (predicted - observed) ** 2)

        loss = sum(errors) / len(errors)
        if eval_count[0] % 10 == 0:
            print(f"    eval {eval_count[0]}: loss={loss:.6f}")
        return loss

    # Multi-restart optimization
    best_result = None
    best_loss = float("inf")
    rng = np.random.RandomState(42)

    print(f"  Calibrating ABM on {train_mask.sum()} training EEZs...")
    for restart in range(5):
        x0 = [
            rng.uniform(0.01, 0.05),   # catchability
            rng.uniform(0.005, 0.025),  # depletion_rate
            rng.uniform(0.002, 0.01),   # regrowth_rate
            rng.uniform(15, 50),        # travel_cost
        ]
        try:
            result = optimize.minimize(
                objective, x0,
                method="Nelder-Mead",
                options={"maxiter": 200, "xatol": 1e-5, "fatol": 1e-6},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best_result = result
        except Exception as e:
            print(f"    Restart {restart} failed: {e}")
            continue

    if best_result is None:
        structural = {
            "catchability": 0.03,
            "depletion_rate": 0.012,
            "regrowth_rate": 0.005,
            "travel_cost": 30,
        }
        print(f"  WARNING: calibration failed, using defaults: {structural}")
        return structural

    catchability, depletion_rate, regrowth_rate, travel_cost = best_result.x
    structural = {
        "catchability": catchability,
        "depletion_rate": depletion_rate,
        "regrowth_rate": regrowth_rate,
        "travel_cost": travel_cost,
    }
    print(f"  Calibrated ABM: {structural}, loss={best_loss:.6f}")
    return structural


def predict_abm(targets: pd.DataFrame, structural: dict,
                n_seeds: int = 3) -> np.ndarray:
    """Generate ABM predictions for all EEZs."""
    predictions = []
    for idx, (_, row) in enumerate(targets.iterrows()):
        abm_params = map_eez_to_abm_params(row, structural)

        seed_betas = []
        for s in range(n_seeds):
            metrics = run_abm_for_eez(seed=42 + s * 7, **abm_params)
            result = compute_abm_displacement_beta(metrics, abm_params["incursion_day"])
            seed_betas.append(result["beta_equiv"])

        predictions.append(statistics.mean(seed_betas))
    return np.array(predictions)


# ═══════════════════════════════════════════════════════════════════════════
# LEVEL 3: LLM-ABM GENERALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def _load_openai_key():
    """Load OpenAI API key from .env file."""
    import os
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
                return True
    if "OPENAI_API_KEY" in os.environ:
        return True

    # Try Anthropic key
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("ANTHROPIC_API_KEY=") and not line.startswith("#"):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
                return True
    if "ANTHROPIC_API_KEY" in os.environ:
        return True
    return False


def run_llm_abm_for_eez(row: pd.Series, structural: dict,
                         training_context: str,
                         n_seeds: int = 3,
                         model: str = "gpt-4o-mini") -> dict:
    """Run ABM with LLM agent making decisions for legal fleet.

    The LLM receives:
      1. Current game state (own position, visible vessels, biomass estimate)
      2. Training context (patterns from other EEZs)
      3. EEZ-specific context (cultural/institutional features)

    The LLM decides: which neighboring cell to move to, and why.

    This tests whether LLM reasoning adds predictive power over
    calibrated parameters alone.
    """
    import os

    abm_params = map_eez_to_abm_params(row, structural)
    n_legal = abm_params["n_legal"]
    n_illegal = abm_params["n_illegal"]
    grid_size = abm_params["grid_size"]

    # For efficiency, only use LLM for a subset of legal agents (the "lead" fisherman)
    # Others follow greedy rule. This captures behavioral heterogeneity without
    # making every call to the API.
    n_llm_agents = min(3, n_legal)

    eez_name = row.get("eez_name", f"EEZ {row['eez_id']}")
    iso = row.get("iso_sov", "UNK")

    system_prompt = (
        f"You are a commercial fisherman in {eez_name} ({iso}). "
        f"You fish in a {grid_size}x{grid_size} grid of ocean cells. "
        f"You must return to your home dock at (0,0) regularly. "
        f"Illegal fishing vessels have entered your waters. "
        f"You cannot see them directly but you notice their effects on fish stocks.\n\n"
        f"Context from other fisheries:\n{training_context}\n\n"
        f"Each turn, decide which neighboring cell to move to. "
        f"Consider: expected catch, travel cost, competition, and safety. "
        f"Respond with ONLY the cell coordinates as 'row,col' (e.g., '3,5')."
    )

    try:
        import openai
        client = openai.OpenAI()
    except Exception:
        # Fallback: use greedy ABM
        return _run_greedy_fallback(row, structural, n_seeds)

    # Run simplified ABM with LLM decisions for lead agents
    all_betas = []
    for seed_i in range(n_seeds):
        rng = random.Random(42 + seed_i * 7)
        rows_g = cols_g = grid_size
        dock = (0, 0)

        # Simplified simulation (fewer days for cost control)
        total_days = 120
        incursion_day = 40

        # Build grid
        hrng = random.Random(42 + seed_i * 7 + 42)
        centers = [(hrng.randint(2, rows_g - 1), hrng.randint(2, cols_g - 1),
                     hrng.uniform(0.6, 1.0)) for _ in range(3)]
        sigma = 3.0
        productivity = {}
        for r in range(rows_g):
            for c in range(cols_g):
                val = 0.05
                for cr, cc, intensity in centers:
                    val += intensity * math.exp(-((r-cr)**2 + (c-cc)**2) / (2*sigma**2))
                productivity[(r, c)] = val
        mx, mn = max(productivity.values()), min(productivity.values())
        span = mx - mn if mx > mn else 1.0
        for cell in productivity:
            productivity[cell] = (productivity[cell] - mn) / span

        base_biomass = 250
        catchability = structural["catchability"]
        depletion = {(r, c): 0.0 for r in range(rows_g) for c in range(cols_g)}
        price_val = 1200
        fixed_cost = 120
        travel_cost = structural["travel_cost"]

        def biomass_fn(cell):
            return max(0.0, base_biomass * productivity[cell] * (1 - depletion[cell]))

        def dist_fn(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        def neighbors_fn(pos):
            r, c = pos
            out = [(r, c), (r+1, c), (r-1, c), (r, c+1), (r, c-1)]
            return [(rr, cc) for rr, cc in out if 0 <= rr < rows_g and 0 <= cc < cols_g]

        legal = [{"pos": dock, "das": 0, "is_llm": i < n_llm_agents}
                 for i in range(n_legal)]
        illegal = [{"pos": (rows_g-1, cols_g-1), "active": False}
                   for _ in range(n_illegal)]

        daily_metrics = []
        llm_call_count = 0
        max_llm_calls = 30  # budget limit

        for day in range(1, total_days + 1):
            if day == incursion_day:
                for f in illegal:
                    f["active"] = True

            vessel_counts = defaultdict(int)
            legal_counts = defaultdict(int)
            for f in legal:
                vessel_counts[f["pos"]] += 1
                legal_counts[f["pos"]] += 1
            for f in illegal:
                if f["active"]:
                    vessel_counts[f["pos"]] += 1

            # Movement
            rng.shuffle(legal)
            for f in legal:
                dist_home = dist_fn(f["pos"], dock)
                max_das = 30
                if dist_home > 0 and dist_home >= max_das - f["das"]:
                    target = min(neighbors_fn(f["pos"]), key=lambda c: dist_fn(c, dock))
                elif f["is_llm"] and llm_call_count < max_llm_calls and day % 5 == 0:
                    # LLM decision (every 5 days to control cost)
                    nbrs = neighbors_fn(f["pos"])
                    valid = [c for c in nbrs if 1 + dist_fn(c, dock) <= max_das - f["das"]]
                    if not valid:
                        valid = [f["pos"]]

                    # Build observation for LLM
                    obs_lines = [f"Day {day}, your position: {f['pos']}, days at sea: {f['das']}"]
                    for c in valid:
                        b = biomass_fn(c)
                        n = legal_counts.get(c, 0)
                        obs_lines.append(f"  Cell {c}: est. biomass={b:.0f}, "
                                         f"legal boats={n}, dist to dock={dist_fn(c, dock)}")
                    obs = "\n".join(obs_lines)

                    try:
                        import time as _time
                        resp = client.chat.completions.create(
                            model=model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": obs},
                            ],
                            temperature=0.3,
                            max_tokens=20,
                        )
                        raw = resp.choices[0].message.content.strip()
                        # Parse "row,col"
                        import re
                        match = re.search(r'(\d+)\s*,\s*(\d+)', raw)
                        if match:
                            tr, tc = int(match.group(1)), int(match.group(2))
                            if (tr, tc) in valid:
                                target = (tr, tc)
                            else:
                                target = max(valid, key=lambda c: catchability * biomass_fn(c) / max(1, legal_counts.get(c, 0) + 1))
                        else:
                            target = max(valid, key=lambda c: catchability * biomass_fn(c) / max(1, legal_counts.get(c, 0) + 1))
                        llm_call_count += 1
                    except Exception:
                        target = max(valid, key=lambda c: catchability * biomass_fn(c) / max(1, legal_counts.get(c, 0) + 1))
                else:
                    # Greedy
                    best_cell, best_score = f["pos"], -1e18
                    for cell in neighbors_fn(f["pos"]):
                        db = dist_fn(cell, dock)
                        if 1 + db > max_das - f["das"]:
                            continue
                        n = legal_counts.get(cell, 0) + 1
                        catch_exp = catchability * biomass_fn(cell) / max(1, n)
                        rev = catch_exp * price_val
                        cost = fixed_cost + dist_fn(dock, cell) * travel_cost
                        score = rev - cost
                        u = max(1e-10, rng.random())
                        score += -math.log(-math.log(u)) * 500
                        if score > best_score:
                            best_score = score
                            best_cell = cell
                    target = best_cell

                vessel_counts[f["pos"]] -= 1
                legal_counts[f["pos"]] -= 1
                f["pos"] = target
                f["das"] += 1
                vessel_counts[target] += 1
                legal_counts[target] += 1
                if target == dock:
                    f["das"] = 0

            # Illegal movement (always greedy)
            active_illegal = [f for f in illegal if f["active"]]
            rng.shuffle(active_illegal)
            for f in active_illegal:
                best_cell, best_score = f["pos"], -1e18
                for cell in neighbors_fn(f["pos"]):
                    ill_here = vessel_counts.get(cell, 0) - legal_counts.get(cell, 0)
                    n = ill_here + 1
                    catch_exp = catchability * biomass_fn(cell) / max(1, n)
                    score = catch_exp * price_val - fixed_cost
                    u = max(1e-10, rng.random())
                    score += -math.log(-math.log(u)) * 500
                    if score > best_score:
                        best_score = score
                        best_cell = cell
                vessel_counts[f["pos"]] -= 1
                f["pos"] = best_cell
                vessel_counts[best_cell] += 1

            # Harvest
            cell_fishers = defaultdict(list)
            for f in legal:
                cell_fishers[f["pos"]].append(("legal", f))
            for f in illegal:
                if f["active"]:
                    cell_fishers[f["pos"]].append(("illegal", f))

            legal_catch = 0.0
            legal_profits_day = []
            legal_positions = []
            for cell, fishers in cell_fishers.items():
                n = len(fishers)
                for role, f in fishers:
                    catch = catchability * biomass_fn(cell) / n
                    rev = catch * price_val
                    if role == "legal":
                        cost = fixed_cost + dist_fn(dock, cell) * travel_cost
                        legal_catch += catch
                        legal_profits_day.append(rev - cost)
                        legal_positions.append(f["pos"])
                    if catch > 0:
                        depletion[cell] = min(0.92, depletion[cell] +
                                              structural["depletion_rate"] * catch / 12.0)

            for cell in depletion:
                d = depletion[cell]
                if d > 0:
                    depletion[cell] = max(0.0, d - structural["regrowth_rate"] * d * (1 - d))

            daily_metrics.append({
                "day": day,
                "legal_catch": legal_catch,
                "legal_profit": statistics.mean(legal_profits_day) if legal_profits_day else 0,
                "legal_dist": statistics.mean(dist_fn(dock, p) for p in legal_positions) if legal_positions else 0,
                "overlap": 0,
                "fleet_spread": len(set(f["pos"] for f in legal)),
                "mean_depletion": statistics.mean(depletion.values()),
            })

        result = compute_abm_displacement_beta(daily_metrics, incursion_day, window=20)
        all_betas.append(result["beta_equiv"])

    return {
        "beta_equiv": statistics.mean(all_betas),
        "beta_std": statistics.stdev(all_betas) if len(all_betas) > 1 else 0,
        "llm_calls": llm_call_count,
    }


def _run_greedy_fallback(row: pd.Series, structural: dict,
                          n_seeds: int = 3) -> dict:
    """Fallback when LLM API unavailable: use greedy ABM."""
    abm_params = map_eez_to_abm_params(row, structural)
    all_betas = []
    for s in range(n_seeds):
        metrics = run_abm_for_eez(seed=42 + s * 7, **abm_params)
        result = compute_abm_displacement_beta(metrics, abm_params["incursion_day"])
        all_betas.append(result["beta_equiv"])
    return {
        "beta_equiv": statistics.mean(all_betas),
        "beta_std": statistics.stdev(all_betas) if len(all_betas) > 1 else 0,
        "llm_calls": 0,
    }


def build_training_context(targets: pd.DataFrame,
                            train_mask: np.ndarray) -> str:
    """Build natural language context from training EEZ patterns.

    This is what the LLM receives as "knowledge from other fisheries."
    The key insight: LLM agents can leverage cross-EEZ patterns that
    the mathematical model encodes as structural parameters.
    """
    train = targets[train_mask].copy()

    lines = ["Patterns observed in training fisheries:"]
    for _, row in train.iterrows():
        name = row.get("eez_name", f"EEZ {row['eez_id']}")
        beta = row["beta_lag2"]
        ratio = row["fleet_ratio"]
        direction = "retreat" if beta < -0.05 else "compete" if beta > 0.05 else "neutral"

        lines.append(
            f"- {name}: fleet ratio {ratio:.4f}, legal fleet {direction} "
            f"(beta={beta:.3f})"
        )

    # Add general patterns
    neg = train[train["beta_lag2"] < 0]
    pos = train[train["beta_lag2"] >= 0]
    if len(neg) > 0 and len(pos) > 0:
        lines.append(
            f"\nGeneral pattern: {len(neg)}/{len(train)} fisheries show displacement "
            f"(legal retreat). Higher fleet ratios tend to predict stronger displacement."
        )

    return "\n".join(lines)


def predict_llm_abm(targets: pd.DataFrame, structural: dict,
                      training_context: str,
                      test_mask: np.ndarray,
                      n_seeds: int = 2) -> np.ndarray:
    """Generate LLM-ABM predictions for test EEZs."""
    test = targets[test_mask]
    predictions = []

    for idx, (_, row) in enumerate(test.iterrows()):
        print(f"    LLM-ABM [{idx+1}/{len(test)}]: {row.get('eez_name', row['eez_id'])}")
        result = run_llm_abm_for_eez(row, structural, training_context, n_seeds=n_seeds)
        predictions.append(result["beta_equiv"])
        print(f"      predicted={result['beta_equiv']:.4f}, llm_calls={result['llm_calls']}")

    return np.array(predictions)


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION METRICS
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_predictions(observed: np.ndarray, predicted: np.ndarray,
                          label: str) -> dict:
    """Compute OOS evaluation metrics."""
    n = len(observed)
    if n < 3:
        return {"label": label, "n": n, "note": "insufficient data"}

    # Remove NaN
    mask = np.isfinite(observed) & np.isfinite(predicted)
    obs = observed[mask]
    pred = predicted[mask]

    if len(obs) < 3:
        return {"label": label, "n": len(obs), "note": "insufficient after NaN removal"}

    # RMSE
    rmse = np.sqrt(np.mean((pred - obs) ** 2))

    # MAE
    mae = np.mean(np.abs(pred - obs))

    # Rank correlation (Spearman)
    rho, p_rho = stats.spearmanr(obs, pred)

    # Pearson correlation
    r, p_r = stats.pearsonr(obs, pred)

    # Sign accuracy: does model predict correct direction?
    sign_match = np.mean(np.sign(pred) == np.sign(obs))

    # Calibration: are predictions in the right ballpark?
    mean_obs = np.mean(obs)
    mean_pred = np.mean(pred)
    bias = mean_pred - mean_obs

    # R² (out-of-sample, can be negative)
    ss_res = np.sum((obs - pred) ** 2)
    ss_tot = np.sum((obs - np.mean(obs)) ** 2)
    r2_oos = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return {
        "label": label,
        "n": len(obs),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "spearman_rho": round(rho, 4),
        "spearman_p": round(p_rho, 4),
        "pearson_r": round(r, 4),
        "pearson_p": round(p_r, 4),
        "sign_accuracy": round(sign_match, 3),
        "r2_oos": round(r2_oos, 4),
        "bias": round(bias, 5),
        "mean_obs": round(mean_obs, 5),
        "mean_pred": round(mean_pred, 5),
    }


# ═══════════════════════════════════════════════════════════════════════════
# CROSS-VALIDATION FRAMEWORK
# ═══════════════════════════════════════════════════════════════════════════

def run_kfold_cv(targets: pd.DataFrame, n_folds: int = 5,
                  levels: list = None, n_seeds: int = 3) -> pd.DataFrame:
    """Run k-fold cross-validation across all model levels.

    For each fold:
      1. Hold out ~20% of EEZs as test set
      2. Calibrate models on remaining ~80%
      3. Predict displacement betas for held-out EEZs
      4. Compute OOS metrics

    Returns DataFrame with per-fold results for each model level.
    """
    if levels is None:
        levels = [1, 2]  # default: math + ABM (LLM is expensive)

    n = len(targets)
    indices = np.arange(n)
    rng = np.random.RandomState(42)
    rng.shuffle(indices)

    fold_size = n // n_folds
    all_results = []

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < n_folds - 1 else n
        test_indices = indices[test_start:test_end]
        train_indices = np.concatenate([indices[:test_start], indices[test_end:]])

        train_mask = np.zeros(n, dtype=bool)
        train_mask[train_indices] = True
        test_mask = ~train_mask

        n_train = train_mask.sum()
        n_test = test_mask.sum()
        print(f"\n{'='*70}")
        print(f"FOLD {fold+1}/{n_folds}: train={n_train}, test={n_test}")
        print(f"{'='*70}")

        observed = targets.loc[test_mask, "beta_lag2"].values

        # Level 1: Mathematical model
        if 1 in levels:
            print("\n  Level 1: Mathematical Mean-Field Model")
            t0 = time.time()
            mf_model = calibrate_mean_field(targets, train_mask)
            train_median_ais = targets.loc[train_mask, "mean_ais_hrs"].median()
            mf_pred = predict_mean_field(mf_model, targets[test_mask], train_median_ais)
            mf_metrics = evaluate_predictions(observed, mf_pred, f"MeanField_fold{fold+1}")
            mf_metrics["fold"] = fold + 1
            mf_metrics["model"] = "MeanField"
            mf_metrics["elapsed_s"] = round(time.time() - t0, 1)
            all_results.append(mf_metrics)
            print(f"    Spearman ρ={mf_metrics.get('spearman_rho','N/A')}, "
                  f"Sign acc={mf_metrics.get('sign_accuracy','N/A')}, "
                  f"R²_OOS={mf_metrics.get('r2_oos','N/A')}")

        # Level 2: Calibrated ABM
        if 2 in levels:
            print("\n  Level 2: Calibrated ABM")
            t0 = time.time()
            structural = calibrate_abm_structural(targets, train_mask, n_seeds=n_seeds)
            abm_pred = predict_abm(targets[test_mask], structural, n_seeds=n_seeds)
            abm_metrics = evaluate_predictions(observed, abm_pred, f"ABM_fold{fold+1}")
            abm_metrics["fold"] = fold + 1
            abm_metrics["model"] = "CalibratedABM"
            abm_metrics["elapsed_s"] = round(time.time() - t0, 1)
            all_results.append(abm_metrics)
            print(f"    Spearman ρ={abm_metrics.get('spearman_rho','N/A')}, "
                  f"Sign acc={abm_metrics.get('sign_accuracy','N/A')}, "
                  f"R²_OOS={abm_metrics.get('r2_oos','N/A')}")

        # Level 3: LLM-ABM
        if 3 in levels:
            print("\n  Level 3: LLM-ABM")
            t0 = time.time()
            if not hasattr(run_kfold_cv, '_api_available'):
                run_kfold_cv._api_available = _load_openai_key()
            if run_kfold_cv._api_available:
                training_context = build_training_context(targets, train_mask)
                if structural is None:
                    structural = calibrate_abm_structural(targets, train_mask, n_seeds=2)
                llm_pred = predict_llm_abm(targets, structural, training_context,
                                            test_mask, n_seeds=2)
                llm_metrics = evaluate_predictions(observed, llm_pred, f"LLM_fold{fold+1}")
            else:
                print("    API key not available — using greedy fallback")
                llm_pred = predict_abm(targets[test_mask], structural, n_seeds=n_seeds)
                llm_metrics = evaluate_predictions(observed, llm_pred,
                                                    f"LLM_fallback_fold{fold+1}")
            llm_metrics["fold"] = fold + 1
            llm_metrics["model"] = "LLM_ABM"
            llm_metrics["elapsed_s"] = round(time.time() - t0, 1)
            all_results.append(llm_metrics)
            print(f"    Spearman ρ={llm_metrics.get('spearman_rho','N/A')}, "
                  f"Sign acc={llm_metrics.get('sign_accuracy','N/A')}, "
                  f"R²_OOS={llm_metrics.get('r2_oos','N/A')}")

    return pd.DataFrame(all_results)


# ═══════════════════════════════════════════════════════════════════════════
# TEMPORAL OUT-OF-SAMPLE TEST
# ═══════════════════════════════════════════════════════════════════════════

def run_temporal_oos(targets: pd.DataFrame, n_seeds: int = 3) -> dict:
    """Temporal out-of-sample: train on 2017-2020, predict 2021-2025.

    Uses the full cell-level panel to compute displacement betas
    separately for early and late periods, then tests whether
    parameters calibrated on early period predict late period.
    """
    print("\n" + "="*70)
    print("TEMPORAL OUT-OF-SAMPLE TEST")
    print("="*70)

    # Load cell-level data
    cell_path = ROOT / "cell_ais_dfi_merged.parquet"
    if not cell_path.exists():
        print("  cell_ais_dfi_merged.parquet not found — skipping temporal OOS")
        return {}

    df = pd.read_parquet(cell_path)

    # Split into early and late periods
    early_mask = df["year"] <= 2020
    late_mask = df["year"] >= 2021

    # Compute per-EEZ betas for each period
    def compute_period_betas(period_df: pd.DataFrame, label: str) -> pd.DataFrame:
        betas = []
        for eez_id, g in period_df.groupby("eez_id"):
            mask = g["surge_lag2"].notna() & g["d_ais_z"].notna()
            g2 = g[mask]
            if len(g2) < 50 or g2["surge_lag2"].sum() < 5:
                continue
            x = g2["surge_lag2"].values.astype(float)
            y = g2["d_ais_z"].values.astype(float)
            slope, _, _, p_val, se = stats.linregress(x, y)
            betas.append({
                "eez_id": eez_id,
                f"beta_{label}": slope,
                f"se_{label}": se,
                f"p_{label}": p_val,
                f"n_{label}": len(g2),
            })
        return pd.DataFrame(betas)

    print("  Computing early-period betas (2017-2020)...")
    early_betas = compute_period_betas(df[early_mask], "early")
    print(f"    {len(early_betas)} EEZs with sufficient early data")

    print("  Computing late-period betas (2021-2025)...")
    late_betas = compute_period_betas(df[late_mask], "late")
    print(f"    {len(late_betas)} EEZs with sufficient late data")

    # Merge: EEZs with both periods
    merged = early_betas.merge(late_betas, on="eez_id")
    print(f"  {len(merged)} EEZs with data in both periods")

    if len(merged) < 5:
        print("  Insufficient overlap — skipping temporal OOS")
        return {}

    # Test 1: Does early beta predict late beta? (persistence)
    rho, p = stats.spearmanr(merged["beta_early"], merged["beta_late"])
    r, p_r = stats.pearsonr(merged["beta_early"], merged["beta_late"])
    print(f"\n  Persistence test (early β → late β):")
    print(f"    Spearman ρ = {rho:.3f}, p = {p:.4f}")
    print(f"    Pearson r  = {r:.3f}, p = {p_r:.4f}")

    # Test 2: Does mean-field model calibrated on early predict late?
    # Build targets for early period
    early_targets = targets.merge(
        early_betas.rename(columns={"beta_early": "beta_lag2", "se_early": "beta_se"}),
        on="eez_id", how="inner", suffixes=("_full", "")
    )
    if "beta_lag2" not in early_targets.columns:
        early_targets = early_targets.rename(columns={"beta_lag2_full": "beta_lag2"})

    # Only use EEZs in merged (have both periods)
    eez_both = set(merged["eez_id"])
    early_targets = early_targets[early_targets["eez_id"].isin(eez_both)].reset_index(drop=True)

    if len(early_targets) >= 5:
        # Calibrate on ALL early data (this is the temporal training set)
        train_mask_all = np.ones(len(early_targets), dtype=bool)

        print("\n  Calibrating mean-field on early period...")
        mf_model = calibrate_mean_field(early_targets, train_mask_all)
        train_median_ais = early_targets["mean_ais_hrs"].median()

        # Predict for late period using early-calibrated model
        mf_pred = predict_mean_field(mf_model, early_targets, train_median_ais)

        # Actual late-period betas for same EEZs
        late_lookup = merged.set_index("eez_id")["beta_late"]
        late_obs = early_targets["eez_id"].map(late_lookup).values

        valid = np.isfinite(late_obs) & np.isfinite(mf_pred)
        if valid.sum() >= 3:
            metrics = evaluate_predictions(late_obs[valid], mf_pred[valid],
                                           "MeanField_temporal")
            print(f"\n  Mean-field temporal OOS:")
            print(f"    Spearman ρ = {metrics['spearman_rho']}, p = {metrics['spearman_p']}")
            print(f"    Sign accuracy = {metrics['sign_accuracy']}")
            print(f"    R²_OOS = {metrics['r2_oos']}")
        else:
            metrics = {"note": "insufficient valid predictions"}
    else:
        metrics = {"note": "insufficient early targets"}

    return {
        "n_eez_both": len(merged),
        "persistence_rho": round(rho, 4),
        "persistence_p": round(p, 4),
        **metrics,
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="OOS ABM Framework")
    parser.add_argument("--level", type=int, default=2,
                        help="Max model level (1=math, 2=+ABM, 3=+LLM)")
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Number of CV folds")
    parser.add_argument("--n-seeds", type=int, default=3,
                        help="Seeds per ABM evaluation")
    parser.add_argument("--temporal", action="store_true",
                        help="Run temporal OOS test")
    parser.add_argument("--quick", action="store_true",
                        help="Quick run (fewer folds, seeds)")
    args = parser.parse_args()

    if args.quick:
        args.n_folds = 3
        args.n_seeds = 2

    print("="*70)
    print("OUT-OF-SAMPLE ABM FRAMEWORK")
    print("="*70)
    print(f"Levels: {list(range(1, args.level+1))}")
    print(f"Folds: {args.n_folds}, Seeds: {args.n_seeds}")
    print()

    # Load data
    print("Loading empirical targets...")
    targets = load_empirical_targets()
    print(f"  {len(targets)} EEZs with displacement betas")
    print(f"  Beta range: [{targets['beta_lag2'].min():.4f}, "
          f"{targets['beta_lag2'].max():.4f}]")
    print(f"  Negative (displacement): {(targets['beta_lag2'] < 0).sum()}/{len(targets)}")

    # Cross-validation
    levels = list(range(1, args.level + 1))
    cv_results = run_kfold_cv(targets, n_folds=args.n_folds,
                               levels=levels, n_seeds=args.n_seeds)

    # Summary
    print("\n" + "="*70)
    print("CROSS-VALIDATION SUMMARY")
    print("="*70)

    if "model" in cv_results.columns:
        summary = cv_results.groupby("model").agg({
            "spearman_rho": ["mean", "std"],
            "sign_accuracy": ["mean", "std"],
            "r2_oos": ["mean", "std"],
            "rmse": ["mean", "std"],
            "elapsed_s": "sum",
        })
        print(summary.to_string())

    # Save CV results
    cv_path = OUT_DIR / "cv_results.parquet"
    cv_results.to_parquet(cv_path, index=False)
    print(f"\nSaved: {cv_path}")

    # Also save as CSV for readability
    csv_path = OUT_DIR / "cv_results.csv"
    cv_results.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # Temporal OOS
    if args.temporal:
        temporal_results = run_temporal_oos(targets, n_seeds=args.n_seeds)
        if temporal_results:
            temporal_path = OUT_DIR / "temporal_oos_results.json"
            with open(temporal_path, "w") as f:
                json.dump(temporal_results, f, indent=2)
            print(f"\nSaved: {temporal_path}")

    # Final summary table
    print("\n" + "="*70)
    print("FINAL COMPARISON")
    print("="*70)

    if "model" in cv_results.columns:
        for model_name in cv_results["model"].unique():
            model_data = cv_results[cv_results["model"] == model_name]
            rho_mean = model_data["spearman_rho"].mean()
            rho_std = model_data["spearman_rho"].std()
            sign_mean = model_data["sign_accuracy"].mean()
            r2_mean = model_data["r2_oos"].mean()
            print(f"  {model_name:>15}: ρ={rho_mean:+.3f}±{rho_std:.3f}  "
                  f"sign={sign_mean:.1%}  R²_OOS={r2_mean:+.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
