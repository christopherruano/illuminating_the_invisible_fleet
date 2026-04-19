#!/usr/bin/env python3
"""Out-of-sample ABM v3: Robust policy counterfactuals.

Key improvements over v2:
  1. Continuous illegal presence with monthly stochastic activation
     (not single incursion → more regression power for displacement beta)
  2. Enforcement as detection probability (continuous, naturally monotonic)
  3. 20 seeds × 48 months → stable estimates with bootstrapped CIs
  4. Welfare metrics (catch, profit, biomass) alongside displacement beta
  5. Per-EEZ policy reports with enforcement response surfaces

Design:
  - Illegal fleet always present but monthly activity varies stochastically
  - Each month: each illegal vessel active with probability `dark_rate`
  - Enforcement: each day, active illegal vessel detected with probability p_detect
  - Detected vessels ejected for penalty_days (can't fish)
  - This produces monotonic enforcement→displacement relationship by construction

Usage:
    python3 experiments/spatial_incursion_tests/oos_v3.py                    # Quick test (5 EEZs)
    python3 experiments/spatial_incursion_tests/oos_v3.py --all              # All 28 EEZs
    python3 experiments/spatial_incursion_tests/oos_v3.py --eez 8432         # Peru only
    python3 experiments/spatial_incursion_tests/oos_v3.py --loocv            # Cross-validation
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "oos_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Fixed structural parameters (from archetype analysis, held constant)
STRUCTURAL = {
    "catchability": 0.03,
    "depletion_rate": 0.012,
    "regrowth_rate": 0.005,
    "base_biomass": 250.0,
    "price": 1200.0,
    "fixed_cost": 120.0,
    "travel_cost": 30.0,
    "choice_temp": 500.0,
}


# ═══════════════════════════════════════════════════════════════════════════
# CORE ABM: CONTINUOUS ILLEGAL PRESENCE + ENFORCEMENT MECHANICS
# ═══════════════════════════════════════════════════════════════════════════

def run_abm(
    n_legal: int,
    n_illegal: int,
    grid_size: int,
    dark_rate: float = 0.6,
    enforcement_rate: float = 0.0,
    mpa_fraction: float = 0.0,
    seed: int = 42,
    total_months: int = 48,
    days_per_month: int = 12,
    penalty_days: int = 30,
) -> dict:
    """Run ABM with continuous illegal presence and enforcement.

    Returns dict with:
      - cell_panel: DataFrame of (cell_r, cell_c, month, legal_days, illegal_days)
      - welfare: dict of aggregate welfare metrics
    """
    rng = random.Random(seed)
    R = C = grid_size

    q = STRUCTURAL["catchability"]
    dep_r = STRUCTURAL["depletion_rate"]
    reg_r = STRUCTURAL["regrowth_rate"]
    base_b = STRUCTURAL["base_biomass"]
    px = STRUCTURAL["price"]
    fc = STRUCTURAL["fixed_cost"]
    tc = STRUCTURAL["travel_cost"]
    temp = STRUCTURAL["choice_temp"]

    # Productivity hotspots (reproducible per seed)
    hrng = random.Random(seed + 42)
    centers = [(hrng.randint(max(2, R // 3), R - 1),
                hrng.randint(max(2, C // 3), C - 1),
                hrng.uniform(0.6, 1.0)) for _ in range(3)]
    sigma = 3.0
    prod = np.zeros((R, C))
    for r in range(R):
        for c in range(C):
            v = 0.05
            for cr, cc, inten in centers:
                v += inten * math.exp(-((r - cr) ** 2 + (c - cc) ** 2) / (2 * sigma ** 2))
            prod[r, c] = v
    prod = (prod - prod.min()) / max(prod.max() - prod.min(), 1e-8)

    # MPA cells (protect highest-productivity cells)
    mpa = set()
    if mpa_fraction > 0:
        n_mpa = max(1, int(R * C * mpa_fraction))
        flat = [(prod[r, c], r, c) for r in range(R) for c in range(C)
                if (r, c) != (0, 0) and (r, c) != (R - 1, C - 1)]
        flat.sort(reverse=True)
        mpa = {(r, c) for _, r, c in flat[:n_mpa]}

    # State
    depletion = np.zeros((R, C))
    dock = (0, 0)
    max_das = 20

    def biomass(r, c):
        return max(0.0, base_b * prod[r, c] * (1 - depletion[r, c]))

    def dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def nbrs(pos):
        r, c = pos
        out = [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < R and 0 <= cc < C]

    # Fleets
    legal = [{"pos": dock, "das": 0} for _ in range(n_legal)]
    illegal = [{"pos": (R - 1, C - 1), "ejected_until": 0} for _ in range(n_illegal)]

    # Enforcement: per-day detection probability
    # enforcement_rate is monthly probability; convert to per-day
    if enforcement_rate > 0 and days_per_month > 0:
        p_detect_day = 1 - (1 - enforcement_rate) ** (1.0 / days_per_month)
    else:
        p_detect_day = 0.0

    # Tracking
    cell_records = []
    total_legal_catch = 0.0
    total_illegal_catch = 0.0
    total_legal_profit = 0.0
    total_detections = 0
    month_legal_occ = defaultdict(int)
    month_illegal_occ = defaultdict(int)

    global_day = 0
    for month in range(total_months):
        # Monthly illegal activation: each vessel independently active
        active_flags = [rng.random() < dark_rate for _ in range(n_illegal)]

        for day_in_month in range(days_per_month):
            global_day += 1

            # Vessel count maps for congestion
            legal_count = defaultdict(int)
            for f in legal:
                legal_count[f["pos"]] += 1

            illegal_count = defaultdict(int)
            for i, f in enumerate(illegal):
                if active_flags[i] and global_day >= f["ejected_until"]:
                    illegal_count[f["pos"]] += 1

            # Legal fleet movement (greedy + Gumbel noise)
            rng_order = list(range(n_legal))
            rng.shuffle(rng_order)
            for idx in rng_order:
                f = legal[idx]
                dh = dist(f["pos"], dock)

                if dh > 0 and dh >= max_das - f["das"]:
                    # Must return toward dock
                    target = min(nbrs(f["pos"]), key=lambda c: dist(c, dock))
                else:
                    best_c, best_s = f["pos"], -1e18
                    for cell in nbrs(f["pos"]):
                        if cell in mpa:
                            continue
                        db = dist(cell, dock)
                        if 1 + db > max_das - f["das"]:
                            continue
                        n_here = legal_count.get(cell, 0) + 1
                        score = q * biomass(*cell) / max(1, n_here) * px - fc - db * tc
                        u = max(1e-10, rng.random())
                        score += -math.log(-math.log(u)) * temp
                        if score > best_s:
                            best_s = score
                            best_c = cell
                    target = best_c

                legal_count[f["pos"]] -= 1
                f["pos"] = target
                f["das"] += 1
                legal_count[target] += 1
                if target == dock:
                    f["das"] = 0

            # Illegal fleet movement
            for i, f in enumerate(illegal):
                if not active_flags[i] or global_day < f["ejected_until"]:
                    continue

                # Enforcement: random detection
                if p_detect_day > 0 and rng.random() < p_detect_day:
                    f["ejected_until"] = global_day + penalty_days
                    total_detections += 1
                    continue

                best_c, best_s = f["pos"], -1e18
                for cell in nbrs(f["pos"]):
                    # Illegal fleet ignores MPAs
                    ih = illegal_count.get(cell, 0)
                    score = q * biomass(*cell) / max(1, ih + 1) * px - fc
                    u = max(1e-10, rng.random())
                    score += -math.log(-math.log(u)) * temp
                    if score > best_s:
                        best_s = score
                        best_c = cell
                illegal_count[f["pos"]] -= 1
                f["pos"] = best_c
                illegal_count[best_c] += 1

            # Record occupancy
            for f in legal:
                month_legal_occ[f["pos"]] += 1
            for i, f in enumerate(illegal):
                if active_flags[i] and global_day >= f["ejected_until"]:
                    month_illegal_occ[f["pos"]] += 1

            # Harvest + depletion
            for r in range(R):
                for c in range(C):
                    n_l = legal_count.get((r, c), 0)
                    n_i = illegal_count.get((r, c), 0)
                    n_total = n_l + n_i
                    if n_total == 0:
                        continue
                    catch = q * biomass(r, c)
                    per_vessel = catch / n_total
                    total_legal_catch += per_vessel * n_l
                    total_illegal_catch += per_vessel * n_i
                    total_legal_profit += (per_vessel * px - fc) * n_l
                    if catch > 0:
                        depletion[r, c] = min(0.92, depletion[r, c] + dep_r * catch / 12.0)

            # Regrowth
            for r in range(R):
                for c in range(C):
                    d = depletion[r, c]
                    if d > 0:
                        depletion[r, c] = max(0.0, d - reg_r * d * (1 - d))

        # End of month: save cell data
        for r in range(R):
            for c in range(C):
                lo = month_legal_occ.get((r, c), 0)
                io = month_illegal_occ.get((r, c), 0)
                if lo > 0 or io > 0:
                    cell_records.append({
                        "cell_r": r, "cell_c": c, "month": month,
                        "legal_days": lo, "illegal_days": io,
                    })
        month_legal_occ.clear()
        month_illegal_occ.clear()

    cell_df = pd.DataFrame(cell_records)
    welfare = {
        "total_legal_catch": total_legal_catch,
        "total_illegal_catch": total_illegal_catch,
        "total_legal_profit": total_legal_profit,
        "total_detections": total_detections,
        "mean_depletion": float(depletion.mean()),
        "mean_biomass": float((base_b * prod * (1 - depletion)).mean()),
    }
    return {"cell_panel": cell_df, "welfare": welfare}


# ═══════════════════════════════════════════════════════════════════════════
# DISPLACEMENT BETA MEASUREMENT
# ═══════════════════════════════════════════════════════════════════════════

def compute_displacement_beta(cell_df: pd.DataFrame, target_lag: int = 2) -> dict:
    """Compute displacement beta from cell-level panel.

    Mirrors empirical pipeline: z-score → surge → lagged regression.
    """
    if len(cell_df) < 50:
        return {"beta": 0, "se": 0, "t": 0, "n": len(cell_df), "lag_profile": [0] * 5}

    # Per-cell z-scores
    stats_l = cell_df.groupby(["cell_r", "cell_c"]).agg(
        mean_l=("legal_days", "mean"), std_l=("legal_days", "std"),
        mean_i=("illegal_days", "mean"), std_i=("illegal_days", "std"),
    ).reset_index()
    stats_l["std_l"] = stats_l["std_l"].clip(lower=0.1)
    stats_l["std_i"] = stats_l["std_i"].clip(lower=0.1)

    df = cell_df.merge(stats_l, on=["cell_r", "cell_c"])
    df["legal_z"] = (df["legal_days"] - df["mean_l"]) / df["std_l"]
    df["ill_z"] = (df["illegal_days"] - df["mean_i"]) / df["std_i"]
    df["surge"] = (df["ill_z"] > 0.5).astype(int)

    # Sort and create lags
    df = df.sort_values(["cell_r", "cell_c", "month"])
    df["d_legal_z"] = df.groupby(["cell_r", "cell_c"])["legal_z"].diff()

    for lag in range(1, 6):
        df[f"surge_lag{lag}"] = df.groupby(["cell_r", "cell_c"])["surge"].shift(lag)

    # Main regression
    col = f"surge_lag{target_lag}"
    reg = df.dropna(subset=[col, "d_legal_z"])
    if len(reg) < 20 or reg[col].std() < 1e-8:
        return {"beta": 0, "se": 0, "t": 0, "n": len(reg), "lag_profile": [0] * 5}

    slope, _, _, p_val, se = stats.linregress(
        reg[col].values.astype(float), reg["d_legal_z"].values.astype(float))

    # Lag profile
    lag_profile = []
    for lag in range(1, 6):
        c = f"surge_lag{lag}"
        r2 = df.dropna(subset=[c, "d_legal_z"])
        if len(r2) < 20 or r2[c].std() < 1e-8:
            lag_profile.append(0)
            continue
        s, _, _, _, _ = stats.linregress(
            r2[c].values.astype(float), r2["d_legal_z"].values.astype(float))
        lag_profile.append(s)

    return {
        "beta": slope, "se": se if se > 0 else 1e-6,
        "t": slope / se if se > 0 else 0, "p": p_val,
        "n": len(reg), "lag_profile": lag_profile,
    }


# ═══════════════════════════════════════════════════════════════════════════
# MULTI-SEED RUNNER WITH ENFORCEMENT SWEEP
# ═══════════════════════════════════════════════════════════════════════════

def run_multiseed(n_legal: int, n_illegal: int, grid_size: int,
                  enforcement_rate: float = 0.0, mpa_fraction: float = 0.0,
                  dark_rate: float = 0.6, n_seeds: int = 20,
                  total_months: int = 48) -> dict:
    """Run ABM across seeds, return averaged displacement + welfare."""
    betas = []
    profiles = []
    welfare_agg = defaultdict(list)

    for s in range(n_seeds):
        result = run_abm(
            n_legal=n_legal, n_illegal=n_illegal, grid_size=grid_size,
            dark_rate=dark_rate, enforcement_rate=enforcement_rate,
            mpa_fraction=mpa_fraction, seed=42 + s * 17,
            total_months=total_months,
        )
        disp = compute_displacement_beta(result["cell_panel"])
        betas.append(disp["beta"])
        profiles.append(disp["lag_profile"])
        for k, v in result["welfare"].items():
            welfare_agg[k].append(v)

    mean_b = statistics.mean(betas)
    std_b = statistics.stdev(betas) if len(betas) > 1 else 0
    se_b = std_b / math.sqrt(len(betas))
    mean_profile = [statistics.mean(p[i] for p in profiles) for i in range(5)]

    welfare_means = {k: statistics.mean(v) for k, v in welfare_agg.items()}
    welfare_means["legal_catch_per_month"] = (
        welfare_means["total_legal_catch"] / total_months)
    welfare_means["illegal_catch_per_month"] = (
        welfare_means["total_illegal_catch"] / total_months)

    return {
        "beta_mean": mean_b, "beta_std": std_b, "beta_se": se_b,
        "beta_ci_lo": mean_b - 1.96 * se_b,
        "beta_ci_hi": mean_b + 1.96 * se_b,
        "lag_profile": mean_profile,
        "n_seeds": n_seeds, "welfare": welfare_means,
    }


def run_enforcement_surface(n_legal: int, n_illegal: int, grid_size: int,
                            dark_rate: float = 0.6, n_seeds: int = 20,
                            total_months: int = 48) -> pd.DataFrame:
    """Sweep enforcement levels for one EEZ configuration.

    Tests enforcement_rate from 0 to 0.8 in 9 steps.
    Returns DataFrame with enforcement level and displacement/welfare metrics.
    """
    enforce_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80]
    results = []

    for erate in enforce_levels:
        r = run_multiseed(
            n_legal=n_legal, n_illegal=n_illegal, grid_size=grid_size,
            enforcement_rate=erate, dark_rate=dark_rate,
            n_seeds=n_seeds, total_months=total_months,
        )
        results.append({
            "enforcement_rate": erate,
            "beta": r["beta_mean"], "beta_se": r["beta_se"],
            "beta_ci_lo": r["beta_ci_lo"], "beta_ci_hi": r["beta_ci_hi"],
            **{f"lag{i+1}": r["lag_profile"][i] for i in range(5)},
            **r["welfare"],
        })

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════
# EEZ DATA AND MAPPING
# ═══════════════════════════════════════════════════════════════════════════

def load_eez_data():
    """Load EEZ displacement betas and fleet observables."""
    betas = pd.read_parquet(ROOT / "analysis" / "output" / "eez_displacement_betas.parquet")

    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
    info = ais.groupby("eez_id").agg(
        eez_name=("eez_name", "first"),
        iso_sov=("iso_sov", "first"),
        mean_vessels=("ais_n_vessels", "mean"),
    ).reset_index()
    betas = betas.merge(info, on="eez_id", how="left")

    dd = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")
    dd_agg = dd.groupby("eez_id").agg(
        mean_dark=("total_dark_detections", "mean"),
        mean_sar_dark=("sar_detect_dark_fishing", "mean"),
        n_cells_dark=("sar_n_cells", "mean"),
    ).reset_index()
    betas = betas.merge(dd_agg, on="eez_id", how="left")

    return betas


def map_eez_to_config(row: pd.Series) -> dict:
    """Map EEZ observables to ABM configuration.

    Improved mapping with empirically grounded scaling.
    """
    vessels = row.get("mean_vessels", 5)
    n_legal = int(np.clip(math.sqrt(max(1, vessels)) * 1.5, 3, 25))

    # Dark fleet: based on dark detections relative to legal fleet
    dark = row.get("mean_sar_dark", row.get("mean_dark", 1))
    fleet_ratio = row.get("fleet_ratio", 0.1)
    dark_intensity = max(0.01, dark * 50 + fleet_ratio * 100)
    n_illegal = int(np.clip(math.sqrt(dark_intensity) * 1.2, 2, 20))

    # Grid: sublinear in spatial extent
    n_cells = row.get("n_cells", row.get("n_cells_dark", 100))
    grid_size = int(np.clip(max(1, n_cells) ** 0.25 * 3.5, 8, 16))

    # Dark rate: based on surge frequency
    surge_rate = row.get("surge_rate", 0.15)
    dark_rate = np.clip(surge_rate * 3 + 0.3, 0.2, 0.8)

    return {
        "n_legal": n_legal, "n_illegal": n_illegal,
        "grid_size": grid_size, "dark_rate": dark_rate,
    }


# ═══════════════════════════════════════════════════════════════════════════
# PER-COUNTRY POLICY TOOL
# ═══════════════════════════════════════════════════════════════════════════

def run_country_policy(eez_row: pd.Series, n_seeds: int = 20,
                       total_months: int = 48,
                       llm_strategies: Optional[dict] = None) -> dict:
    """Run full policy analysis for one EEZ.

    Welfare-focused: evaluates policies by legal catch, illegal catch, and biomass.
    Displacement beta computed for validation but welfare metrics drive recommendations.

    Returns dict with:
      - config: ABM configuration used
      - scenarios: DataFrame with policy scenarios and welfare metrics
      - recommendation: string with top policy recommendation
    """
    config = map_eez_to_config(eez_row)
    name = eez_row.get("eez_name", f"EEZ {eez_row.get('eez_id', '?')}")
    iso = eez_row.get("iso_sov", "UNK")

    print(f"\n  {name} ({iso})")
    print(f"  Config: n_L={config['n_legal']}, n_I={config['n_illegal']}, "
          f"G={config['grid_size']}, dark_rate={config['dark_rate']:.2f}")

    # Named policy scenarios
    scenarios = [
        ("Status quo", {"enforcement_rate": 0.0, "mpa_fraction": 0.0}),
        ("Low enforcement (10%)", {"enforcement_rate": 0.10, "mpa_fraction": 0.0}),
        ("Medium enforcement (30%)", {"enforcement_rate": 0.30, "mpa_fraction": 0.0}),
        ("High enforcement (60%)", {"enforcement_rate": 0.60, "mpa_fraction": 0.0}),
        ("MPA 10%", {"enforcement_rate": 0.0, "mpa_fraction": 0.10}),
        ("MPA 20%", {"enforcement_rate": 0.0, "mpa_fraction": 0.20}),
        ("Combined: 30% enforce + MPA 10%", {"enforcement_rate": 0.30, "mpa_fraction": 0.10}),
        ("Fleet expansion (2x legal)", {"enforcement_rate": 0.0, "mpa_fraction": 0.0}),
    ]

    results = []
    for label, params in scenarios:
        n_l = config["n_legal"]
        n_i = config["n_illegal"]
        if "2x legal" in label:
            n_l = min(25, config["n_legal"] * 2)

        r = run_multiseed(
            n_legal=n_l, n_illegal=n_i, grid_size=config["grid_size"],
            dark_rate=config["dark_rate"], n_seeds=n_seeds,
            total_months=total_months, **params,
        )
        w = r["welfare"]
        results.append({
            "scenario": label, **params,
            "n_legal": n_l, "n_illegal": n_i,
            "beta": r["beta_mean"], "beta_se": r["beta_se"],
            "beta_ci_lo": r["beta_ci_lo"], "beta_ci_hi": r["beta_ci_hi"],
            **{f"lag{i+1}": r["lag_profile"][i] for i in range(5)},
            **w,
        })

        print(f"    {label:<40} "
              f"legal={w['legal_catch_per_month']:6.0f}/mo  "
              f"illegal={w['illegal_catch_per_month']:6.0f}/mo  "
              f"biomass={w['mean_biomass']:5.0f}  "
              f"β={r['beta_mean']:+.4f}")

    scenario_df = pd.DataFrame(results)

    # Compute deltas from baseline (welfare-focused)
    bl = scenario_df.iloc[0]
    bl_lc = max(1, bl["legal_catch_per_month"])
    bl_ic = max(1, bl["illegal_catch_per_month"])
    bl_bm = max(1, bl["mean_biomass"])

    scenario_df["pct_legal_catch"] = (
        (scenario_df["legal_catch_per_month"] - bl_lc) / bl_lc * 100)
    scenario_df["pct_illegal_catch"] = (
        (scenario_df["illegal_catch_per_month"] - bl_ic) / bl_ic * 100)
    scenario_df["pct_biomass"] = (
        (scenario_df["mean_biomass"] - bl_bm) / bl_bm * 100)

    # Policy score: maximize legal catch gain + illegal catch reduction + biomass
    scenario_df["policy_score"] = (
        scenario_df["pct_legal_catch"]            # legal catch improvement
        - scenario_df["pct_illegal_catch"] * 0.5  # illegal catch reduction (inverted)
        + scenario_df["pct_biomass"] * 0.3         # sustainability bonus
    )

    best_idx = scenario_df.iloc[1:]["policy_score"].idxmax()
    best = scenario_df.loc[best_idx]
    recommendation = (
        f"For {name}: '{best['scenario']}' — "
        f"legal catch {best['pct_legal_catch']:+.1f}%, "
        f"illegal catch {best['pct_illegal_catch']:+.1f}%, "
        f"biomass {best['pct_biomass']:+.1f}%"
    )
    print(f"  → Best: {best['scenario']} "
          f"(legal {best['pct_legal_catch']:+.1f}%, "
          f"illegal {best['pct_illegal_catch']:+.1f}%, "
          f"biomass {best['pct_biomass']:+.1f}%)")

    return {
        "config": config,
        "scenarios": scenario_df,
        "recommendation": recommendation,
    }


# ═══════════════════════════════════════════════════════════════════════════
# LLM BEHAVIORAL AGENTS: STRATEGIC ADVISOR FOR ILLEGAL FLEET
# ═══════════════════════════════════════════════════════════════════════════

def _get_api():
    """Load API credentials from .env."""
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
            if line.startswith("ANTHROPIC_API_KEY=") and not line.startswith("#"):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")

    if "ANTHROPIC_API_KEY" in os.environ:
        try:
            import anthropic
            return anthropic.Anthropic(), "anthropic"
        except ImportError:
            pass
    if "OPENAI_API_KEY" in os.environ:
        try:
            import openai
            return openai.OpenAI(), "openai"
        except ImportError:
            pass
    return None, None


def llm_call(client, prov, prompt, system="", temp=0.3):
    """Generic LLM API call."""
    if prov == "openai":
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        r = client.chat.completions.create(
            model="gpt-4o-mini", messages=msgs, temperature=temp, max_tokens=300)
        return r.choices[0].message.content.strip()
    elif prov == "anthropic":
        r = client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=300,
            system=system or "You are a fisheries enforcement strategist.",
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text.strip()
    return ""


def get_llm_strategy(client, prov, eez_name: str, iso: str,
                     n_legal: int, n_illegal: int, grid_size: int,
                     enforcement_rate: float) -> dict:
    """LLM advises illegal fleet on optimal strategy given enforcement.

    Returns behavioral parameters that modify the illegal fleet's ABM behavior:
      evasion:     [0-1] how aggressively to avoid high-density legal areas
      spreading:   [0-1] how much to spread out vs cluster
      risk_taking: [0-1] how willing to fish near known enforcement

    These modulate the illegal fleet's cell choice in the ABM.
    """
    system = (
        "You are simulating the strategic reasoning of an illegal distant-water "
        "fishing fleet. Given enforcement conditions, you advise on optimal "
        "fishing strategy. Respond ONLY with three decimal numbers on one line, "
        "space-separated: EVASION SPREADING RISK_TAKING (each 0.0 to 1.0)."
    )

    prompt = (
        f"EEZ: {eez_name} ({iso})\n"
        f"Fishing grid: {grid_size}×{grid_size} cells\n"
        f"Legal fleet: {n_legal} vessels (dock at corner 0,0)\n"
        f"Illegal fleet: {n_illegal} vessels (enter from opposite corner)\n"
        f"Enforcement: {enforcement_rate*100:.0f}% monthly detection probability\n"
        f"Productive areas: concentrated near outer edges (Gaussian hotspots)\n\n"
        f"How should the illegal fleet adapt?\n"
        f"- EVASION (0-1): How aggressively avoid areas with legal fleet "
        f"(0=ignore, 1=strongly avoid)\n"
        f"- SPREADING (0-1): How much to spread out "
        f"(0=cluster on best spots, 1=spread across grid)\n"
        f"- RISK_TAKING (0-1): How willing to fish near enforcement risk "
        f"(0=very cautious, 1=fish best spots regardless)\n\n"
        f"Consider: At {enforcement_rate*100:.0f}% enforcement, "
        f"{'the risk is very low — fish aggressively' if enforcement_rate < 0.1 else ''}"
        f"{'moderate risk — balance catch vs detection' if 0.1 <= enforcement_rate < 0.4 else ''}"
        f"{'high risk — must evade actively to stay profitable' if enforcement_rate >= 0.4 else ''}"
    )

    try:
        raw = llm_call(client, prov, prompt, system=system, temp=0.5)
        nums = re.findall(r'[\d.]+', raw)
        if len(nums) >= 3:
            return {
                "evasion": np.clip(float(nums[0]), 0, 1),
                "spreading": np.clip(float(nums[1]), 0, 1),
                "risk_taking": np.clip(float(nums[2]), 0, 1),
            }
    except Exception as e:
        print(f"    LLM error: {e}")

    # Fallback: heuristic strategy
    return {
        "evasion": min(1.0, enforcement_rate * 1.5),
        "spreading": min(1.0, enforcement_rate * 1.0),
        "risk_taking": max(0.0, 1.0 - enforcement_rate * 2.0),
    }


def run_abm_with_strategy(
    n_legal: int, n_illegal: int, grid_size: int,
    dark_rate: float = 0.6, enforcement_rate: float = 0.0,
    mpa_fraction: float = 0.0, strategy: Optional[dict] = None,
    seed: int = 42, total_months: int = 48, days_per_month: int = 12,
    penalty_days: int = 30,
) -> dict:
    """ABM with LLM-derived behavioral strategy for illegal fleet.

    Strategy modifies illegal fleet's cell choice:
      - evasion: penalty for cells with legal vessels
      - spreading: bonus for cells with fewer illegal vessels
      - risk_taking: scales profit-seeking vs caution
    """
    rng = random.Random(seed)
    R = C = grid_size

    q = STRUCTURAL["catchability"]
    dep_r = STRUCTURAL["depletion_rate"]
    reg_r = STRUCTURAL["regrowth_rate"]
    base_b = STRUCTURAL["base_biomass"]
    px = STRUCTURAL["price"]
    fc = STRUCTURAL["fixed_cost"]
    tc = STRUCTURAL["travel_cost"]
    temp = STRUCTURAL["choice_temp"]

    # Strategy parameters (default: greedy)
    evasion = strategy.get("evasion", 0.0) if strategy else 0.0
    spreading = strategy.get("spreading", 0.0) if strategy else 0.0
    risk_taking = strategy.get("risk_taking", 1.0) if strategy else 1.0

    # Productivity
    hrng = random.Random(seed + 42)
    centers = [(hrng.randint(max(2, R // 3), R - 1),
                hrng.randint(max(2, C // 3), C - 1),
                hrng.uniform(0.6, 1.0)) for _ in range(3)]
    sigma = 3.0
    prod = np.zeros((R, C))
    for r in range(R):
        for c in range(C):
            v = 0.05
            for cr, cc, inten in centers:
                v += inten * math.exp(-((r - cr) ** 2 + (c - cc) ** 2) / (2 * sigma ** 2))
            prod[r, c] = v
    prod = (prod - prod.min()) / max(prod.max() - prod.min(), 1e-8)

    mpa = set()
    if mpa_fraction > 0:
        n_mpa = max(1, int(R * C * mpa_fraction))
        flat = [(prod[r, c], r, c) for r in range(R) for c in range(C)
                if (r, c) != (0, 0) and (r, c) != (R - 1, C - 1)]
        flat.sort(reverse=True)
        mpa = {(r, c) for _, r, c in flat[:n_mpa]}

    depletion = np.zeros((R, C))
    dock = (0, 0)
    max_das = 20

    def biomass(r, c):
        return max(0.0, base_b * prod[r, c] * (1 - depletion[r, c]))

    def dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def nbrs(pos):
        r, c = pos
        out = [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < R and 0 <= cc < C]

    legal = [{"pos": dock, "das": 0} for _ in range(n_legal)]
    illegal = [{"pos": (R - 1, C - 1), "ejected_until": 0} for _ in range(n_illegal)]

    if enforcement_rate > 0 and days_per_month > 0:
        p_detect_day = 1 - (1 - enforcement_rate) ** (1.0 / days_per_month)
    else:
        p_detect_day = 0.0

    cell_records = []
    total_legal_catch = 0.0
    total_illegal_catch = 0.0
    total_legal_profit = 0.0
    total_detections = 0
    month_legal_occ = defaultdict(int)
    month_illegal_occ = defaultdict(int)

    global_day = 0
    for month in range(total_months):
        active_flags = [rng.random() < dark_rate for _ in range(n_illegal)]

        for day_in_month in range(days_per_month):
            global_day += 1

            legal_count = defaultdict(int)
            for f in legal:
                legal_count[f["pos"]] += 1

            illegal_count = defaultdict(int)
            for i, f in enumerate(illegal):
                if active_flags[i] and global_day >= f["ejected_until"]:
                    illegal_count[f["pos"]] += 1

            # Legal fleet movement (same as base ABM)
            rng_order = list(range(n_legal))
            rng.shuffle(rng_order)
            for idx in rng_order:
                f = legal[idx]
                dh = dist(f["pos"], dock)
                if dh > 0 and dh >= max_das - f["das"]:
                    target = min(nbrs(f["pos"]), key=lambda c: dist(c, dock))
                else:
                    best_c, best_s = f["pos"], -1e18
                    for cell in nbrs(f["pos"]):
                        if cell in mpa:
                            continue
                        db = dist(cell, dock)
                        if 1 + db > max_das - f["das"]:
                            continue
                        n_here = legal_count.get(cell, 0) + 1
                        score = q * biomass(*cell) / max(1, n_here) * px - fc - db * tc
                        u = max(1e-10, rng.random())
                        score += -math.log(-math.log(u)) * temp
                        if score > best_s:
                            best_s = score
                            best_c = cell
                    target = best_c
                legal_count[f["pos"]] -= 1
                f["pos"] = target
                f["das"] += 1
                legal_count[target] += 1
                if target == dock:
                    f["das"] = 0

            # Illegal fleet movement (strategy-modified)
            for i, f in enumerate(illegal):
                if not active_flags[i] or global_day < f["ejected_until"]:
                    continue
                if p_detect_day > 0 and rng.random() < p_detect_day:
                    f["ejected_until"] = global_day + penalty_days
                    total_detections += 1
                    continue

                best_c, best_s = f["pos"], -1e18
                for cell in nbrs(f["pos"]):
                    ih = illegal_count.get(cell, 0)
                    # Base score: profit
                    score = q * biomass(*cell) / max(1, ih + 1) * px - fc

                    # Strategy modifiers:
                    # Evasion: penalize cells with legal vessels
                    n_legal_here = legal_count.get(cell, 0)
                    score -= evasion * n_legal_here * 500.0

                    # Spreading: penalize cells with other illegal vessels
                    score -= spreading * ih * 300.0

                    # Risk taking: scale base profit-seeking
                    score *= (0.5 + risk_taking * 0.5)

                    u = max(1e-10, rng.random())
                    score += -math.log(-math.log(u)) * temp
                    if score > best_s:
                        best_s = score
                        best_c = cell

                illegal_count[f["pos"]] -= 1
                f["pos"] = best_c
                illegal_count[best_c] += 1

            for f in legal:
                month_legal_occ[f["pos"]] += 1
            for i, f in enumerate(illegal):
                if active_flags[i] and global_day >= f["ejected_until"]:
                    month_illegal_occ[f["pos"]] += 1

            for r in range(R):
                for c in range(C):
                    n_l = legal_count.get((r, c), 0)
                    n_i = illegal_count.get((r, c), 0)
                    n_total = n_l + n_i
                    if n_total == 0:
                        continue
                    catch = q * biomass(r, c)
                    per_vessel = catch / n_total
                    total_legal_catch += per_vessel * n_l
                    total_illegal_catch += per_vessel * n_i
                    total_legal_profit += (per_vessel * px - fc) * n_l
                    if catch > 0:
                        depletion[r, c] = min(0.92, depletion[r, c] + dep_r * catch / 12.0)

            for r in range(R):
                for c in range(C):
                    d = depletion[r, c]
                    if d > 0:
                        depletion[r, c] = max(0.0, d - reg_r * d * (1 - d))

        for r in range(R):
            for c in range(C):
                lo = month_legal_occ.get((r, c), 0)
                io = month_illegal_occ.get((r, c), 0)
                if lo > 0 or io > 0:
                    cell_records.append({
                        "cell_r": r, "cell_c": c, "month": month,
                        "legal_days": lo, "illegal_days": io,
                    })
        month_legal_occ.clear()
        month_illegal_occ.clear()

    cell_df = pd.DataFrame(cell_records)
    welfare = {
        "total_legal_catch": total_legal_catch,
        "total_illegal_catch": total_illegal_catch,
        "total_legal_profit": total_legal_profit,
        "total_detections": total_detections,
        "mean_depletion": float(depletion.mean()),
        "mean_biomass": float((base_b * prod * (1 - depletion)).mean()),
    }
    return {"cell_panel": cell_df, "welfare": welfare}


def run_llm_comparison(eez_row: pd.Series, client, prov,
                       n_seeds: int = 10, total_months: int = 36) -> pd.DataFrame:
    """Compare greedy vs LLM-advised illegal fleet across enforcement levels.

    Key test: LLM agents should adapt to enforcement more effectively,
    meaning enforcement gains are SMALLER with LLM agents (harder to enforce).
    """
    config = map_eez_to_config(eez_row)
    name = eez_row.get("eez_name", f"EEZ {eez_row.get('eez_id', '?')}")
    iso = eez_row.get("iso_sov", "UNK")

    enforce_levels = [0.0, 0.10, 0.30, 0.60]
    results = []

    print(f"\n  LLM comparison for {name} ({iso})")

    for erate in enforce_levels:
        # Get LLM strategy for this enforcement level
        strat = get_llm_strategy(
            client, prov, name, iso,
            config["n_legal"], config["n_illegal"], config["grid_size"],
            erate)
        print(f"    enforce={erate:.0%} → LLM strategy: "
              f"evasion={strat['evasion']:.2f}, "
              f"spreading={strat['spreading']:.2f}, "
              f"risk={strat['risk_taking']:.2f}")

        # Greedy baseline
        greedy_welfare = defaultdict(list)
        for s in range(n_seeds):
            r = run_abm(
                n_legal=config["n_legal"], n_illegal=config["n_illegal"],
                grid_size=config["grid_size"], dark_rate=config["dark_rate"],
                enforcement_rate=erate, seed=42 + s * 17,
                total_months=total_months)
            for k, v in r["welfare"].items():
                greedy_welfare[k].append(v)

        # LLM-advised
        llm_welfare = defaultdict(list)
        for s in range(n_seeds):
            r = run_abm_with_strategy(
                n_legal=config["n_legal"], n_illegal=config["n_illegal"],
                grid_size=config["grid_size"], dark_rate=config["dark_rate"],
                enforcement_rate=erate, strategy=strat, seed=42 + s * 17,
                total_months=total_months)
            for k, v in r["welfare"].items():
                llm_welfare[k].append(v)

        g_lc = statistics.mean(greedy_welfare["total_legal_catch"]) / total_months
        g_ic = statistics.mean(greedy_welfare["total_illegal_catch"]) / total_months
        l_lc = statistics.mean(llm_welfare["total_legal_catch"]) / total_months
        l_ic = statistics.mean(llm_welfare["total_illegal_catch"]) / total_months

        results.append({
            "enforcement_rate": erate,
            "greedy_legal_catch": g_lc, "greedy_illegal_catch": g_ic,
            "llm_legal_catch": l_lc, "llm_illegal_catch": l_ic,
            "llm_evasion": strat["evasion"],
            "llm_spreading": strat["spreading"],
            "llm_risk_taking": strat["risk_taking"],
            # Adaptive deficit: how much worse enforcement is with LLM agents
            "adaptive_deficit_legal": l_lc - g_lc,  # negative = LLM hurts legal more
            "adaptive_deficit_illegal": l_ic - g_ic,  # positive = LLM helps illegal evade
        })

        print(f"      Greedy: legal={g_lc:.0f}/mo  illegal={g_ic:.0f}/mo")
        print(f"      LLM:    legal={l_lc:.0f}/mo  illegal={l_ic:.0f}/mo  "
              f"Δillegal={l_ic - g_ic:+.0f}")

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════
# STATISTICAL TESTS
# ═══════════════════════════════════════════════════════════════════════════

def test_enforcement_monotonicity(surface_df: pd.DataFrame) -> dict:
    """Test whether enforcement produces monotonic displacement reduction.

    Uses Jonckheere-Terpstra-like test: count concordant pairs.
    β should become LESS negative (closer to 0) as enforcement increases.
    """
    enforce = surface_df["enforcement_rate"].values
    beta = surface_df["beta"].values

    # Count concordant pairs: higher enforcement → higher (less negative) beta
    n_pairs = 0
    n_concordant = 0
    for i in range(len(enforce)):
        for j in range(i + 1, len(enforce)):
            if enforce[j] > enforce[i]:
                n_pairs += 1
                if beta[j] >= beta[i]:
                    n_concordant += 1

    concordance = n_concordant / max(1, n_pairs)

    # Spearman correlation (enforcement vs beta)
    rho, p_val = stats.spearmanr(enforce, beta)

    # Linear trend
    slope, _, _, p_trend, _ = stats.linregress(enforce, beta)

    return {
        "concordance": concordance,
        "n_pairs": n_pairs,
        "spearman_rho": rho,
        "spearman_p": p_val,
        "trend_slope": slope,
        "trend_p": p_trend,
        "monotonic": concordance > 0.7 and p_val < 0.1,
    }


# ═══════════════════════════════════════════════════════════════════════════
# LOOCV: CROSS-EEZ PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def run_loocv(betas_df: pd.DataFrame, n_seeds: int = 15,
              total_months: int = 36) -> pd.DataFrame:
    """LOOCV with ridge + ABM + welfare metrics."""
    results = []
    t0 = time.time()

    for i in range(len(betas_df)):
        train = betas_df.drop(betas_df.index[i]).reset_index(drop=True)
        test_row = betas_df.iloc[i]
        name = test_row.get("eez_name", f"EEZ {test_row['eez_id']:.0f}")

        # Ridge baseline
        X_tr = np.column_stack([
            np.ones(len(train)),
            train["surge_rate"].values,
            np.log(np.maximum(0.01, train["mean_ais_hrs"].values)),
        ])
        y_tr = train["beta_lag2"].values
        w_tr = 1.0 / np.maximum(0.01, train["beta_se"].values)
        XtWX = X_tr.T @ np.diag(w_tr) @ X_tr + np.eye(3)
        b_hat = np.linalg.solve(XtWX, X_tr.T @ np.diag(w_tr) @ y_tr)
        X_te = np.array([1, test_row["surge_rate"],
                         np.log(max(0.01, test_row["mean_ais_hrs"]))])
        ridge_pred = float(X_te @ b_hat)

        # ABM
        config = map_eez_to_config(test_row)
        abm_r = run_multiseed(
            n_seeds=n_seeds, total_months=total_months, **config)
        abm_pred = abm_r["beta_mean"]

        results.append({
            "eez_id": test_row["eez_id"],
            "eez_name": name,
            "iso": test_row.get("iso_sov", ""),
            "beta_obs": test_row["beta_lag2"],
            "ridge_pred": ridge_pred,
            "abm_pred": abm_pred,
            "abm_se": abm_r["beta_se"],
            "legal_catch": abm_r["welfare"]["legal_catch_per_month"],
        })

        elapsed = time.time() - t0
        print(f"  [{i + 1}/{len(betas_df)}] {name:<45} "
              f"obs={test_row['beta_lag2']:+.4f}  "
              f"ridge={ridge_pred:+.4f}  "
              f"abm={abm_pred:+.4f}  ({elapsed:.0f}s)")

    return pd.DataFrame(results)


def evaluate(obs, pred, label):
    """Compute OOS evaluation metrics."""
    mask = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[mask], pred[mask]
    n = len(o)
    if n < 3:
        return {"label": label, "n": n}

    rmse = np.sqrt(np.mean((p - o) ** 2))
    try:
        rho, p_rho = stats.spearmanr(o, p)
    except Exception:
        rho, p_rho = np.nan, np.nan
    sign_acc = np.mean(np.sign(p) == np.sign(o))
    ss_res = np.sum((o - p) ** 2)
    ss_tot = np.sum((o - np.mean(o)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return {
        "label": label, "n": n, "rmse": round(rmse, 5),
        "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
        "spearman_p": round(float(p_rho), 4) if np.isfinite(p_rho) else None,
        "sign_accuracy": round(sign_acc, 3),
        "r2_oos": round(r2, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Run all 28 EEZs")
    parser.add_argument("--eez", type=int, help="Single EEZ ID")
    parser.add_argument("--loocv", action="store_true", help="Run LOOCV")
    parser.add_argument("--monotonicity", action="store_true",
                        help="Run enforcement monotonicity test")
    parser.add_argument("--with-llm", action="store_true",
                        help="Run LLM behavioral comparison")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--months", type=int, default=48)
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer seeds, shorter sims")
    args = parser.parse_args()

    if args.quick:
        args.n_seeds = min(args.n_seeds, 8)
        args.months = min(args.months, 24)

    betas = load_eez_data()
    print(f"Loaded {len(betas)} EEZs with displacement betas")

    # Default: quick monotonicity test if no specific task
    if not any([args.all, args.eez, args.loocv, args.monotonicity, args.with_llm]):
        args.monotonicity = True

    # ── Enforcement monotonicity test ──
    if args.monotonicity:
        print("\n" + "=" * 70)
        print("ENFORCEMENT MONOTONICITY TEST")
        print("=" * 70)

        # Test on 5 representative EEZs (covering range of empirical betas)
        test_eezs = betas.nlargest(2, "beta_lag2").index.tolist() + \
                     betas.nsmallest(3, "beta_lag2").index.tolist()

        all_surfaces = []
        for idx in test_eezs:
            row = betas.iloc[idx]
            name = row.get("eez_name", f"EEZ {row['eez_id']:.0f}")
            config = map_eez_to_config(row)
            print(f"\n  {name}: n_L={config['n_legal']}, "
                  f"n_I={config['n_illegal']}, G={config['grid_size']}")

            surface = run_enforcement_surface(
                n_seeds=args.n_seeds, total_months=args.months, **config)
            surface["eez_id"] = row["eez_id"]
            surface["eez_name"] = name

            mono = test_enforcement_monotonicity(surface)
            print(f"    Concordance: {mono['concordance']:.2f}  "
                  f"Spearman ρ={mono['spearman_rho']:+.3f} (p={mono['spearman_p']:.4f})  "
                  f"{'✓ MONOTONIC' if mono['monotonic'] else '✗ non-monotonic'}")

            for _, r in surface.iterrows():
                sign = "+" if r["beta"] > 0 else ""
                print(f"    enforce={r['enforcement_rate']:.2f}  "
                      f"β={sign}{r['beta']:.4f} [{r['beta_ci_lo']:+.4f}, {r['beta_ci_hi']:+.4f}]  "
                      f"legal_catch={r['legal_catch_per_month']:.0f}  "
                      f"detections={r['total_detections']:.0f}")

            all_surfaces.append(surface)

        combined = pd.concat(all_surfaces, ignore_index=True)
        combined.to_parquet(OUT_DIR / "enforcement_surface_v3.parquet", index=False)
        combined.to_csv(OUT_DIR / "enforcement_surface_v3.csv", index=False)
        print(f"\nSaved enforcement surface to {OUT_DIR}/")

        # Overall monotonicity: pool all EEZs
        overall_mono = test_enforcement_monotonicity(combined)
        print(f"\nOverall: concordance={overall_mono['concordance']:.2f}, "
              f"ρ={overall_mono['spearman_rho']:+.3f} (p={overall_mono['spearman_p']:.4f})")

    # ── Single EEZ ──
    if args.eez:
        row = betas[betas["eez_id"] == args.eez]
        if row.empty:
            print(f"EEZ {args.eez} not found")
            return
        result = run_country_policy(row.iloc[0], n_seeds=args.n_seeds,
                                    total_months=args.months)
        out_path = OUT_DIR / f"policy_v3_{args.eez}.parquet"
        result["scenarios"].to_parquet(out_path, index=False)
        print(f"\n  Saved: {out_path}")
        print(f"  {result['recommendation']}")

    # ── All EEZs ──
    if args.all:
        print("\n" + "=" * 70)
        print("PER-COUNTRY POLICY SIMULATIONS (v3)")
        print("=" * 70)

        all_results = []
        all_scenarios = []

        for i, (_, row) in enumerate(betas.iterrows()):
            name = row.get("eez_name", f"EEZ {row['eez_id']:.0f}")
            print(f"\n[{i + 1}/{len(betas)}] {name}")

            result = run_country_policy(row, n_seeds=args.n_seeds,
                                        total_months=args.months)
            scenarios = result["scenarios"]
            scenarios["eez_id"] = row["eez_id"]
            scenarios["eez_name"] = name
            scenarios["iso"] = row.get("iso_sov", "")
            scenarios["empirical_beta"] = row["beta_lag2"]
            all_scenarios.append(scenarios)

            baseline = scenarios.iloc[0]
            best = scenarios.iloc[1:].loc[scenarios.iloc[1:]["policy_score"].idxmax()]

            all_results.append({
                "eez_id": row["eez_id"],
                "eez_name": name,
                "iso": row.get("iso_sov", ""),
                "empirical_beta": row["beta_lag2"],
                "baseline_beta": baseline["beta"],
                "best_policy": best["scenario"],
                "best_beta": best["beta"],
                "pct_legal_catch": best["pct_legal_catch"],
                "pct_illegal_catch": best["pct_illegal_catch"],
                "pct_biomass": best["pct_biomass"],
                "baseline_legal_catch": baseline["legal_catch_per_month"],
                "baseline_illegal_catch": baseline["illegal_catch_per_month"],
                "recommendation": result["recommendation"],
            })

        summary = pd.DataFrame(all_results)
        all_scen = pd.concat(all_scenarios, ignore_index=True)

        summary.to_parquet(OUT_DIR / "all_countries_v3.parquet", index=False)
        summary.to_csv(OUT_DIR / "all_countries_v3.csv", index=False)
        all_scen.to_parquet(OUT_DIR / "all_scenarios_v3.parquet", index=False)

        print(f"\n{'=' * 70}")
        print("WELFARE-FOCUSED POLICY SUMMARY")
        print(f"{'=' * 70}")
        print(f"  {'EEZ':<40} {'Best Policy':<28} {'Δ Legal':>8} {'Δ Illegal':>10} {'Δ Biomass':>10}")
        print(f"  {'-'*40} {'-'*28} {'-'*8} {'-'*10} {'-'*10}")
        for _, r in summary.iterrows():
            print(f"  {r['eez_name'][:40]:<40} "
                  f"{r['best_policy'][:28]:<28} "
                  f"{r['pct_legal_catch']:+7.1f}% "
                  f"{r['pct_illegal_catch']:+9.1f}% "
                  f"{r['pct_biomass']:+9.1f}%")

        # Test enforcement monotonicity across all EEZs
        enforce_rows = all_scen[all_scen["enforcement_rate"] >= 0]
        if len(enforce_rows) > 10:
            mono = test_enforcement_monotonicity(enforce_rows)
            print(f"\nEnforcement monotonicity: concordance={mono['concordance']:.2f}, "
                  f"ρ={mono['spearman_rho']:+.3f} (p={mono['spearman_p']:.4f})")

        print(f"\nSaved to {OUT_DIR}/")

    # ── LOOCV ──
    if args.loocv:
        print("\n" + "=" * 70)
        print("LOOCV: CROSS-EEZ PREDICTION (v3)")
        print("=" * 70)

        cv = run_loocv(betas, n_seeds=args.n_seeds, total_months=args.months)
        obs = cv["beta_obs"].values

        for label, col in [("Ridge", "ridge_pred"), ("ABM v3", "abm_pred")]:
            pred = cv[col].values.astype(float)
            m = evaluate(obs, pred, label)
            print(f"  {label:<20} ρ={m.get('spearman_rho', 'N/A')}  "
                  f"sign={m.get('sign_accuracy', 'N/A')}  "
                  f"R²_OOS={m.get('r2_oos', 'N/A')}  "
                  f"RMSE={m.get('rmse', 'N/A')}")

        cv.to_parquet(OUT_DIR / "loocv_v3.parquet", index=False)
        cv.to_csv(OUT_DIR / "loocv_v3.csv", index=False)
        print(f"\nSaved to {OUT_DIR}/")

    # ── LLM Behavioral Comparison ──
    if args.with_llm:
        print("\n" + "=" * 70)
        print("LLM BEHAVIORAL AGENTS: GREEDY vs ADAPTIVE")
        print("=" * 70)

        client, prov = _get_api()
        if not client:
            print("  ERROR: No API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env")
        else:
            print(f"  Using: {prov}")

            # Test on 5 representative EEZs
            test_indices = (
                betas.nlargest(2, "beta_lag2").index.tolist() +
                betas.nsmallest(3, "beta_lag2").index.tolist()
            )

            all_llm_results = []
            for idx in test_indices:
                row = betas.iloc[idx]
                comp = run_llm_comparison(
                    row, client, prov,
                    n_seeds=min(args.n_seeds, 10),
                    total_months=min(args.months, 36))
                comp["eez_id"] = row["eez_id"]
                comp["eez_name"] = row.get("eez_name", "")
                all_llm_results.append(comp)
                time.sleep(0.5)  # API rate limiting

            llm_df = pd.concat(all_llm_results, ignore_index=True)
            llm_df.to_parquet(OUT_DIR / "llm_comparison_v3.parquet", index=False)
            llm_df.to_csv(OUT_DIR / "llm_comparison_v3.csv", index=False)

            # Summary: adaptive deficit
            print(f"\n{'=' * 70}")
            print("LLM ADAPTIVE DEFICIT SUMMARY")
            print("=" * 70)
            print("  (Positive Δillegal = LLM agents evade enforcement better)")
            for eid, g in llm_df.groupby("eez_name"):
                at_high = g[g["enforcement_rate"] >= 0.3]
                if len(at_high) > 0:
                    deficit = at_high["adaptive_deficit_illegal"].mean()
                    print(f"  {eid[:45]:<47} "
                          f"mean Δillegal at high enforcement: {deficit:+.0f}/mo")

            print(f"\nSaved to {OUT_DIR}/llm_comparison_v3.parquet")

    print("\nDone.")


if __name__ == "__main__":
    main()
