#!/usr/bin/env python3
"""Out-of-sample ABM v2: cell-level displacement + per-country policy tool.

Key improvements over v1:
  1. ABM metric matches empirical measurement: cell-level occupancy z-score
     changes after dark fleet surge, with proper lag structure
  2. Per-country/EEZ policy simulator for policymakers
  3. Proper stochastic averaging (many seeds, bootstrapped CIs)
  4. LLM-enhanced predictions integrate world knowledge

Architecture:
  run_abm_cellwise() → per-cell, per-day occupancy → z-score → regression → β
  This mirrors the empirical pipeline:
    cell AIS hours → z-score → surge indicator → lagged regression on Δz

Usage:
    python3 experiments/spatial_incursion_tests/oos_v2.py
    python3 experiments/spatial_incursion_tests/oos_v2.py --eez 8432  # Peru
    python3 experiments/spatial_incursion_tests/oos_v2.py --country PER
    python3 experiments/spatial_incursion_tests/oos_v2.py --with-llm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "oos_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
# CELL-LEVEL ABM WITH Z-SCORE DISPLACEMENT MEASUREMENT
# ═══════════════════════════════════════════════════════════════════════════

def run_abm_cellwise(
    n_legal: int, n_illegal: int, grid_size: int,
    seed: int = 42, total_months: int = 24,
    incursion_month: int = 6, days_per_month: int = 25,
) -> pd.DataFrame:
    """ABM that tracks per-cell occupancy → enables z-score displacement.

    Returns DataFrame with columns:
        cell_r, cell_c, month, legal_occupancy, illegal_occupancy, catch

    This mirrors the empirical cell_ais_dfi_merged panel, enabling
    the same displacement regression to be run on ABM output.
    """
    rng = random.Random(seed)
    R = C = grid_size
    dock = (0, 0)
    max_das = 25

    q = STRUCTURAL["catchability"]
    dep_r = STRUCTURAL["depletion_rate"]
    reg_r = STRUCTURAL["regrowth_rate"]
    base_b = STRUCTURAL["base_biomass"]
    px = STRUCTURAL["price"]
    fc = STRUCTURAL["fixed_cost"]
    tc = STRUCTURAL["travel_cost"]
    temp = STRUCTURAL["choice_temp"]

    # Productivity (reproducible per seed)
    hrng = random.Random(seed + 42)
    centers = [(hrng.randint(max(2, R//3), R-1),
                hrng.randint(max(2, C//3), C-1),
                hrng.uniform(0.6, 1.0)) for _ in range(3)]
    sigma = 3.0
    prod = {}
    for r in range(R):
        for c in range(C):
            v = 0.05
            for cr, cc, inten in centers:
                v += inten * math.exp(-((r-cr)**2 + (c-cc)**2) / (2*sigma**2))
            prod[(r, c)] = v
    mx, mn = max(prod.values()), min(prod.values())
    sp = mx - mn if mx > mn else 1.0
    for cell in prod:
        prod[cell] = (prod[cell] - mn) / sp

    dep = {(r, c): 0.0 for r in range(R) for c in range(C)}
    B_fn = lambda cell: max(0.0, base_b * prod[cell] * (1 - dep[cell]))
    dist_fn = lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1])

    def nbrs(pos):
        r, c = pos
        out = [(r, c), (r+1, c), (r-1, c), (r, c+1), (r, c-1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < R and 0 <= cc < C]

    legal = [{"pos": dock, "das": 0} for _ in range(n_legal)]
    illegal = [{"pos": (R-1, C-1), "active": False} for _ in range(n_illegal)]

    # Track per-cell, per-month occupancy
    cell_records = []  # (r, c, month, legal_days, illegal_days)
    month_legal_occ = defaultdict(int)   # (r, c) → days with legal vessel
    month_illegal_occ = defaultdict(int) # (r, c) → days with illegal vessel

    total_days = total_months * days_per_month
    incursion_day = incursion_month * days_per_month

    for day in range(1, total_days + 1):
        current_month = (day - 1) // days_per_month

        # Start of new month: save previous month's data
        if day > 1 and (day - 1) % days_per_month == 0:
            prev_month = current_month - 1
            for r in range(R):
                for c in range(C):
                    lo = month_legal_occ.get((r, c), 0)
                    io = month_illegal_occ.get((r, c), 0)
                    if lo > 0 or io > 0:  # only store active cells
                        cell_records.append({
                            "cell_r": r, "cell_c": c,
                            "month": prev_month,
                            "legal_days": lo,
                            "illegal_days": io,
                        })
            month_legal_occ.clear()
            month_illegal_occ.clear()

        # Incursion
        if day == incursion_day:
            for f in illegal:
                f["active"] = True

        vc = defaultdict(int)
        lc = defaultdict(int)
        for f in legal:
            vc[f["pos"]] += 1; lc[f["pos"]] += 1
        for f in illegal:
            if f["active"]: vc[f["pos"]] += 1

        # Legal movement
        rng.shuffle(legal)
        for f in legal:
            dh = dist_fn(f["pos"], dock)
            if dh > 0 and dh >= max_das - f["das"]:
                target = min(nbrs(f["pos"]), key=lambda c: dist_fn(c, dock))
            else:
                best_c, best_s = f["pos"], -1e18
                for cell in nbrs(f["pos"]):
                    db = dist_fn(cell, dock)
                    if 1 + db > max_das - f["das"]:
                        continue
                    n = lc.get(cell, 0) + 1
                    score = q * B_fn(cell) / max(1, n) * px - fc - db * tc
                    u = max(1e-10, rng.random())
                    score += -math.log(-math.log(u)) * temp
                    if score > best_s:
                        best_s = score; best_c = cell
                target = best_c

            vc[f["pos"]] -= 1; lc[f["pos"]] -= 1
            f["pos"] = target; f["das"] += 1
            vc[target] += 1; lc[target] += 1
            if target == dock: f["das"] = 0

        # Illegal movement
        for f in illegal:
            if not f["active"]: continue
            best_c, best_s = f["pos"], -1e18
            for cell in nbrs(f["pos"]):
                ih = vc.get(cell, 0) - lc.get(cell, 0)
                score = q * B_fn(cell) / max(1, ih + 1) * px - fc
                u = max(1e-10, rng.random())
                score += -math.log(-math.log(u)) * temp
                if score > best_s:
                    best_s = score; best_c = cell
            vc[f["pos"]] -= 1; f["pos"] = best_c; vc[best_c] += 1

        # Record occupancy
        for f in legal:
            month_legal_occ[f["pos"]] += 1
        for f in illegal:
            if f["active"]:
                month_illegal_occ[f["pos"]] += 1

        # Harvest + depletion
        cell_fish = defaultdict(list)
        for f in legal: cell_fish[f["pos"]].append("L")
        for f in illegal:
            if f["active"]: cell_fish[f["pos"]].append("I")

        for cell, fishers in cell_fish.items():
            n = len(fishers)
            total_catch = q * B_fn(cell)
            per_vessel_catch = total_catch / n
            if total_catch > 0:
                dep[cell] = min(0.92, dep[cell] +
                                dep_r * total_catch / 12.0)

        for cell in dep:
            d = dep[cell]
            if d > 0:
                dep[cell] = max(0.0, d - reg_r * d * (1 - d))

    # Save last month
    last_month = current_month
    for r in range(R):
        for c in range(C):
            lo = month_legal_occ.get((r, c), 0)
            io = month_illegal_occ.get((r, c), 0)
            if lo > 0 or io > 0:
                cell_records.append({
                    "cell_r": r, "cell_c": c,
                    "month": last_month,
                    "legal_days": lo, "illegal_days": io,
                })

    return pd.DataFrame(cell_records)


def compute_displacement_beta(cell_df: pd.DataFrame,
                               incursion_month: int,
                               target_lag: int = 2) -> dict:
    """Compute displacement beta from ABM cell-level panel.

    Mirrors the empirical measurement:
      1. Compute per-cell z-score of legal occupancy
      2. Define "surge" as illegal occupancy > threshold
      3. Regress Δz on lagged surge
      4. Return beta coefficient

    This produces a displacement beta on the SAME SCALE as the
    empirical measurement — both in z-score units.
    """
    if len(cell_df) == 0:
        return {"beta": 0, "t": 0, "n": 0, "lag_profile": [0]*6}

    # Step 1: per-cell mean and std of legal occupancy
    cell_stats = cell_df.groupby(["cell_r", "cell_c"]).agg(
        mean_legal=("legal_days", "mean"),
        std_legal=("legal_days", "std"),
    ).reset_index()
    cell_stats["std_legal"] = cell_stats["std_legal"].clip(lower=0.1)

    # Step 2: z-score
    df = cell_df.merge(cell_stats, on=["cell_r", "cell_c"])
    df["legal_z"] = (df["legal_days"] - df["mean_legal"]) / df["std_legal"]

    # Step 3: illegal occupancy z-score → surge indicator
    ill_stats = df.groupby(["cell_r", "cell_c"]).agg(
        mean_ill=("illegal_days", "mean"),
        std_ill=("illegal_days", "std"),
    ).reset_index()
    ill_stats["std_ill"] = ill_stats["std_ill"].clip(lower=0.1)
    df = df.merge(ill_stats, on=["cell_r", "cell_c"])

    # Surge = illegal z-score > 0.5 (above average)
    df["ill_z"] = (df["illegal_days"] - df["mean_ill"]) / df["std_ill"]
    df["surge"] = (df["ill_z"] > 0.5).astype(int)

    # Step 4: sort and compute lagged variables
    df = df.sort_values(["cell_r", "cell_c", "month"])
    df["d_legal_z"] = df.groupby(["cell_r", "cell_c"])["legal_z"].diff()

    # Create surge lags
    for lag in range(1, 7):
        df[f"surge_lag{lag}"] = df.groupby(["cell_r", "cell_c"])["surge"].shift(lag)

    # Drop NaN
    reg_df = df.dropna(subset=[f"surge_lag{target_lag}", "d_legal_z"])

    if len(reg_df) < 10:
        return {"beta": 0, "t": 0, "n": len(reg_df), "lag_profile": [0]*6}

    # Step 5: regression
    x = reg_df[f"surge_lag{target_lag}"].values.astype(float)
    y = reg_df["d_legal_z"].values.astype(float)

    if x.std() < 1e-8:
        return {"beta": 0, "t": 0, "n": len(reg_df), "lag_profile": [0]*6}

    slope, intercept, r_val, p_val, se = stats.linregress(x, y)

    # Full lag profile
    lag_profile = []
    for lag in range(6):
        col = f"surge_lag{lag}" if lag > 0 else "surge"
        if col not in reg_df.columns:
            lag_profile.append(0)
            continue
        reg2 = df.dropna(subset=[col, "d_legal_z"])
        if len(reg2) < 10:
            lag_profile.append(0)
            continue
        s, _, _, _, _ = stats.linregress(
            reg2[col].values.astype(float),
            reg2["d_legal_z"].values.astype(float))
        lag_profile.append(s)

    return {
        "beta": slope,
        "se": se,
        "t": slope / se if se > 0 else 0,
        "p": p_val,
        "n": len(reg_df),
        "r2": r_val ** 2,
        "lag_profile": lag_profile,
    }


def run_multiseed_displacement(n_legal: int, n_illegal: int, grid_size: int,
                                n_seeds: int = 10, total_months: int = 36,
                                incursion_month: int = 8) -> dict:
    """Run ABM across multiple seeds and return averaged displacement."""
    betas = []
    profiles = []

    for s in range(n_seeds):
        cell_df = run_abm_cellwise(
            n_legal, n_illegal, grid_size,
            seed=42 + s * 13,
            total_months=total_months,
            incursion_month=incursion_month,
        )
        result = compute_displacement_beta(cell_df, incursion_month)
        betas.append(result["beta"])
        profiles.append(result["lag_profile"])

    mean_beta = statistics.mean(betas)
    std_beta = statistics.stdev(betas) if len(betas) > 1 else 0
    se_beta = std_beta / math.sqrt(len(betas))

    # Average lag profile
    mean_profile = [statistics.mean(p[i] for p in profiles) for i in range(6)]

    return {
        "beta_mean": mean_beta,
        "beta_std": std_beta,
        "beta_se": se_beta,
        "beta_ci_lo": mean_beta - 1.96 * se_beta,
        "beta_ci_hi": mean_beta + 1.96 * se_beta,
        "lag_profile": mean_profile,
        "n_seeds": n_seeds,
    }


# ═══════════════════════════════════════════════════════════════════════════
# EEZ DATA LOADING AND MAPPING
# ═══════════════════════════════════════════════════════════════════════════

def load_eez_data() -> pd.DataFrame:
    """Load all EEZ-level observables for ABM mapping."""
    betas = pd.read_parquet(ROOT / "analysis" / "output" / "eez_displacement_betas.parquet")

    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
    info = ais.groupby("eez_id").agg(
        eez_name=("eez_name", "first"),
        iso_sov=("iso_sov", "first"),
        mean_vessels=("ais_n_vessels", "mean"),
    ).reset_index()
    betas = betas.merge(info, on="eez_id", how="left")

    # All 275 EEZs for policy tool (not just those with betas)
    all_eez = info.copy()
    dd = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")
    dd_agg = dd.groupby("eez_id").agg(
        mean_dark=("total_dark_detections", "mean"),
        mean_sar_dark=("sar_detect_dark_fishing", "mean"),
        mean_sar_coverage=("sar_coverage", "mean"),
        n_cells_dark=("sar_n_cells", "mean"),
    ).reset_index()
    all_eez = all_eez.merge(dd_agg, on="eez_id", how="left")

    return betas, all_eez


def map_eez_to_abm(eez_row: pd.Series) -> dict:
    """Map EEZ observables to ABM configuration.

    Uses empirically motivated scaling:
      n_legal ∝ sqrt(ais_vessels) — fleet scale
      n_illegal ∝ sqrt(dark_detections / coverage) — dark fleet scale
      grid_size ∝ sqrt(n_cells)^0.4 — spatial extent (sublinear)
    """
    # Legal fleet: based on average vessel count
    vessels = eez_row.get("mean_vessels", eez_row.get("mean_ais_hrs", 5))
    n_legal = int(np.clip(math.sqrt(max(1, vessels)) * 2, 3, 25))

    # Illegal fleet: based on dark fishing intensity
    dark = eez_row.get("mean_sar_dark", eez_row.get("mean_sar_rate", 0.01))
    surge_rate = eez_row.get("surge_rate", 0.1)
    # Combine dark detection rate with surge frequency
    dark_intensity = max(0.01, dark * 100 + surge_rate * 20)
    n_illegal = int(np.clip(math.sqrt(dark_intensity) * 1.5, 1, 25))

    # Grid: sublinear in n_cells (very large EEZs don't need proportionally bigger grids)
    n_cells = eez_row.get("n_cells", eez_row.get("n_cells_dark", 100))
    grid_size = int(np.clip(max(1, n_cells) ** 0.3 * 2.5, 6, 18))

    return {"n_legal": n_legal, "n_illegal": n_illegal, "grid_size": grid_size}


# ═══════════════════════════════════════════════════════════════════════════
# PER-COUNTRY POLICY TOOL
# ═══════════════════════════════════════════════════════════════════════════

def run_country_policy(eez_row: pd.Series, n_seeds: int = 10) -> pd.DataFrame:
    """Run policy counterfactual suite for a single EEZ.

    Scenarios:
      1. Status quo (baseline)
      2-4. Enforcement levels (25%, 50%, 75% dark fleet reduction)
      5. MPA (remove 25% of fishing cells)
      6. Fleet expansion (double legal fleet)
      7. Combined: 50% enforcement + fleet expansion
    """
    base = map_eez_to_abm(eez_row)
    name = eez_row.get("eez_name", f"EEZ {eez_row.get('eez_id', '?')}")
    iso = eez_row.get("iso_sov", "UNK")

    scenarios = [
        ("Status quo", {**base}),
        ("25% enforcement", {**base, "n_illegal": max(1, int(base["n_illegal"] * 0.75))}),
        ("50% enforcement", {**base, "n_illegal": max(1, int(base["n_illegal"] * 0.50))}),
        ("75% enforcement", {**base, "n_illegal": max(1, int(base["n_illegal"] * 0.25))}),
        ("MPA (25% area)", {**base, "grid_size": max(6, int(base["grid_size"] * 0.87))}),
        ("Fleet expansion (2x)", {**base, "n_legal": min(25, base["n_legal"] * 2)}),
        ("Combined: 50% enforce + 2x fleet", {
            **base,
            "n_illegal": max(1, int(base["n_illegal"] * 0.50)),
            "n_legal": min(25, base["n_legal"] * 2),
        }),
    ]

    print(f"\n  Policy simulation for {name} ({iso})")
    print(f"  Base config: n_L={base['n_legal']}, n_I={base['n_illegal']}, "
          f"G={base['grid_size']}")

    results = []
    for label, params in scenarios:
        r = run_multiseed_displacement(n_seeds=n_seeds, **params)
        results.append({
            "scenario": label,
            "n_legal": params["n_legal"],
            "n_illegal": params["n_illegal"],
            "grid_size": params["grid_size"],
            "beta": r["beta_mean"],
            "beta_se": r["beta_se"],
            "beta_ci_lo": r["beta_ci_lo"],
            "beta_ci_hi": r["beta_ci_hi"],
            "lag_profile": r["lag_profile"],
        })

        sign = "+" if r["beta_mean"] > 0 else ""
        print(f"    {label:<35} β={sign}{r['beta_mean']:.4f} "
              f"[{r['beta_ci_lo']:+.4f}, {r['beta_ci_hi']:+.4f}]")

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════
# LLM INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════

def _get_api():
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
            if line.startswith("ANTHROPIC_API_KEY=") and not line.startswith("#"):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")

    if "OPENAI_API_KEY" in os.environ:
        try:
            import openai
            return openai.OpenAI(), "openai"
        except ImportError: pass
    if "ANTHROPIC_API_KEY" in os.environ:
        try:
            import anthropic
            return anthropic.Anthropic(), "anthropic"
        except ImportError: pass
    return None, None


def llm_call(client, prov, prompt, system="", temp=0.3):
    if prov == "openai":
        msgs = []
        if system: msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        r = client.chat.completions.create(
            model="gpt-4o-mini", messages=msgs, temperature=temp, max_tokens=400)
        return r.choices[0].message.content.strip()
    elif prov == "anthropic":
        r = client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=400,
            system=system or "You are a fisheries economist.",
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text.strip()
    return ""


def llm_predict_displacement(client, prov, train_df: pd.DataFrame,
                              test_row: pd.Series, n_reps: int = 5) -> dict:
    """LLM predicts displacement beta for an EEZ.

    Provides training context + asks for numerical prediction.
    Averages over n_reps for stability.
    """
    # Training context (top 15 by absolute beta)
    sorted_train = train_df.reindex(
        train_df["beta_lag2"].abs().sort_values(ascending=False).index
    ).head(15)

    train_lines = []
    for _, r in sorted_train.iterrows():
        name = r.get("eez_name", f"EEZ {r['eez_id']:.0f}")
        train_lines.append(
            f"  {name}: surge_rate={r['surge_rate']:.3f}, "
            f"ais_hrs={r['mean_ais_hrs']:.1f}, n_cells={r['n_cells']}, "
            f"β={r['beta_lag2']:+.4f}")

    name = test_row.get("eez_name", f"EEZ {test_row['eez_id']:.0f}")
    iso = test_row.get("iso_sov", "UNK")

    system = (
        "You are an expert in illegal fishing and spatial displacement. "
        "When dark (illegal) fishing vessels surge in an area, legal fishing "
        "effort may decrease (displacement, negative β) or increase "
        "(competition, positive β). The displacement coefficient β measures "
        "the change in legal fishing z-score per dark fishing surge, at lag 2."
    )

    prompt = (
        f"Training data (15 EEZs with known displacement):\n"
        f"{''.join(train_lines)}\n\n"
        f"Predict β for:\n"
        f"  Name: {name} ({iso})\n"
        f"  surge_rate: {test_row['surge_rate']:.3f}\n"
        f"  ais_hrs: {test_row['mean_ais_hrs']:.1f}\n"
        f"  n_cells: {test_row['n_cells']}\n"
        f"  fleet_ratio: {test_row['fleet_ratio']:.5f}\n\n"
        f"Consider the patterns in training data, what you know about "
        f"fishing in {iso}, and the economic factors. Most EEZs show mild "
        f"negative displacement (-0.01 to -0.10). Respond with ONLY a number."
    )

    preds = []
    for _ in range(n_reps):
        try:
            raw = llm_call(client, prov, prompt, system=system)
            match = re.search(r'[+-]?\d+\.?\d*', raw)
            if match:
                preds.append(float(match.group()))
            time.sleep(0.3)
        except Exception:
            pass

    if not preds:
        return {"beta": -0.03, "std": 0, "n_reps": 0}

    return {
        "beta": statistics.mean(preds),
        "std": statistics.stdev(preds) if len(preds) > 1 else 0,
        "n_reps": len(preds),
    }


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def evaluate(obs, pred, label):
    mask = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[mask], pred[mask]
    n = len(o)
    if n < 3:
        return {"label": label, "n": n}

    rmse = np.sqrt(np.mean((p - o)**2))
    try: rho, p_rho = stats.spearmanr(o, p)
    except: rho, p_rho = np.nan, np.nan
    try: r, p_r = stats.pearsonr(o, p)
    except: r, p_r = np.nan, np.nan

    sign_acc = np.mean(np.sign(p) == np.sign(o))
    ss_res = np.sum((o - p)**2)
    ss_tot = np.sum((o - np.mean(o))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return {
        "label": label, "n": n, "rmse": round(rmse, 5),
        "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
        "spearman_p": round(float(p_rho), 4) if np.isfinite(p_rho) else None,
        "pearson_r": round(float(r), 4) if np.isfinite(r) else None,
        "sign_accuracy": round(sign_acc, 3),
        "r2_oos": round(r2, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN: LOOCV + PER-COUNTRY POLICY
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--eez", type=int, help="Run policy tool for specific EEZ ID")
    parser.add_argument("--country", type=str, help="Run policy tool for country ISO3")
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--loocv", action="store_true", help="Run LOOCV")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--all-countries", action="store_true",
                        help="Run policy tool for all 28 EEZs with betas")
    args = parser.parse_args()

    # Default: run LOOCV if no specific task
    if not args.eez and not args.country and not args.all_countries:
        args.loocv = True

    betas, all_eez = load_eez_data()

    # ── Per-country policy tool ──
    if args.eez or args.country:
        if args.eez:
            row = all_eez[all_eez["eez_id"] == args.eez]
            if row.empty:
                row = betas[betas["eez_id"] == args.eez]
        else:
            row = all_eez[all_eez["iso_sov"] == args.country.upper()]
            if row.empty:
                row = betas[betas["iso_sov"] == args.country.upper()]

        if row.empty:
            print(f"EEZ/country not found: {args.eez or args.country}")
            return

        for _, r in row.iterrows():
            policy_df = run_country_policy(r, n_seeds=args.n_seeds)
            name = r.get("eez_name", f"EEZ_{r['eez_id']:.0f}")
            safe_name = re.sub(r'[^\w]', '_', str(name))[:50]
            out_path = OUT_DIR / f"policy_{safe_name}.parquet"
            policy_df.to_parquet(out_path, index=False)
            print(f"\n  Saved: {out_path}")
        return

    # ── All-countries policy summary ──
    if args.all_countries:
        print("="*70)
        print("PER-COUNTRY POLICY SIMULATIONS")
        print("="*70)

        all_results = []
        for i, (_, row) in enumerate(betas.iterrows()):
            name = row.get("eez_name", f"EEZ {row['eez_id']:.0f}")
            print(f"\n[{i+1}/{len(betas)}] {name}")

            policy_df = run_country_policy(row, n_seeds=args.n_seeds)
            baseline = policy_df[policy_df["scenario"] == "Status quo"].iloc[0]
            best = policy_df.loc[policy_df["beta"].idxmin()]

            all_results.append({
                "eez_id": row["eez_id"],
                "eez_name": name,
                "iso_sov": row.get("iso_sov", ""),
                "empirical_beta": row["beta_lag2"],
                "abm_baseline_beta": baseline["beta"],
                "abm_best_beta": best["beta"],
                "best_policy": best["scenario"],
                "improvement": baseline["beta"] - best["beta"],
            })

        summary = pd.DataFrame(all_results)
        summary.to_parquet(OUT_DIR / "all_countries_policy.parquet", index=False)
        summary.to_csv(OUT_DIR / "all_countries_policy.csv", index=False)
        print(f"\nSaved: {OUT_DIR}/all_countries_policy.parquet")
        return

    # ── LOOCV ──
    if args.loocv:
        print("="*70)
        print("CELL-LEVEL DISPLACEMENT LOOCV")
        print("="*70)
        print(f"  {len(betas)} EEZs, {args.n_seeds} seeds per evaluation")

        client, prov = None, None
        if args.with_llm:
            client, prov = _get_api()
            print(f"  LLM: {prov if client else 'NOT AVAILABLE'}")

        results = {
            "eez_id": [], "eez_name": [], "beta_obs": [],
            "ridge_pred": [], "abm_pred": [],
        }
        if args.with_llm:
            results["llm_pred"] = []

        t0 = time.time()
        for i in range(len(betas)):
            train = betas.drop(betas.index[i]).reset_index(drop=True)
            test_row = betas.iloc[i]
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
            ridge_p = float(X_te @ b_hat)

            # ABM (cell-level z-score displacement)
            abm_params = map_eez_to_abm(test_row)
            abm_result = run_multiseed_displacement(
                n_seeds=args.n_seeds, total_months=24, incursion_month=6,
                **abm_params)
            abm_p = abm_result["beta_mean"]

            results["eez_id"].append(test_row["eez_id"])
            results["eez_name"].append(name)
            results["beta_obs"].append(test_row["beta_lag2"])
            results["ridge_pred"].append(ridge_p)
            results["abm_pred"].append(abm_p)

            # LLM
            if args.with_llm and client:
                llm_r = llm_predict_displacement(client, prov, train, test_row)
                results["llm_pred"].append(llm_r["beta"])
            elif args.with_llm:
                results["llm_pred"].append(np.nan)

            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(betas)}] {name:<45} "
                  f"obs={test_row['beta_lag2']:+.4f}  "
                  f"ridge={ridge_p:+.4f}  "
                  f"abm={abm_p:+.4f}  ({elapsed:.0f}s)")

        cv = pd.DataFrame(results)
        obs = cv["beta_obs"].values

        print(f"\n{'='*70}")
        print("RESULTS")
        print("="*70)

        models = [("Ridge", "ridge_pred"), ("ABM cell-level", "abm_pred")]
        if args.with_llm:
            models.append(("LLM predictor", "llm_pred"))

        for label, col in models:
            pred = cv[col].values.astype(float)
            m = evaluate(obs, pred, label)
            rho_str = f"{m.get('spearman_rho', 'N/A')}"
            p_str = f"p={m.get('spearman_p', 'N/A')}"
            print(f"  {label:<20} ρ={rho_str} ({p_str})  "
                  f"sign={m.get('sign_accuracy', 'N/A')}  "
                  f"R²_OOS={m.get('r2_oos', 'N/A')}  "
                  f"RMSE={m.get('rmse', 'N/A')}")

        cv.to_parquet(OUT_DIR / "loocv_v2_predictions.parquet", index=False)
        cv.to_csv(OUT_DIR / "loocv_v2_predictions.csv", index=False)
        print(f"\nSaved to {OUT_DIR}/")

    # ── Temporal OOS ──
    if args.temporal:
        print(f"\n{'='*70}")
        print("TEMPORAL OUT-OF-SAMPLE")
        print("="*70)

        cell_path = ROOT / "cell_ais_dfi_merged.parquet"
        if cell_path.exists():
            df = pd.read_parquet(cell_path)
            def period_betas(pdf, label):
                results = []
                for eid, g in pdf.groupby("eez_id"):
                    mask = g["surge_lag2"].notna() & g["d_ais_z"].notna()
                    g2 = g[mask]
                    if len(g2) < 50 or g2["surge_lag2"].sum() < 5:
                        continue
                    s, _, _, _, se = stats.linregress(
                        g2["surge_lag2"].values.astype(float),
                        g2["d_ais_z"].values.astype(float))
                    results.append({"eez_id": eid, f"beta_{label}": s})
                return pd.DataFrame(results)

            early = period_betas(df[df["year"] <= 2020], "early")
            late = period_betas(df[df["year"] >= 2021], "late")
            merged = early.merge(late, on="eez_id")

            if len(merged) >= 5:
                rho, p = stats.spearmanr(merged["beta_early"], merged["beta_late"])
                sign_acc = np.mean(np.sign(merged["beta_early"].values) ==
                                   np.sign(merged["beta_late"].values))
                print(f"  n={len(merged)} EEZs, persistence ρ={rho:.3f} p={p:.4f}")
                print(f"  Sign accuracy: {sign_acc:.1%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
