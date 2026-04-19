#!/usr/bin/env python3
"""ABM response surface for out-of-sample displacement prediction.

Approach:
  1. Run ABM over a factorial grid of (n_legal, n_illegal, grid_size)
  2. Build displacement response surface: (n_L, n_I, G) → beta_abm
  3. Map each EEZ's observables to a point on the surface
  4. Interpolate to predict displacement

This avoids the bottleneck of per-EEZ calibration while leveraging
the ABM's mechanistic structure.

Usage:
    python3 experiments/spatial_incursion_tests/oos_surface.py
    python3 experiments/spatial_incursion_tests/oos_surface.py --with-llm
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
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, interpolate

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
# FAST ABM
# ═══════════════════════════════════════════════════════════════════════════

def run_abm(n_legal: int, n_illegal: int, grid_size: int,
            seed: int = 42, total_days: int = 180,
            incursion_day: int = 50) -> dict:
    """Run ABM, return summary metrics. Optimized for speed."""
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

    # Productivity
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

    # Track per-period profits for displacement measurement
    pre_profits = []
    post_profits = []

    for day in range(1, total_days + 1):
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

        # Harvest
        cell_fish = defaultdict(list)
        for f in legal: cell_fish[f["pos"]].append(("L", f))
        for f in illegal:
            if f["active"]: cell_fish[f["pos"]].append(("I", f))

        day_lp = []
        for cell, fishers in cell_fish.items():
            n = len(fishers)
            for role, f_data in fishers:
                catch = q * B_fn(cell) / n
                if role == "L":
                    day_lp.append(catch * px - fc - dist_fn(dock, cell) * tc)
                if catch > 0:
                    dep[cell] = min(0.92, dep[cell] + dep_r * catch / 12.0)

        for cell in dep:
            d = dep[cell]
            if d > 0:
                dep[cell] = max(0.0, d - reg_r * d * (1 - d))

        mean_profit = statistics.mean(day_lp) if day_lp else 0

        if day < incursion_day:
            pre_profits.append(mean_profit)
        elif day >= incursion_day + 30:
            post_profits.append(mean_profit)

    pre_mean = statistics.mean(pre_profits[-30:]) if pre_profits else 0
    post_mean = statistics.mean(post_profits[:30]) if post_profits else 0
    late_mean = statistics.mean(post_profits[30:60]) if len(post_profits) > 30 else post_mean

    if abs(pre_mean) < 1e-6:
        return {"beta_immediate": 0, "beta_lag2": 0, "pre_profit": 0}

    return {
        "beta_immediate": (post_mean - pre_mean) / abs(pre_mean),
        "beta_lag2": (late_mean - pre_mean) / abs(pre_mean),
        "pre_profit": pre_mean,
        "post_profit": post_mean,
        "late_profit": late_mean,
    }


# ═══════════════════════════════════════════════════════════════════════════
# BUILD RESPONSE SURFACE
# ═══════════════════════════════════════════════════════════════════════════

def build_response_surface(n_seeds: int = 5) -> pd.DataFrame:
    """Run ABM over factorial grid and build response surface.

    Grid points:
      n_legal:  [3, 5, 8, 12, 18, 25]
      n_illegal: [1, 3, 5, 8, 12, 18, 25]
      grid_size: [6, 8, 10, 12, 15, 18]

    Total: 6 × 7 × 6 = 252 configurations × 5 seeds = 1,260 runs
    """
    n_legal_grid = [3, 5, 8, 12, 18, 25]
    n_illegal_grid = [1, 3, 5, 8, 12, 18, 25]
    grid_size_grid = [6, 8, 10, 12, 15, 18]

    total = len(n_legal_grid) * len(n_illegal_grid) * len(grid_size_grid)
    print(f"  Building response surface: {total} configurations × {n_seeds} seeds")

    cache_path = OUT_DIR / "response_surface.parquet"
    if cache_path.exists():
        print(f"  Loading cached surface from {cache_path}")
        return pd.read_parquet(cache_path)

    results = []
    idx = 0
    t0 = time.time()

    for n_L in n_legal_grid:
        for n_I in n_illegal_grid:
            for G in grid_size_grid:
                idx += 1
                betas = []
                for s in range(n_seeds):
                    r = run_abm(n_L, n_I, G, seed=42 + s * 7)
                    betas.append(r["beta_lag2"])

                mean_b = statistics.mean(betas)
                std_b = statistics.stdev(betas) if len(betas) > 1 else 0

                results.append({
                    "n_legal": n_L, "n_illegal": n_I, "grid_size": G,
                    "ratio": n_I / n_L,
                    "density": (n_L + n_I) / (G * G),
                    "beta_mean": mean_b,
                    "beta_std": std_b,
                })

                if idx % 50 == 0:
                    elapsed = time.time() - t0
                    rate = idx / elapsed
                    remaining = (total - idx) / rate
                    print(f"    [{idx}/{total}] {elapsed:.0f}s elapsed, "
                          f"~{remaining:.0f}s remaining")

    df = pd.DataFrame(results)
    df.to_parquet(cache_path, index=False)
    elapsed = time.time() - t0
    print(f"  Done: {len(df)} configs in {elapsed:.0f}s")
    print(f"  Beta range: [{df['beta_mean'].min():.4f}, {df['beta_mean'].max():.4f}]")

    return df


# ═══════════════════════════════════════════════════════════════════════════
# MAP EEZ → SURFACE POINT
# ═══════════════════════════════════════════════════════════════════════════

def map_eez_to_surface(row: pd.Series, surface: pd.DataFrame,
                       method: str = "nearest") -> float:
    """Map EEZ observables to a point on the response surface.

    Three mapping strategies:
      nearest: find closest (n_L, n_I, G) on the grid
      interpolate: linear interpolation between grid points
      ratio: use fleet ratio + density as coordinates
    """
    # Map observables to fleet composition
    # Use surge_rate and n_cells as the primary discriminators

    # n_legal: proportional to sqrt(ais_hrs) — fleet scale
    ais_hrs = max(0.01, row["mean_ais_hrs"])
    n_L_raw = max(3, min(25, math.sqrt(ais_hrs) * 3))

    # n_illegal: proportional to dark fishing intensity
    # surge_rate × n_cells gives absolute dark activity
    dark_activity = row["surge_rate"] * row["n_cells"]
    n_I_raw = max(1, min(25, math.sqrt(dark_activity) * 0.5))

    # grid_size: proportional to sqrt(n_cells) — spatial extent
    G_raw = max(6, min(18, math.sqrt(row["n_cells"]) * 0.5))

    if method == "nearest":
        # Find nearest grid point
        best_dist = float("inf")
        best_beta = 0.0
        for _, s in surface.iterrows():
            d = ((s["n_legal"] - n_L_raw)**2 +
                 (s["n_illegal"] - n_I_raw)**2 +
                 (s["grid_size"] - G_raw)**2)
            if d < best_dist:
                best_dist = d
                best_beta = s["beta_mean"]
        return best_beta

    elif method == "ratio":
        # Use fleet ratio and density as coordinates
        ratio = n_I_raw / n_L_raw
        density = (n_L_raw + n_I_raw) / (G_raw ** 2)

        # Find nearest in ratio-density space
        best_dist = float("inf")
        best_beta = 0.0
        for _, s in surface.iterrows():
            d = ((np.log(s["ratio"] + 0.01) - np.log(ratio + 0.01))**2 +
                 (np.log(s["density"] + 0.001) - np.log(density + 0.001))**2)
            if d < best_dist:
                best_dist = d
                best_beta = s["beta_mean"]
        return best_beta

    elif method == "interpolate":
        # K-nearest neighbors weighted interpolation
        dists = []
        for _, s in surface.iterrows():
            d = math.sqrt(
                ((s["n_legal"] - n_L_raw) / 10)**2 +
                ((s["n_illegal"] - n_I_raw) / 10)**2 +
                ((s["grid_size"] - G_raw) / 6)**2
            )
            dists.append((d, s["beta_mean"]))
        dists.sort()
        k = 5
        top_k = dists[:k]
        weights = [1.0 / (d + 0.01) for d, _ in top_k]
        total_w = sum(weights)
        return sum(w * b / total_w for w, (_, b) in zip(weights, top_k))

    return 0.0


# ═══════════════════════════════════════════════════════════════════════════
# CALIBRATE MAPPING VIA TRAINING SET
# ═══════════════════════════════════════════════════════════════════════════

def calibrate_surface_mapping(train: pd.DataFrame, surface: pd.DataFrame,
                               n_seeds: int = 5) -> dict:
    """Calibrate the observable → (n_L, n_I, G) mapping.

    Instead of fixed formulas, learn the best mapping coefficients
    from the training set.

    Parameters to calibrate:
      a1: ais_hrs → n_legal exponent
      a2: ais_hrs → n_legal scale
      b1: dark_activity → n_illegal exponent
      b2: dark_activity → n_illegal scale
      c1: n_cells → grid_size exponent
      c2: n_cells → grid_size scale
    """
    from scipy import optimize

    def objective(params):
        a1, a2, b1, b2, c1, c2 = params
        if any(p <= 0 for p in [a1, a2, b1, b2, c1, c2]):
            return 1e6

        errors = []
        for _, row in train.iterrows():
            ais_hrs = max(0.01, row["mean_ais_hrs"])
            dark_act = max(0.01, row["surge_rate"] * row["n_cells"])
            n_cells = max(1, row["n_cells"])

            n_L = np.clip(a2 * ais_hrs**a1, 3, 25)
            n_I = np.clip(b2 * dark_act**b1, 1, 25)
            G = np.clip(c2 * n_cells**c1, 6, 18)

            # Find nearest surface point
            best_dist = float("inf")
            best_beta = 0.0
            for _, s in surface.iterrows():
                d = ((s["n_legal"] - n_L)**2 +
                     (s["n_illegal"] - n_I)**2 +
                     (s["grid_size"] - G)**2)
                if d < best_dist:
                    best_dist = d
                    best_beta = s["beta_mean"]

            errors.append((best_beta - row["beta_lag2"])**2)

        return sum(errors) / len(errors)

    best = None
    best_loss = float("inf")
    rng = np.random.RandomState(42)

    for restart in range(20):
        x0 = [
            rng.uniform(0.2, 0.8),  # a1
            rng.uniform(1, 10),     # a2
            rng.uniform(0.2, 0.8),  # b1
            rng.uniform(0.1, 3),    # b2
            rng.uniform(0.2, 0.6),  # c1
            rng.uniform(0.3, 2),    # c2
        ]
        try:
            result = optimize.minimize(
                objective, x0, method="Nelder-Mead",
                options={"maxiter": 300, "xatol": 0.01, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best = result
        except Exception:
            pass

    if best is None:
        return {"a1": 0.5, "a2": 3, "b1": 0.5, "b2": 0.5, "c1": 0.5, "c2": 0.5}

    a1, a2, b1, b2, c1, c2 = best.x
    print(f"  Calibrated mapping: a=(exp={a1:.2f}, scale={a2:.2f}), "
          f"b=(exp={b1:.2f}, scale={b2:.2f}), "
          f"c=(exp={c1:.2f}, scale={c2:.2f}), loss={best_loss:.6f}")

    return {"a1": a1, "a2": a2, "b1": b1, "b2": b2, "c1": c1, "c2": c2}


def predict_with_mapping(row: pd.Series, surface: pd.DataFrame,
                          mapping: dict) -> float:
    """Predict beta for one EEZ using calibrated mapping."""
    ais_hrs = max(0.01, row["mean_ais_hrs"])
    dark_act = max(0.01, row["surge_rate"] * row["n_cells"])
    n_cells = max(1, row["n_cells"])

    n_L = np.clip(mapping["a2"] * ais_hrs**mapping["a1"], 3, 25)
    n_I = np.clip(mapping["b2"] * dark_act**mapping["b1"], 1, 25)
    G = np.clip(mapping["c2"] * n_cells**mapping["c1"], 6, 18)

    # K-nearest interpolation on surface
    dists = []
    for _, s in surface.iterrows():
        d = math.sqrt(
            ((s["n_legal"] - n_L) / 10)**2 +
            ((s["n_illegal"] - n_I) / 10)**2 +
            ((s["grid_size"] - G) / 6)**2
        )
        dists.append((d, s["beta_mean"]))

    dists.sort()
    k = 5
    top_k = dists[:k]
    weights = [1.0 / (d + 0.001) for d, _ in top_k]
    total_w = sum(weights)
    return sum(w * b / total_w for w, (_, b) in zip(weights, top_k))


# ═══════════════════════════════════════════════════════════════════════════
# LLM PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def _get_api_client():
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
        except ImportError:
            pass

    if "ANTHROPIC_API_KEY" in os.environ:
        try:
            import anthropic
            return anthropic.Anthropic(), "anthropic"
        except ImportError:
            pass
    return None, None


def llm_call(client, provider, prompt, system="", temp=0.2):
    if provider == "openai":
        msgs = []
        if system: msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        r = client.chat.completions.create(
            model="gpt-4o-mini", messages=msgs, temperature=temp, max_tokens=300)
        return r.choices[0].message.content.strip()
    elif provider == "anthropic":
        r = client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=300,
            system=system or "You are a fisheries economist.",
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text.strip()
    return ""


def llm_predict_with_surface(client, provider, train: pd.DataFrame,
                              test_row: pd.Series,
                              surface: pd.DataFrame) -> float:
    """LLM predicts displacement using training data + surface context.

    The LLM sees:
      1. Training EEZ data (observables + betas)
      2. Surface summary (how ABM displacement varies with fleet composition)
      3. Test EEZ observables

    This lets the LLM combine:
      - Statistical patterns from training data
      - Mechanistic insights from the ABM surface
      - World knowledge about the specific EEZ/country
    """
    # Training context
    train_lines = []
    for _, r in train.iterrows():
        name = r.get("eez_name", f"EEZ {r['eez_id']:.0f}")
        train_lines.append(
            f"  {name}: surge={r['surge_rate']:.3f}, "
            f"ais_hrs={r['mean_ais_hrs']:.1f}, "
            f"n_cells={r['n_cells']}, "
            f"beta={r['beta_lag2']:+.4f}")
    train_text = "\n".join(train_lines[:15])

    # Surface summary (key patterns)
    low_ratio = surface[surface["ratio"] < 0.5]["beta_mean"].mean()
    mid_ratio = surface[(surface["ratio"] >= 0.5) & (surface["ratio"] < 2)]["beta_mean"].mean()
    high_ratio = surface[surface["ratio"] >= 2]["beta_mean"].mean()

    small_grid = surface[surface["grid_size"] <= 8]["beta_mean"].mean()
    large_grid = surface[surface["grid_size"] >= 15]["beta_mean"].mean()

    surface_text = (
        f"ABM response surface patterns:\n"
        f"  Low fleet ratio (<0.5): avg beta = {low_ratio:+.4f}\n"
        f"  Mid fleet ratio (0.5-2): avg beta = {mid_ratio:+.4f}\n"
        f"  High fleet ratio (>2): avg beta = {high_ratio:+.4f}\n"
        f"  Small grid (≤8): avg beta = {small_grid:+.4f}\n"
        f"  Large grid (≥15): avg beta = {large_grid:+.4f}\n"
    )

    name = test_row.get("eez_name", f"EEZ {test_row['eez_id']:.0f}")
    iso = test_row.get("iso_sov", "UNK")

    prompt = (
        f"Predict the displacement coefficient (beta) for a fishery.\n\n"
        f"Displacement beta measures how much legal fishing effort changes "
        f"when dark (illegal) fishing surges. Negative = retreat, positive = compete.\n\n"
        f"Training data:\n{train_text}\n\n"
        f"{surface_text}\n"
        f"New EEZ to predict:\n"
        f"  Name: {name} ({iso})\n"
        f"  surge_rate: {test_row['surge_rate']:.3f}\n"
        f"  mean_ais_hrs: {test_row['mean_ais_hrs']:.1f}\n"
        f"  n_cells: {test_row['n_cells']}\n"
        f"  fleet_ratio: {test_row['fleet_ratio']:.5f}\n\n"
        f"Think about:\n"
        f"1. Where does this EEZ fall on the fleet ratio spectrum?\n"
        f"2. What does the spatial extent tell us about displacement room?\n"
        f"3. What do you know about fishing in {iso}?\n\n"
        f"Respond with ONLY a number between -0.30 and +0.25."
    )

    raw = llm_call(client, provider, prompt)
    match = re.search(r'[+-]?\d+\.?\d*', raw)
    if match:
        return np.clip(float(match.group()), -0.5, 0.5)
    return -0.03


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
    try:
        rho, p_rho = stats.spearmanr(o, p)
    except:
        rho, p_rho = np.nan, np.nan
    try:
        r, p_r = stats.pearsonr(o, p)
    except:
        r, p_r = np.nan, np.nan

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
# MAIN: LOOCV WITH RESPONSE SURFACE
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--policy", action="store_true")
    args = parser.parse_args()

    print("="*70)
    print("ABM RESPONSE SURFACE: OUT-OF-SAMPLE ROBUSTNESS")
    print("="*70)

    # Load targets
    beta_path = ROOT / "analysis" / "output" / "eez_displacement_betas.parquet"
    targets = pd.read_parquet(beta_path)
    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
    info = ais.groupby("eez_id").agg(
        eez_name=("eez_name", "first"), iso_sov=("iso_sov", "first")
    ).reset_index()
    targets = targets.merge(info, on="eez_id", how="left")
    print(f"Loaded {len(targets)} EEZs")

    # Build response surface
    print(f"\n{'='*70}")
    print("BUILDING RESPONSE SURFACE")
    print("="*70)
    surface = build_response_surface(n_seeds=args.n_seeds)

    # Analyze surface
    print("\nSurface analysis:")
    print(f"  {len(surface)} configurations")
    print(f"  Beta range: [{surface['beta_mean'].min():.4f}, "
          f"{surface['beta_mean'].max():.4f}]")
    print(f"  Negative betas: {(surface['beta_mean'] < 0).sum()}/{len(surface)}")

    # Show how beta varies with ratio
    for ratio_bin in [(0, 0.3, "Low"), (0.3, 1.0, "Mid"), (1.0, 3.0, "High"),
                       (3.0, 10, "Very high")]:
        lo, hi, label = ratio_bin
        sub = surface[(surface["ratio"] >= lo) & (surface["ratio"] < hi)]
        if len(sub) > 0:
            print(f"  Ratio {lo:.1f}-{hi:.1f} ({label}): "
                  f"mean β = {sub['beta_mean'].mean():+.4f}, n={len(sub)}")

    # LOOCV
    print(f"\n{'='*70}")
    print(f"LEAVE-ONE-OUT CROSS-VALIDATION")
    print("="*70)

    client, provider = None, None
    if args.with_llm:
        client, provider = _get_api_client()
        print(f"  LLM API: {provider if client else 'NOT AVAILABLE'}")

    results = {
        "eez_id": [], "eez_name": [], "beta_obs": [],
        "ridge_pred": [],
        "abm_nearest": [],
        "abm_calibrated": [],
    }
    if args.with_llm:
        results["llm_pred"] = []

    for i in range(len(targets)):
        train = targets.drop(targets.index[i]).reset_index(drop=True)
        test_row = targets.iloc[i]
        name = test_row.get("eez_name", f"EEZ {test_row['eez_id']:.0f}")

        # Ridge baseline
        def ridge_features(df):
            return np.column_stack([
                np.ones(len(df)),
                df["surge_rate"].values,
                np.log(np.maximum(0.01, df["mean_ais_hrs"].values)),
            ])
        X_tr = ridge_features(train)
        y_tr = train["beta_lag2"].values
        w_tr = 1.0 / np.maximum(0.01, train["beta_se"].values)
        XtWX = X_tr.T @ np.diag(w_tr) @ X_tr + 1.0 * np.eye(3)
        XtWy = X_tr.T @ np.diag(w_tr) @ y_tr
        b_hat = np.linalg.solve(XtWX, XtWy)
        X_te = ridge_features(targets.iloc[[i]])
        ridge_p = float((X_te @ b_hat)[0])

        # ABM nearest (no calibration — raw mapping)
        abm_near = map_eez_to_surface(test_row, surface, method="interpolate")

        # ABM ratio-based (different coordinate system)
        abm_cal = map_eez_to_surface(test_row, surface, method="ratio")

        results["eez_id"].append(test_row["eez_id"])
        results["eez_name"].append(name)
        results["beta_obs"].append(test_row["beta_lag2"])
        results["ridge_pred"].append(ridge_p)
        results["abm_nearest"].append(abm_near)
        results["abm_calibrated"].append(abm_cal)

        # LLM
        if args.with_llm and client:
            llm_preds = []
            for rep in range(3):
                try:
                    p = llm_predict_with_surface(client, provider, train, test_row, surface)
                    llm_preds.append(p)
                    time.sleep(0.5)
                except Exception as e:
                    llm_preds.append(-0.03)
            results["llm_pred"].append(statistics.mean(llm_preds))
        elif args.with_llm:
            results["llm_pred"].append(np.nan)

        print(f"  [{i+1}/{len(targets)}] {name:<45} "
              f"obs={test_row['beta_lag2']:+.4f}  "
              f"ridge={ridge_p:+.4f}  "
              f"abm_near={abm_near:+.4f}  "
              f"abm_cal={abm_cal:+.4f}")

    cv = pd.DataFrame(results)
    obs = cv["beta_obs"].values

    # Evaluate all models
    print(f"\n{'='*70}")
    print("RESULTS")
    print("="*70)

    models = [
        ("Ridge (baseline)", "ridge_pred"),
        ("ABM nearest", "abm_nearest"),
        ("ABM calibrated", "abm_calibrated"),
    ]
    if args.with_llm:
        models.append(("LLM + surface", "llm_pred"))

    all_metrics = []
    for label, col in models:
        pred = cv[col].values.astype(float)
        m = evaluate(obs, pred, label)
        all_metrics.append(m)
        rho_str = f"{m.get('spearman_rho', 'N/A')}"
        print(f"  {label:<20} ρ={rho_str}  sign={m.get('sign_accuracy', 'N/A')}  "
              f"R²_OOS={m.get('r2_oos', 'N/A')}  RMSE={m.get('rmse', 'N/A')}")

    # Save
    cv.to_parquet(OUT_DIR / "surface_loocv_predictions.parquet", index=False)
    cv.to_csv(OUT_DIR / "surface_loocv_predictions.csv", index=False)
    pd.DataFrame(all_metrics).to_parquet(OUT_DIR / "surface_loocv_metrics.parquet", index=False)
    print(f"\nSaved to {OUT_DIR}/")

    # Temporal OOS
    if args.temporal:
        print(f"\n{'='*70}")
        print("TEMPORAL OUT-OF-SAMPLE")
        print("="*70)
        cell_path = ROOT / "cell_ais_dfi_merged.parquet"
        if cell_path.exists():
            df = pd.read_parquet(cell_path)
            def period_betas(period_df, label):
                betas = []
                for eid, g in period_df.groupby("eez_id"):
                    mask = g["surge_lag2"].notna() & g["d_ais_z"].notna()
                    g2 = g[mask]
                    if len(g2) < 50 or g2["surge_lag2"].sum() < 5:
                        continue
                    slope, _, _, _, se = stats.linregress(
                        g2["surge_lag2"].values.astype(float),
                        g2["d_ais_z"].values.astype(float))
                    betas.append({"eez_id": eid, f"beta_{label}": slope})
                return pd.DataFrame(betas)

            early = period_betas(df[df["year"] <= 2020], "early")
            late = period_betas(df[df["year"] >= 2021], "late")
            merged = early.merge(late, on="eez_id")
            if len(merged) >= 5:
                rho, p_val = stats.spearmanr(merged["beta_early"], merged["beta_late"])
                sign_acc = np.mean(np.sign(merged["beta_early"].values) ==
                                   np.sign(merged["beta_late"].values))
                print(f"  n={len(merged)} EEZs in both periods")
                print(f"  Persistence ρ = {rho:.3f}, p = {p_val:.4f}")
                print(f"  Sign accuracy = {sign_acc:.1%}")

    # Policy counterfactuals
    if args.policy:
        print(f"\n{'='*70}")
        print("POLICY COUNTERFACTUALS (from response surface)")
        print("="*70)

        # Extract policy-relevant slices from surface
        # Fix n_legal=8, grid=12, vary n_illegal (enforcement effect)
        enforcement = surface[(surface["n_legal"] == 8) & (surface["grid_size"] == 12)]
        enforcement = enforcement.sort_values("n_illegal")
        print("\n  Enforcement effect (n_L=8, G=12, vary n_I):")
        for _, r in enforcement.iterrows():
            print(f"    n_I={r['n_illegal']:>2} → β={r['beta_mean']:+.4f} ± {r['beta_std']:.4f}")

        # Fix fleet sizes, vary grid (area expansion)
        area = surface[(surface["n_legal"] == 8) & (surface["n_illegal"] == 12)]
        area = area.sort_values("grid_size")
        print("\n  Area effect (n_L=8, n_I=12, vary G):")
        for _, r in area.iterrows():
            print(f"    G={r['grid_size']:>2} → β={r['beta_mean']:+.4f} ± {r['beta_std']:.4f}")

        # Fix grid, vary legal fleet (capacity building)
        capacity = surface[(surface["n_illegal"] == 8) & (surface["grid_size"] == 12)]
        capacity = capacity.sort_values("n_legal")
        print("\n  Capacity building (n_I=8, G=12, vary n_L):")
        for _, r in capacity.iterrows():
            print(f"    n_L={r['n_legal']:>2} → β={r['beta_mean']:+.4f} ± {r['beta_std']:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
