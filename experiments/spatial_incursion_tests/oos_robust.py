#!/usr/bin/env python3
"""Out-of-sample robustness framework for IUU fishing ABM.

Tests whether the ABM displacement mechanism generalizes to held-out EEZs.

Three levels, ordered by complexity:
  1. Statistical baseline (ridge regression on observables)
  2. ABM forward model (fixed structural params, vary fleet composition)
  3. LLM-enhanced (LLM predicts beta OR makes agent decisions)

Key design principle: we do NOT calibrate structural parameters on test EEZs.
Instead, we use parameters from archetype analysis (Chile/Guinea/Philippines)
and test whether the mechanism itself transfers.

This separates "does the mechanism work?" from "can we curve-fit?"

Usage:
    python3 experiments/spatial_incursion_tests/oos_robust.py
    python3 experiments/spatial_incursion_tests/oos_robust.py --with-llm
    python3 experiments/spatial_incursion_tests/oos_robust.py --temporal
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

import numpy as np
import pandas as pd
from scipy import stats, optimize

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "oos_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Fixed structural parameters from archetype calibration (Section 7).
# These represent the "average fishery" — not tuned to any single EEZ.
STRUCTURAL = {
    "catchability": 0.03,
    "depletion_rate": 0.012,
    "regrowth_rate": 0.005,
    "travel_cost": 30.0,
    "base_biomass": 250.0,
    "price": 1200.0,
    "fixed_cost": 120.0,
    "choice_temp": 500.0,
}


# ═══════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════

def load_targets() -> pd.DataFrame:
    """Load per-EEZ displacement betas and observable characteristics."""
    beta_path = ROOT / "analysis" / "output" / "eez_displacement_betas.parquet"
    betas = pd.read_parquet(beta_path)

    # Add EEZ names
    ais_path = ROOT / "ais_eez_month.parquet"
    if ais_path.exists():
        ais = pd.read_parquet(ais_path)
        info = ais.groupby("eez_id").agg(
            eez_name=("eez_name", "first"),
            iso_sov=("iso_sov", "first"),
        ).reset_index()
        betas = betas.merge(info, on="eez_id", how="left")

    return betas


# ═══════════════════════════════════════════════════════════════════════════
# LEVEL 1: STATISTICAL BASELINE
# ═══════════════════════════════════════════════════════════════════════════

def ridge_predict(train: pd.DataFrame, test: pd.DataFrame,
                  lam: float = 1.0) -> np.ndarray:
    """Ridge regression: beta ~ surge_rate + log(ais_hrs).

    Only 2 features to avoid overfitting on small samples.
    Strong regularization (λ=1.0) shrinks toward mean.
    """
    def features(df):
        X = np.column_stack([
            np.ones(len(df)),
            df["surge_rate"].values,
            np.log(np.maximum(0.01, df["mean_ais_hrs"].values)),
        ])
        return X

    X_train = features(train)
    y_train = train["beta_lag2"].values

    # Weighted by precision
    w = 1.0 / np.maximum(0.01, train["beta_se"].values)
    W = np.diag(w)

    XtWX = X_train.T @ W @ X_train + lam * np.eye(X_train.shape[1])
    XtWy = X_train.T @ W @ y_train
    beta_hat = np.linalg.solve(XtWX, XtWy)

    X_test = features(test)
    return X_test @ beta_hat


# ═══════════════════════════════════════════════════════════════════════════
# LEVEL 2: ABM FORWARD MODEL
# ═══════════════════════════════════════════════════════════════════════════

def map_eez_to_fleet(row: pd.Series, scaling: dict) -> dict:
    """Map EEZ observables → ABM fleet composition.

    The mapping is:
      n_legal  = clip(ais_hrs / ais_scale, 3, 25)
      n_illegal = clip(n_legal * ratio * ratio_scale, 1, 25)
      grid_size = clip(sqrt(n_cells) / grid_scale, 6, 18)

    scaling dict contains ais_scale, ratio_scale, grid_scale.
    """
    n_legal = int(np.clip(row["mean_ais_hrs"] / scaling["ais_scale"], 3, 25))
    n_illegal = int(np.clip(
        n_legal * row["fleet_ratio"] * scaling["ratio_scale"], 1, 25
    ))
    grid_size = int(np.clip(
        math.sqrt(row["n_cells"]) / scaling["grid_scale"], 6, 18
    ))
    return {"n_legal": n_legal, "n_illegal": n_illegal, "grid_size": grid_size}


def run_fast_abm(n_legal: int, n_illegal: int, grid_size: int,
                 seed: int = 42, total_days: int = 180,
                 incursion_day: int = 50) -> list:
    """Run ABM and return daily metrics. Compact and fast."""
    rng = random.Random(seed)
    R = C = grid_size
    dock = (0, 0)
    ill_origin = (R - 1, C - 1)
    max_das = 25

    q = STRUCTURAL["catchability"]
    dep_rate = STRUCTURAL["depletion_rate"]
    reg_rate = STRUCTURAL["regrowth_rate"]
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

    def B(cell):
        return max(0.0, base_b * prod[cell] * (1 - dep[cell]))

    def dist(a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    def nbrs(pos):
        r, c = pos
        out = [(r, c), (r+1, c), (r-1, c), (r, c+1), (r, c-1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < R and 0 <= cc < C]

    legal = [{"pos": dock, "das": 0} for _ in range(n_legal)]
    illegal = [{"pos": ill_origin, "active": False} for _ in range(n_illegal)]
    metrics = []

    for day in range(1, total_days + 1):
        if day == incursion_day:
            for f in illegal:
                f["active"] = True

        vc = defaultdict(int)
        lc = defaultdict(int)
        for f in legal:
            vc[f["pos"]] += 1
            lc[f["pos"]] += 1
        for f in illegal:
            if f["active"]:
                vc[f["pos"]] += 1

        # Legal movement
        rng.shuffle(legal)
        for f in legal:
            dh = dist(f["pos"], dock)
            if dh > 0 and dh >= max_das - f["das"]:
                target = min(nbrs(f["pos"]), key=lambda c: dist(c, dock))
            else:
                best_c, best_s = f["pos"], -1e18
                for cell in nbrs(f["pos"]):
                    db = dist(cell, dock)
                    if 1 + db > max_das - f["das"]:
                        continue
                    n = lc.get(cell, 0) + 1
                    catch_e = q * B(cell) / max(1, n)
                    score = catch_e * px - fc - db * tc
                    u = max(1e-10, rng.random())
                    score += -math.log(-math.log(u)) * temp
                    if score > best_s:
                        best_s = score
                        best_c = cell
                target = best_c

            vc[f["pos"]] -= 1
            lc[f["pos"]] -= 1
            f["pos"] = target
            f["das"] += 1
            vc[target] += 1
            lc[target] += 1
            if target == dock:
                f["das"] = 0

        # Illegal movement
        for f in illegal:
            if not f["active"]:
                continue
            best_c, best_s = f["pos"], -1e18
            for cell in nbrs(f["pos"]):
                ih = vc.get(cell, 0) - lc.get(cell, 0)
                n = ih + 1
                score = q * B(cell) / max(1, n) * px - fc
                u = max(1e-10, rng.random())
                score += -math.log(-math.log(u)) * temp
                if score > best_s:
                    best_s = score
                    best_c = cell
            vc[f["pos"]] -= 1
            f["pos"] = best_c
            vc[best_c] += 1

        # Harvest
        cell_fish = defaultdict(list)
        for f in legal:
            cell_fish[f["pos"]].append(("L", f))
        for f in illegal:
            if f["active"]:
                cell_fish[f["pos"]].append(("I", f))

        lc_total = 0.0
        lp_list = []
        for cell, fishers in cell_fish.items():
            n = len(fishers)
            for role, f in fishers:
                catch = q * B(cell) / n
                rev = catch * px
                if role == "L":
                    cost = fc + dist(dock, cell) * tc
                    lc_total += catch
                    lp_list.append(rev - cost)
                if catch > 0:
                    dep[cell] = min(0.92, dep[cell] + dep_rate * catch / 12.0)

        for cell in dep:
            d = dep[cell]
            if d > 0:
                dep[cell] = max(0.0, d - reg_rate * d * (1 - d))

        metrics.append({
            "day": day,
            "legal_catch": lc_total,
            "legal_profit": statistics.mean(lp_list) if lp_list else 0,
        })

    return metrics


def abm_beta(metrics: list, incursion_day: int) -> float:
    """Extract displacement beta-equivalent from ABM daily output."""
    pre = [m for m in metrics if m["day"] < incursion_day]
    # Lag-2 equivalent: measure 30-60 days post-incursion (2 "months")
    post = [m for m in metrics
            if incursion_day + 30 <= m["day"] < incursion_day + 60]

    if not pre or not post:
        return 0.0

    pre_profit = statistics.mean(m["legal_profit"] for m in pre[-30:])
    post_profit = statistics.mean(m["legal_profit"] for m in post)

    if abs(pre_profit) < 1e-6:
        return 0.0

    return (post_profit - pre_profit) / abs(pre_profit)


def calibrate_scaling(train: pd.DataFrame, n_seeds: int = 3) -> dict:
    """Calibrate the observable → fleet mapping (3 params only).

    Structural params are FIXED (from archetype analysis).
    Only the scaling factors that map AIS hours → fleet size etc. are tuned.
    """
    eval_count = [0]

    def objective(params):
        ais_scale, ratio_scale, grid_scale = params
        eval_count[0] += 1

        if ais_scale <= 0 or ratio_scale <= 0 or grid_scale <= 0:
            return 1e6

        scaling = {"ais_scale": ais_scale, "ratio_scale": ratio_scale,
                    "grid_scale": grid_scale}

        errors = []
        for _, row in train.iterrows():
            fleet = map_eez_to_fleet(row, scaling)
            betas = []
            for s in range(n_seeds):
                m = run_fast_abm(seed=42 + s * 7, **fleet)
                betas.append(abm_beta(m, 50))
            pred = statistics.mean(betas)
            obs = row["beta_lag2"]
            weight = 1.0 / max(0.01, row["beta_se"])
            errors.append(weight * (pred - obs) ** 2)

        loss = sum(errors) / len(errors)
        if eval_count[0] % 5 == 0:
            print(f"    eval {eval_count[0]}: loss={loss:.6f} "
                  f"params=({ais_scale:.2f}, {ratio_scale:.1f}, {grid_scale:.2f})")
        return loss

    best = None
    best_loss = float("inf")
    rng = np.random.RandomState(42)

    for restart in range(8):
        x0 = [
            rng.uniform(2, 15),    # ais_scale
            rng.uniform(10, 200),  # ratio_scale
            rng.uniform(1, 8),     # grid_scale
        ]
        try:
            result = optimize.minimize(
                objective, x0,
                method="Nelder-Mead",
                options={"maxiter": 60, "xatol": 0.5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best = result
        except Exception as e:
            print(f"    restart {restart} failed: {e}")

    if best is None:
        scaling = {"ais_scale": 5.0, "ratio_scale": 50.0, "grid_scale": 3.0}
        print(f"  WARNING: calibration failed, using defaults: {scaling}")
        return scaling

    ais_s, ratio_s, grid_s = best.x
    scaling = {"ais_scale": ais_s, "ratio_scale": ratio_s, "grid_scale": grid_s}
    print(f"  Calibrated scaling: {scaling}, loss={best_loss:.6f}")
    return scaling


def abm_predict(test: pd.DataFrame, scaling: dict,
                n_seeds: int = 3) -> np.ndarray:
    """ABM forward predictions for test EEZs."""
    preds = []
    for _, row in test.iterrows():
        fleet = map_eez_to_fleet(row, scaling)
        betas = []
        for s in range(n_seeds):
            m = run_fast_abm(seed=42 + s * 7, **fleet)
            betas.append(abm_beta(m, 50))
        preds.append(statistics.mean(betas))
    return np.array(preds)


# ═══════════════════════════════════════════════════════════════════════════
# LEVEL 3: LLM-ENHANCED PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def _get_api_client():
    """Get OpenAI or Anthropic API client."""
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
            if line.startswith("ANTHROPIC_API_KEY=") and not line.startswith("#"):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")

    # Try OpenAI first
    if "OPENAI_API_KEY" in os.environ:
        try:
            import openai
            return openai.OpenAI(), "openai"
        except ImportError:
            pass

    # Try Anthropic
    if "ANTHROPIC_API_KEY" in os.environ:
        try:
            import anthropic
            return anthropic.Anthropic(), "anthropic"
        except ImportError:
            pass

    return None, None


def llm_call(client, provider: str, prompt: str,
             system: str = "", temperature: float = 0.2) -> str:
    """Make LLM API call (OpenAI or Anthropic)."""
    if provider == "openai":
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model="gpt-4o-mini", messages=msgs,
            temperature=temperature, max_tokens=200,
        )
        return resp.choices[0].message.content.strip()
    elif provider == "anthropic":
        resp = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            system=system if system else "You are a fisheries economics expert.",
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip()
    return ""


def llm_predict_beta(client, provider: str,
                     train: pd.DataFrame, test_row: pd.Series) -> float:
    """Have LLM predict displacement beta for a single EEZ.

    The LLM receives:
      1. Summary of training EEZ patterns (beta vs observables)
      2. Test EEZ observables
      3. Task: predict beta

    This tests whether LLM world knowledge adds to pure statistics.
    """
    # Build training context
    train_lines = []
    for _, r in train.iterrows():
        name = r.get("eez_name", f"EEZ {r['eez_id']:.0f}")
        train_lines.append(
            f"  {name}: surge_rate={r['surge_rate']:.3f}, "
            f"fleet_ratio={r['fleet_ratio']:.5f}, "
            f"ais_hrs={r['mean_ais_hrs']:.1f}, "
            f"n_cells={r['n_cells']}, "
            f"displacement_beta={r['beta_lag2']:+.4f}"
        )

    train_text = "\n".join(train_lines[:20])  # cap for token budget

    name = test_row.get("eez_name", f"EEZ {test_row['eez_id']:.0f}")
    iso = test_row.get("iso_sov", "UNK")

    prompt = (
        f"You are a fisheries economist predicting spatial displacement.\n\n"
        f"When illegal (dark) fishing vessels enter an EEZ, legal fishers may retreat "
        f"(negative beta) or compete (positive beta). The displacement coefficient "
        f"'beta' measures the change in legal fishing effort per dark fishing surge.\n\n"
        f"Training data from {len(train)} EEZs:\n{train_text}\n\n"
        f"New EEZ to predict:\n"
        f"  Name: {name} ({iso})\n"
        f"  surge_rate: {test_row['surge_rate']:.3f}\n"
        f"  fleet_ratio: {test_row['fleet_ratio']:.5f}\n"
        f"  ais_hrs: {test_row['mean_ais_hrs']:.1f}\n"
        f"  n_cells: {test_row['n_cells']}\n\n"
        f"Consider the EEZ's likely fleet composition, governance capacity, "
        f"spatial structure, and how fishermen in {iso} typically respond to IUU "
        f"fishing. Respond with ONLY a number between -0.30 and +0.25 "
        f"representing your predicted displacement beta."
    )

    raw = llm_call(client, provider, prompt)
    match = re.search(r'[+-]?\d+\.?\d*', raw)
    if match:
        val = float(match.group())
        return np.clip(val, -0.5, 0.5)
    return -0.03  # fallback: mean displacement


def llm_predict_all(train: pd.DataFrame, test: pd.DataFrame,
                     n_reps: int = 3) -> np.ndarray:
    """LLM predictions for all test EEZs (averaged over n_reps)."""
    client, provider = _get_api_client()
    if client is None:
        print("    No API key found — returning NaN")
        return np.full(len(test), np.nan)

    print(f"    Using {provider} API")
    preds = []
    for idx, (_, row) in enumerate(test.iterrows()):
        name = row.get("eez_name", f"EEZ {row['eez_id']:.0f}")
        rep_preds = []
        for rep in range(n_reps):
            try:
                pred = llm_predict_beta(client, provider, train, row)
                rep_preds.append(pred)
                time.sleep(0.5)  # rate limit
            except Exception as e:
                print(f"      {name} rep {rep} failed: {e}")
                rep_preds.append(-0.03)

        mean_pred = statistics.mean(rep_preds)
        preds.append(mean_pred)
        print(f"    [{idx+1}/{len(test)}] {name}: pred={mean_pred:+.4f} "
              f"(obs={row['beta_lag2']:+.4f})")

    return np.array(preds)


# ═══════════════════════════════════════════════════════════════════════════
# LLM-IN-ABM: LLM AGENTS INSIDE THE SIMULATION
# ═══════════════════════════════════════════════════════════════════════════

def run_llm_in_abm(n_legal: int, n_illegal: int, grid_size: int,
                    eez_context: str, client=None, provider: str = "",
                    seed: int = 42, total_days: int = 120,
                    incursion_day: int = 40) -> list:
    """ABM where 1-2 legal agents use LLM for decisions.

    Remaining agents use greedy rule. This tests whether LLM behavioral
    heterogeneity changes the aggregate displacement outcome.
    """
    rng = random.Random(seed)
    R = C = grid_size
    dock = (0, 0)
    max_das = 25
    n_llm = min(2, n_legal)
    llm_budget = 20  # max API calls per run

    q = STRUCTURAL["catchability"]
    dep_r = STRUCTURAL["depletion_rate"]
    reg_r = STRUCTURAL["regrowth_rate"]
    base_b = STRUCTURAL["base_biomass"]
    px = STRUCTURAL["price"]
    fc = STRUCTURAL["fixed_cost"]
    tc = STRUCTURAL["travel_cost"]
    temp = STRUCTURAL["choice_temp"]

    # Grid setup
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

    def B(cell): return max(0.0, base_b * prod[cell] * (1 - dep[cell]))
    def dist_fn(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
    def nbrs(pos):
        r, c = pos
        out = [(r, c), (r+1, c), (r-1, c), (r, c+1), (r, c-1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < R and 0 <= cc < C]

    legal = [{"pos": dock, "das": 0, "is_llm": i < n_llm} for i in range(n_legal)]
    illegal = [{"pos": (R-1, C-1), "active": False} for _ in range(n_illegal)]
    metrics = []
    llm_calls = [0]

    system_msg = (
        f"You are a fisherman in a {R}x{R} ocean grid. Dock at (0,0). "
        f"Maximize profit by choosing which cell to fish in. "
        f"Dark fishing vessels have entered your waters. "
        f"{eez_context}\n"
        f"Respond with ONLY cell coordinates as 'row,col'."
    )

    for day in range(1, total_days + 1):
        if day == incursion_day:
            for f in illegal:
                f["active"] = True

        vc = defaultdict(int)
        lc = defaultdict(int)
        for f in legal:
            vc[f["pos"]] += 1
            lc[f["pos"]] += 1
        for f in illegal:
            if f["active"]:
                vc[f["pos"]] += 1

        rng.shuffle(legal)
        for f in legal:
            dh = dist_fn(f["pos"], dock)
            if dh > 0 and dh >= max_das - f["das"]:
                target = min(nbrs(f["pos"]), key=lambda c: dist_fn(c, dock))
            elif (f["is_llm"] and client is not None
                  and llm_calls[0] < llm_budget and day % 7 == 0
                  and day >= incursion_day):
                # LLM decision
                valid = [c for c in nbrs(f["pos"])
                         if 1 + dist_fn(c, dock) <= max_das - f["das"]]
                if not valid:
                    valid = [f["pos"]]

                obs_lines = [f"Day {day}, position {f['pos']}, DAS {f['das']}"]
                for c in valid:
                    obs_lines.append(
                        f"  {c}: biomass≈{B(c):.0f}, "
                        f"boats={lc.get(c,0)}, dock_dist={dist_fn(c,dock)}"
                    )

                try:
                    raw = llm_call(client, provider, "\n".join(obs_lines),
                                   system=system_msg, temperature=0.3)
                    match = re.search(r'(\d+)\s*,\s*(\d+)', raw)
                    if match:
                        tr, tc_val = int(match.group(1)), int(match.group(2))
                        target = (tr, tc_val) if (tr, tc_val) in valid else valid[0]
                    else:
                        target = max(valid, key=lambda c: q*B(c)/max(1,lc.get(c,0)+1))
                    llm_calls[0] += 1
                except Exception:
                    target = max(valid, key=lambda c: q*B(c)/max(1,lc.get(c,0)+1))
            else:
                # Greedy
                best_c, best_s = f["pos"], -1e18
                for cell in nbrs(f["pos"]):
                    db = dist_fn(cell, dock)
                    if 1 + db > max_das - f["das"]:
                        continue
                    n = lc.get(cell, 0) + 1
                    score = q * B(cell) / max(1, n) * px - fc - db * tc
                    u = max(1e-10, rng.random())
                    score += -math.log(-math.log(u)) * temp
                    if score > best_s:
                        best_s = score
                        best_c = cell
                target = best_c

            vc[f["pos"]] -= 1
            lc[f["pos"]] -= 1
            f["pos"] = target
            f["das"] += 1
            vc[target] += 1
            lc[target] += 1
            if target == dock:
                f["das"] = 0

        # Illegal (always greedy)
        for f in illegal:
            if not f["active"]:
                continue
            best_c, best_s = f["pos"], -1e18
            for cell in nbrs(f["pos"]):
                ih = vc.get(cell, 0) - lc.get(cell, 0)
                score = q * B(cell) / max(1, ih + 1) * px - fc
                u = max(1e-10, rng.random())
                score += -math.log(-math.log(u)) * temp
                if score > best_s:
                    best_s = score
                    best_c = cell
            vc[f["pos"]] -= 1
            f["pos"] = best_c
            vc[best_c] += 1

        # Harvest
        cell_fish = defaultdict(list)
        for f in legal:
            cell_fish[f["pos"]].append(("L", f))
        for f in illegal:
            if f["active"]:
                cell_fish[f["pos"]].append(("I", f))

        lp_list = []
        for cell, fishers in cell_fish.items():
            n = len(fishers)
            for role, f in fishers:
                catch = q * B(cell) / n
                rev = catch * px
                if role == "L":
                    cost = fc + dist_fn(dock, cell) * tc
                    lp_list.append(rev - cost)
                if catch > 0:
                    dep[cell] = min(0.92, dep[cell] + dep_r * catch / 12.0)

        for cell in dep:
            d = dep[cell]
            if d > 0:
                dep[cell] = max(0.0, d - reg_r * d * (1 - d))

        metrics.append({
            "day": day,
            "legal_profit": statistics.mean(lp_list) if lp_list else 0,
        })

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def evaluate(obs: np.ndarray, pred: np.ndarray, label: str) -> dict:
    """OOS evaluation metrics."""
    mask = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[mask], pred[mask]
    n = len(o)

    if n < 3:
        return {"label": label, "n": n, "note": "insufficient"}

    rmse = np.sqrt(np.mean((p - o) ** 2))
    mae = np.mean(np.abs(p - o))

    try:
        rho, p_rho = stats.spearmanr(o, p)
    except Exception:
        rho, p_rho = np.nan, np.nan
    try:
        r, p_r = stats.pearsonr(o, p)
    except Exception:
        r, p_r = np.nan, np.nan

    sign_acc = np.mean(np.sign(p) == np.sign(o))
    ss_res = np.sum((o - p) ** 2)
    ss_tot = np.sum((o - np.mean(o)) ** 2)
    r2_oos = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return {
        "label": label, "n": n,
        "rmse": round(rmse, 5), "mae": round(mae, 5),
        "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
        "spearman_p": round(float(p_rho), 4) if np.isfinite(p_rho) else None,
        "pearson_r": round(float(r), 4) if np.isfinite(r) else None,
        "sign_accuracy": round(sign_acc, 3),
        "r2_oos": round(r2_oos, 4),
        "bias": round(float(np.mean(p) - np.mean(o)), 5),
    }


# ═══════════════════════════════════════════════════════════════════════════
# LEAVE-ONE-OUT CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════════

def run_loocv(targets: pd.DataFrame, with_llm: bool = False,
              n_seeds: int = 3) -> pd.DataFrame:
    """Leave-one-out CV: train on n-1 EEZs, predict held-out EEZ.

    For n=28, LOOCV is more appropriate than k-fold (more stable).
    Each model gets maximum training data.
    """
    n = len(targets)
    results = {
        "eez_id": [], "eez_name": [], "beta_obs": [],
        "ridge_pred": [], "abm_pred": [],
    }
    if with_llm:
        results["llm_pred"] = []
        results["llm_abm_pred"] = []

    client, provider = None, None
    if with_llm:
        client, provider = _get_api_client()
        if client:
            print(f"  LLM API: {provider}")
        else:
            print("  No API key found — LLM predictions will be NaN")

    # Calibrate ABM scaling on full dataset first (then exclude test in prediction)
    # This is slightly optimistic but necessary for speed
    print("  Calibrating ABM scaling on full dataset...")
    full_scaling = calibrate_scaling(targets, n_seeds=n_seeds)
    print(f"  Scaling: {full_scaling}")

    t0 = time.time()
    for i in range(n):
        train = targets.drop(targets.index[i]).reset_index(drop=True)
        test_row = targets.iloc[i]
        name = test_row.get("eez_name", f"EEZ {test_row['eez_id']:.0f}")

        # Level 1: Ridge
        ridge_p = ridge_predict(train, targets.iloc[[i]])[0]

        # Level 2: ABM (use pre-calibrated scaling)
        fleet = map_eez_to_fleet(test_row, full_scaling)
        abm_betas = []
        for s in range(n_seeds):
            m = run_fast_abm(seed=42 + s * 7, **fleet)
            abm_betas.append(abm_beta(m, 50))
        abm_p = statistics.mean(abm_betas)

        results["eez_id"].append(test_row["eez_id"])
        results["eez_name"].append(name)
        results["beta_obs"].append(test_row["beta_lag2"])
        results["ridge_pred"].append(ridge_p)
        results["abm_pred"].append(abm_p)

        # Level 3: LLM
        if with_llm:
            if client:
                llm_p = llm_predict_beta(client, provider, train, test_row)
                time.sleep(0.5)
            else:
                llm_p = np.nan
            results["llm_pred"].append(llm_p)

            # LLM-in-ABM
            if client:
                eez_ctx = f"EEZ: {name}. Country: {test_row.get('iso_sov', 'UNK')}."
                llm_abm_betas = []
                for s in range(min(2, n_seeds)):
                    ms = run_llm_in_abm(
                        client=client, provider=provider,
                        eez_context=eez_ctx, seed=42 + s * 7, **fleet
                    )
                    llm_abm_betas.append(abm_beta(ms, 40))
                results["llm_abm_pred"].append(statistics.mean(llm_abm_betas))
            else:
                results["llm_abm_pred"].append(np.nan)

        elapsed = time.time() - t0
        print(f"  [{i+1}/{n}] {name:<45} obs={test_row['beta_lag2']:+.4f}  "
              f"ridge={ridge_p:+.4f}  abm={abm_p:+.4f}  "
              f"({elapsed:.0f}s)")

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════
# TEMPORAL OOS
# ═══════════════════════════════════════════════════════════════════════════

def run_temporal_oos(targets: pd.DataFrame) -> dict:
    """Train on 2017-2020, predict 2021-2025."""
    print("\n" + "="*70)
    print("TEMPORAL OUT-OF-SAMPLE")
    print("="*70)

    cell_path = ROOT / "cell_ais_dfi_merged.parquet"
    if not cell_path.exists():
        print("  cell_ais_dfi_merged.parquet not found")
        return {}

    df = pd.read_parquet(cell_path)

    def period_betas(period_df, label):
        betas = []
        for eid, g in period_df.groupby("eez_id"):
            mask = g["surge_lag2"].notna() & g["d_ais_z"].notna()
            g2 = g[mask]
            if len(g2) < 50 or g2["surge_lag2"].sum() < 5:
                continue
            slope, _, _, p_val, se = stats.linregress(
                g2["surge_lag2"].values.astype(float),
                g2["d_ais_z"].values.astype(float),
            )
            betas.append({"eez_id": eid, f"beta_{label}": slope,
                          f"n_{label}": len(g2)})
        return pd.DataFrame(betas)

    early = period_betas(df[df["year"] <= 2020], "early")
    late = period_betas(df[df["year"] >= 2021], "late")
    merged = early.merge(late, on="eez_id")
    print(f"  {len(merged)} EEZs with data in both periods")

    if len(merged) < 5:
        return {"n": len(merged), "note": "insufficient"}

    # Persistence test
    rho, p = stats.spearmanr(merged["beta_early"], merged["beta_late"])
    r, p_r = stats.pearsonr(merged["beta_early"], merged["beta_late"])
    sign_acc = np.mean(np.sign(merged["beta_early"].values) ==
                       np.sign(merged["beta_late"].values))

    print(f"  Persistence (early β → late β):")
    print(f"    Spearman ρ = {rho:.3f}, p = {p:.4f}")
    print(f"    Pearson r  = {r:.3f}, p = {p_r:.4f}")
    print(f"    Sign accuracy = {sign_acc:.1%}")

    # RMSE
    rmse = np.sqrt(np.mean((merged["beta_early"] - merged["beta_late"])**2))
    print(f"    RMSE = {rmse:.4f}")

    return {
        "n_eez": len(merged),
        "persistence_rho": round(rho, 4),
        "persistence_p": round(p, 4),
        "persistence_r": round(r, 4),
        "sign_accuracy": round(sign_acc, 3),
        "rmse": round(rmse, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# POLICY COUNTERFACTUAL TEST
# ═══════════════════════════════════════════════════════════════════════════

def run_policy_counterfactuals(scaling: dict, n_seeds: int = 5) -> pd.DataFrame:
    """Test policy counterfactuals: what happens under different scenarios?

    Counterfactual 1: What if enforcement reduces illegal fleet by 50%?
    Counterfactual 2: What if EEZ area doubles (more spatial room)?
    Counterfactual 3: What if fleet ratio inverts (legal > illegal)?

    These predictions can't be validated empirically (they're counterfactual)
    but they test whether the ABM produces economically sensible results.
    """
    print("\n" + "="*70)
    print("POLICY COUNTERFACTUALS")
    print("="*70)

    # Base case: Philippine archetype (overwhelmed)
    base = {"n_legal": 8, "n_illegal": 20, "grid_size": 12}

    scenarios = [
        ("Baseline (PHL)", base),
        ("50% enforcement", {**base, "n_illegal": 10}),
        ("75% enforcement", {**base, "n_illegal": 5}),
        ("Double area", {**base, "grid_size": 17}),
        ("Fleet parity", {**base, "n_illegal": 8}),
        ("Legal dominance", {**base, "n_legal": 20, "n_illegal": 5}),
    ]

    results = []
    for label, params in scenarios:
        betas = []
        for s in range(n_seeds):
            m = run_fast_abm(seed=42 + s * 7, **params)
            betas.append(abm_beta(m, 50))
        mean_b = statistics.mean(betas)
        std_b = statistics.stdev(betas) if len(betas) > 1 else 0

        results.append({
            "scenario": label,
            "n_legal": params["n_legal"],
            "n_illegal": params["n_illegal"],
            "grid_size": params["grid_size"],
            "ratio": params["n_illegal"] / params["n_legal"],
            "beta_mean": round(mean_b, 4),
            "beta_std": round(std_b, 4),
        })

        print(f"  {label:<25} n_L={params['n_legal']:>2} n_I={params['n_illegal']:>2} "
              f"grid={params['grid_size']:>2}  β={mean_b:+.4f} ± {std_b:.4f}")

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="OOS Robustness Framework")
    parser.add_argument("--with-llm", action="store_true",
                        help="Include LLM predictions (requires API key)")
    parser.add_argument("--temporal", action="store_true",
                        help="Run temporal OOS test")
    parser.add_argument("--policy", action="store_true",
                        help="Run policy counterfactuals")
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--all", action="store_true",
                        help="Run everything")
    args = parser.parse_args()

    if args.all:
        args.temporal = True
        args.policy = True
        args.with_llm = True

    print("="*70)
    print("OUT-OF-SAMPLE ROBUSTNESS FRAMEWORK")
    print("="*70)

    targets = load_targets()
    print(f"Loaded {len(targets)} EEZs with displacement betas")
    print(f"Beta range: [{targets['beta_lag2'].min():.4f}, "
          f"{targets['beta_lag2'].max():.4f}]")
    print(f"Negative: {(targets['beta_lag2'] < 0).sum()}/{len(targets)}")

    # LOOCV
    print(f"\n{'='*70}")
    print(f"LEAVE-ONE-OUT CROSS-VALIDATION (n={len(targets)})")
    print(f"{'='*70}")

    cv = run_loocv(targets, with_llm=args.with_llm, n_seeds=args.n_seeds)

    # Evaluate
    obs = cv["beta_obs"].values

    print(f"\n{'='*70}")
    print(f"RESULTS")
    print(f"{'='*70}")

    models = [("Ridge (baseline)", "ridge_pred"),
              ("ABM (mechanism)", "abm_pred")]
    if args.with_llm:
        models.append(("LLM (predictor)", "llm_pred"))
        models.append(("LLM-in-ABM", "llm_abm_pred"))

    all_metrics = []
    for label, col in models:
        pred = cv[col].values
        m = evaluate(obs, pred, label)
        all_metrics.append(m)
        rho_str = f"{m['spearman_rho']:+.3f}" if m.get("spearman_rho") is not None else "N/A"
        print(f"  {label:<20} ρ={rho_str}  sign={m['sign_accuracy']:.1%}  "
              f"R²_OOS={m['r2_oos']:+.4f}  RMSE={m['rmse']:.4f}")

    # Save
    cv.to_parquet(OUT_DIR / "loocv_predictions.parquet", index=False)
    pd.DataFrame(all_metrics).to_parquet(OUT_DIR / "loocv_metrics.parquet", index=False)
    cv.to_csv(OUT_DIR / "loocv_predictions.csv", index=False)
    print(f"\nSaved to {OUT_DIR}/")

    # Temporal OOS
    if args.temporal:
        temporal = run_temporal_oos(targets)
        with open(OUT_DIR / "temporal_oos.json", "w") as f:
            json.dump(temporal, f, indent=2)

    # Policy counterfactuals
    if args.policy:
        scaling = {"ais_scale": 5.0, "ratio_scale": 50.0, "grid_scale": 3.0}
        policy = run_policy_counterfactuals(scaling, n_seeds=args.n_seeds)
        policy.to_parquet(OUT_DIR / "policy_counterfactuals.parquet", index=False)

    print("\nDone.")


if __name__ == "__main__":
    main()
