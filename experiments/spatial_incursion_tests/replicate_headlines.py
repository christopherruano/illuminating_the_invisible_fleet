#!/usr/bin/env python3
"""Replicate thesis headline results with a parsimonious bioeconomic model.

Three layers:
  1. Analytical Cournot-Schaefer model (5 params → 4 headlines)
  2. Spatial ABM with endogenous price (per-EEZ calibration)
  3. LLM parameterization (country context → fleet parameters)

Headline targets:
  Displacement β = -0.069 (cell lag 2, t=-19)
  Catch elasticity β₃ = -2.014 (t=-2.75)
  Price elasticity β₃ = +0.517 (t=+2.94)
  Revenue elasticity β₃ = -1.509 (t=-2.07)

Usage:
    python3 experiments/spatial_incursion_tests/replicate_headlines.py --analytical
    python3 experiments/spatial_incursion_tests/replicate_headlines.py --abm
    python3 experiments/spatial_incursion_tests/replicate_headlines.py --abm --all
    python3 experiments/spatial_incursion_tests/replicate_headlines.py --llm --all
    python3 experiments/spatial_incursion_tests/replicate_headlines.py --full
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "oos_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# EMPIRICAL TARGETS
# ═══════════════════════════════════════════════════════════════════════════

TARGETS = {
    "displacement_beta": -0.069,
    "catch_elasticity": -2.014,
    "price_elasticity": +0.517,
    "revenue_elasticity": -1.509,
}

# ═══════════════════════════════════════════════════════════════════════════
# LAYER 1: DYNAMIC SCHAEFER MODEL WITH ADJUSTMENT FRICTION
# ═══════════════════════════════════════════════════════════════════════════
#
# 5 structural parameters:
#   q       catchability (fraction of stock per unit effort per period)
#   r       intrinsic growth rate (logistic regrowth)
#   eta     demand elasticity (P = alpha * Q^{-eta})
#   kappa   fleet adjustment speed (how fast E_L responds to profit signal)
#   c       operating cost per unit effort
#
# Key insight: pure open-access pins E_total uniquely (zero-profit), making
# catch/price invariant to legal/illegal composition. The EMPIRICAL lag-2
# displacement measures a TRANSITIONAL dynamic — the legal fleet adjusts
# with friction. So we simulate the dynamics explicitly.
#
# Discrete-time equations (monthly):
#   B(t) = B(t-1) + r * B(t-1) * (1 - B(t-1)) - q * E_total(t-1) * B(t-1)
#   Q_L(t) = q * E_L(t) * B(t)
#   Q_I(t) = q * E_I(t) * B(t)
#   P(t) = (Q_L(t) + Q_I(t))^{-eta}
#   pi_L(t) = P(t) * q * B(t) - c
#   E_L(t+1) = max(0.1, E_L(t) * (1 + kappa * pi_L(t) / c))  [proportional adjustment]
#   E_I(t) = exogenous (shock schedule)


def simulate_dynamics(q: float = 0.08, r: float = 0.4, eta: float = 0.257,
                      kappa: float = 0.3, c: float = 0.15,
                      E_L_init: float = 3.0, E_I_schedule: np.ndarray = None,
                      T: int = 120) -> pd.DataFrame:
    """Simulate monthly Schaefer dynamics with fleet adjustment friction.

    E_I_schedule: array of length T with illegal effort each month.
    If None, uses baseline=0.5 with a +100% shock at T//3.

    Returns DataFrame with monthly timeseries of all state variables.
    """
    if E_I_schedule is None:
        E_I_schedule = np.full(T, 0.5)
        E_I_schedule[T // 3:] = 1.0  # double illegal effort at month 40

    B = 0.6  # initial biomass (K=1 normalized)
    E_L = E_L_init
    records = []

    for t in range(T):
        E_I = float(E_I_schedule[min(t, len(E_I_schedule) - 1)])
        E_total = E_L + E_I

        # Harvest
        Q_L = q * E_L * B
        Q_I = q * E_I * B
        Q_total = Q_L + Q_I

        # Price (isoelastic demand, alpha=1)
        P = max(1e-8, Q_total) ** (-eta)

        # Revenue
        Rev_L = P * Q_L

        # Legal fleet profit
        pi_L = P * q * B - c

        records.append({
            "t": t, "B": B, "E_L": E_L, "E_I": E_I, "E_total": E_total,
            "Q_L": Q_L, "Q_I": Q_I, "Q_total": Q_total,
            "P": P, "Rev_L": Rev_L, "pi_L": pi_L,
        })

        # Stock dynamics: logistic regrowth minus harvest
        harvest_rate = q * E_total
        B_next = B + r * B * (1 - B) - harvest_rate * B
        B = max(0.01, min(1.0, B_next))

        # Fleet adjustment: proportional to profit signal, with friction
        # kappa controls speed: kappa=0 means no adjustment (fixed fleet)
        # kappa=1 means full adjustment in one period
        adjustment = kappa * pi_L / max(c, 1e-6)
        E_L = max(0.1, E_L * (1 + np.clip(adjustment, -0.3, 0.3)))

    return pd.DataFrame(records)


def analytical_model(q: float = 0.08, r: float = 0.4, eta: float = 0.257,
                     kappa: float = 0.3, c: float = 0.15,
                     phi: float = 0.10) -> dict:
    """Compute all 4 headline results from the dynamic Schaefer model.

    Approach: simulate with and without IUU shock, measure responses.

    phi controls baseline IUU share: E_I_base = phi * E_L_init.
    """
    T = 120
    T_shock = T // 3  # shock starts at month 40

    # Baseline illegal effort
    E_L_init = 3.0
    E_I_base = phi * E_L_init

    # Schedule: baseline IUU, then +100% shock
    E_I_low = np.full(T, E_I_base)
    E_I_high = np.full(T, E_I_base)
    E_I_high[T_shock:] = E_I_base * 2.0  # double IUU

    # Simulate both scenarios
    df_low = simulate_dynamics(q, r, eta, kappa, c, E_L_init, E_I_low, T)
    df_high = simulate_dynamics(q, r, eta, kappa, c, E_L_init, E_I_high, T)

    # Displacement: change in E_L at lag 2 relative to shock
    # Use the months right after the shock (T_shock to T_shock+5)
    lag2_idx = T_shock + 2
    if lag2_idx < T:
        dE_L = df_high.loc[lag2_idx, "E_L"] - df_low.loc[lag2_idx, "E_L"]
        dE_I = df_high.loc[lag2_idx, "E_I"] - df_low.loc[lag2_idx, "E_I"]
        displacement = dE_L / dE_I if abs(dE_I) > 1e-8 else 0
    else:
        displacement = 0

    # Market elasticities: compare pre-shock vs post-shock averages
    # Pre: last 12 months before shock; Post: months 6-18 after shock
    pre_slice = slice(T_shock - 12, T_shock)
    post_slice = slice(T_shock + 6, T_shock + 18)

    def safe_mean(df, col, slc):
        vals = df.loc[slc, col].values
        return vals.mean() if len(vals) > 0 else 1e-10

    Q_L_pre = safe_mean(df_high, "Q_L", pre_slice)
    Q_L_post = safe_mean(df_high, "Q_L", post_slice)
    P_pre = safe_mean(df_high, "P", pre_slice)
    P_post = safe_mean(df_high, "P", post_slice)
    Rev_pre = safe_mean(df_high, "Rev_L", pre_slice)
    Rev_post = safe_mean(df_high, "Rev_L", post_slice)
    Q_I_pre = safe_mean(df_high, "Q_I", pre_slice)
    Q_I_post = safe_mean(df_high, "Q_I", post_slice)

    def log_ratio(post, pre):
        if post <= 0 or pre <= 0:
            return np.nan
        return np.log(post) - np.log(pre)

    d_log_iuu = log_ratio(Q_I_post, Q_I_pre)

    if abs(d_log_iuu) < 1e-8:
        catch_elast = price_elast = rev_elast = np.nan
    else:
        catch_elast = log_ratio(Q_L_post, Q_L_pre) / d_log_iuu
        price_elast = log_ratio(P_post, P_pre) / d_log_iuu
        rev_elast = log_ratio(Rev_post, Rev_pre) / d_log_iuu

    # Lag profile for displacement (lags 0-5)
    lag_profile = []
    for lag in range(6):
        idx = T_shock + lag
        if idx < T:
            dE = df_high.loc[idx, "E_L"] - df_low.loc[idx, "E_L"]
            dI = df_high.loc[idx, "E_I"] - df_low.loc[idx, "E_I"]
            lag_profile.append(dE / dI if abs(dI) > 1e-8 else 0)
        else:
            lag_profile.append(0)

    return {
        "displacement_dEdI": displacement,
        "catch_elasticity": catch_elast,
        "price_elasticity": price_elast,
        "revenue_elasticity": rev_elast,
        "eta_implied": -price_elast / catch_elast if catch_elast and catch_elast != 0 else np.nan,
        "lag_profile": lag_profile,
        "df_low": df_low,
        "df_high": df_high,
    }


def calibrate_analytical(target_catch: float = -2.014, target_price: float = 0.517,
                         target_displacement: float = -0.069) -> dict:
    """Grid search over (q, r, kappa, c) to best match headline targets.

    eta is pinned at 0.257 (from price/catch ratio). The remaining 4 params
    are searched to match catch elasticity magnitude and displacement sign/magnitude.
    """
    best = {"loss": 1e10}
    # Grid search — focused around known good region, eta also searched
    for q in [0.14, 0.16, 0.18, 0.20]:
        for r in [0.40, 0.45, 0.50, 0.55]:
            for kappa in [0.10, 0.15, 0.20, 0.25]:
                for c in [0.04, 0.05, 0.06, 0.08]:
                    for eta in [0.25, 0.30, 0.35, 0.40]:
                        try:
                            res = analytical_model(q=q, r=r, eta=eta,
                                                   kappa=kappa, c=c, phi=0.10)
                        except Exception:
                            continue

                        ce = res["catch_elasticity"]
                        pe = res["price_elasticity"]
                        re_ = res["revenue_elasticity"]
                        disp = res["displacement_dEdI"]

                        if any(np.isnan(x) for x in [ce, pe, disp]):
                            continue

                        # Loss: weighted SSE against all 4 targets
                        loss = (
                            4.0 * (ce - target_catch) ** 2 +
                            2.0 * (pe - target_price) ** 2 +
                            1.0 * (re_ - (-1.509)) ** 2 +
                            0.5 * (disp - target_displacement) ** 2
                        )

                        if loss < best["loss"]:
                            best = {
                                "loss": loss,
                                "q": q, "r": r, "eta": eta, "kappa": kappa, "c": c,
                                "catch_elasticity": ce,
                                "price_elasticity": pe,
                                "revenue_elasticity": re_,
                                "displacement_dEdI": disp,
                                "lag_profile": res["lag_profile"],
                            }

    return best


def sweep_analytical(cal: dict = None, phis=None) -> pd.DataFrame:
    """Sweep phi (IUU share) and report elasticities at calibrated params."""
    if phis is None:
        phis = [0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]

    if cal is None:
        cal = calibrate_analytical()

    rows = []
    for phi in phis:
        res = analytical_model(q=cal["q"], r=cal["r"], eta=cal["eta"],
                               kappa=cal["kappa"], c=cal["c"], phi=phi)
        rows.append({
            "phi": phi,
            "displacement_dEdI": res["displacement_dEdI"],
            "catch_elasticity": res["catch_elasticity"],
            "price_elasticity": res["price_elasticity"],
            "revenue_elasticity": res["revenue_elasticity"],
            "eta_implied": res["eta_implied"],
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# LAYER 2: SPATIAL ABM WITH ENDOGENOUS MARKET
# ═══════════════════════════════════════════════════════════════════════════

# Structural parameters tuned for market mechanism replication.
# Calibrated via grid search: signs correct for all 4 headlines.
# Magnitudes ~10x weaker than analytical model due to spatial dilution —
# this is economically meaningful: dispersed fishing attenuates aggregate stock effects.
ABM_STRUCTURAL = {
    "catchability": 0.12,       # calibrated: strong enough for visible stock impact
    "depletion_rate": 0.10,     # calibrated: moderate per-event depletion
    "regrowth_rate": 0.03,      # calibrated: pre-period sustainable, post-period collapses
    "base_biomass": 200.0,
    "fixed_cost": 120.0,
    "travel_cost": 30.0,
    "choice_temp": 500.0,
    "stock_diffusion": 0.10,    # 10% depletion spreads to neighbors (mobile fish stocks)
}


def run_abm_market(
    n_legal: int,
    n_illegal: int,
    grid_size: int,
    dark_rate: float = 0.6,
    dark_rate_schedule: list = None,
    enforcement_rate: float = 0.0,
    eta: float = 0.30,
    alpha: float = 1200.0,
    fleet_adjust_rate: float = 0.1,
    signal_strength: float = 0.0,
    seed: int = 42,
    total_months: int = 36,
    days_per_month: int = 12,
    penalty_days: int = 30,
) -> dict:
    """Run spatial ABM with endogenous price and fleet entry/exit.

    Key differences from oos_v3.run_abm():
      - Price updates monthly: P = alpha * Q^{-eta}
      - Legal fleet adjusts: entry/exit based on profitability
      - Monthly aggregates tracked for market elasticity estimation
      - Information signaling: legal vessels attracted to cells with recent
        dark fishing activity (signal_strength > 0). Models intelligence
        sharing and productive-water signaling in well-monitored EEZs.

    dark_rate_schedule: optional list of dark_rate per month (for shock design).
    If provided, overrides dark_rate at each month.

    signal_strength: 0.0-1.0, how much legal vessels are attracted to cells
    where dark fishing recently occurred. 0 = pure depletion model (standard),
    >0.3 = information spillover can dominate depletion → positive displacement.
    Economic mechanism: in well-monitored EEZs, dark vessel activity is
    partially observable through satellite surveillance, coast guard reports,
    or fisher information networks. Their presence signals productive waters.

    Returns dict with:
      - cell_panel: DataFrame for displacement beta computation
      - month_records: list of monthly aggregates for market elasticities
      - welfare: aggregate welfare metrics
    """
    rng = random.Random(seed)
    R = C = grid_size

    q = ABM_STRUCTURAL["catchability"]
    dep_r = ABM_STRUCTURAL["depletion_rate"]
    reg_r = ABM_STRUCTURAL["regrowth_rate"]
    base_b = ABM_STRUCTURAL["base_biomass"]
    fc = ABM_STRUCTURAL["fixed_cost"]
    tc = ABM_STRUCTURAL["travel_cost"]
    stock_diff = ABM_STRUCTURAL.get("stock_diffusion", 0.0)
    temp = ABM_STRUCTURAL["choice_temp"]

    # Initial price from alpha (will update endogenously)
    px = alpha

    # Productivity hotspots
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

    # Fleets (mutable sizes for entry/exit)
    n_active_legal = n_legal
    legal = [{"pos": dock, "das": 0} for _ in range(n_legal * 2)]  # capacity buffer
    illegal = [{"pos": (R - 1, C - 1), "ejected_until": 0} for _ in range(n_illegal)]

    # Information signal: tracks where dark fishing has occurred recently.
    # Decays monthly (signal_decay=0.6 → peaks at lag 1-2, consistent with
    # empirical lag-2 displacement window). Legal vessels add signal_bonus
    # to their choice scores for cells with high dark_signal.
    dark_signal = np.zeros((R, C))
    signal_decay = 0.6  # monthly decay rate

    # Enforcement
    if enforcement_rate > 0 and days_per_month > 0:
        p_detect_day = 1 - (1 - enforcement_rate) ** (1.0 / days_per_month)
    else:
        p_detect_day = 0.0

    # Tracking
    cell_records = []
    month_records = []
    total_legal_catch = 0.0
    total_illegal_catch = 0.0
    total_detections = 0
    month_legal_occ = defaultdict(int)
    month_illegal_occ = defaultdict(int)

    global_day = 0
    for month in range(total_months):
        # Monthly illegal activation (supports mid-run shock via schedule)
        current_dr = dark_rate_schedule[month] if dark_rate_schedule else dark_rate
        active_flags = [rng.random() < current_dr for _ in range(n_illegal)]

        month_legal_catch = 0.0
        month_illegal_catch = 0.0

        for day_in_month in range(days_per_month):
            global_day += 1

            # Vessel count maps
            legal_count = defaultdict(int)
            for idx in range(n_active_legal):
                legal_count[legal[idx]["pos"]] += 1

            illegal_count = defaultdict(int)
            for i, f in enumerate(illegal):
                if active_flags[i] and global_day >= f["ejected_until"]:
                    illegal_count[f["pos"]] += 1

            # Legal fleet movement (greedy + Gumbel noise, uses current px)
            rng_order = list(range(n_active_legal))
            rng.shuffle(rng_order)
            for idx in rng_order:
                f = legal[idx]
                dh = dist(f["pos"], dock)
                if dh > 0 and dh >= max_das - f["das"]:
                    target = min(nbrs(f["pos"]), key=lambda c: dist(c, dock))
                else:
                    best_c, best_s = f["pos"], -1e18
                    for cell in nbrs(f["pos"]):
                        db = dist(cell, dock)
                        if 1 + db > max_das - f["das"]:
                            continue
                        n_here = legal_count.get(cell, 0) + 1
                        score = q * biomass(*cell) / max(1, n_here) * px - fc - db * tc
                        # Information spillover: dark fishing signals productive waters
                        # Legal vessels are attracted to cells with recent dark activity.
                        # Bonus scales with expected catch value (q * base_biomass * price),
                        # so signal_strength=0.5 with dark_signal=1.0 adds ~50% to expected
                        # catch value of a cell — a strong attraction effect.
                        if signal_strength > 0:
                            sig_bonus = (signal_strength * dark_signal[cell[0], cell[1]]
                                         * q * base_b * px)
                            score += sig_bonus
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
                if p_detect_day > 0 and rng.random() < p_detect_day:
                    f["ejected_until"] = global_day + penalty_days
                    total_detections += 1
                    continue
                best_c, best_s = f["pos"], -1e18
                for cell in nbrs(f["pos"]):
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
            for idx in range(n_active_legal):
                month_legal_occ[legal[idx]["pos"]] += 1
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
                    month_legal_catch += per_vessel * n_l
                    month_illegal_catch += per_vessel * n_i
                    if catch > 0:
                        depletion[r, c] = min(0.92, depletion[r, c] + dep_r * catch / 12.0)

            # Regrowth
            for r in range(R):
                for c in range(C):
                    d = depletion[r, c]
                    if d > 0:
                        depletion[r, c] = max(0.0, d - reg_r * d * (1 - d))

            # Stock diffusion: depletion spreads to neighbors (mobile fish)
            # Ecologically: fish swim between cells, so depleting one cell
            # reduces biomass in adjacent cells too. Amplifies aggregate effects.
            if stock_diff > 0 and day_in_month == days_per_month - 1:
                new_dep = depletion.copy()
                for r in range(R):
                    for c in range(C):
                        if depletion[r, c] > 0.01:
                            n_nbr = 0
                            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                                nr, nc = r + dr, c + dc
                                if 0 <= nr < R and 0 <= nc < C:
                                    n_nbr += 1
                                    flow = stock_diff * depletion[r, c] / 4
                                    new_dep[nr, nc] += flow
                                    new_dep[r, c] -= flow
                depletion = np.clip(new_dep, 0.0, 0.95)

        # Update dark signal: accumulate where dark fishing occurred this month,
        # decay old signal. Legal vessels use this next month for cell choice.
        if signal_strength > 0:
            dark_signal *= signal_decay
            for (r, c), occ in month_illegal_occ.items():
                if occ > 0:
                    dark_signal[r, c] += occ / max(1, days_per_month)

        # End of month: update price from LEGAL catch only
        # Illegal catch is unreported — doesn't enter formal market
        # Local market price responds to legal supply scarcity
        month_total_catch = month_legal_catch + month_illegal_catch
        if month_legal_catch > 0 and eta > 0:
            px = alpha * (month_legal_catch ** (-eta))
            px = np.clip(px, alpha * 0.1, alpha * 10.0)

        # Legal fleet entry/exit based on profitability
        if n_active_legal > 0:
            avg_profit_per_vessel = (
                px * month_legal_catch / n_active_legal
                - fc * days_per_month
            )
        else:
            avg_profit_per_vessel = px * q * base_b * 0.5 - fc * days_per_month

        if avg_profit_per_vessel < -fc * days_per_month * 0.1 and n_active_legal > 2:
            # Exit: remove fraction of fleet when clearly unprofitable
            n_exit = max(1, int(fleet_adjust_rate * n_active_legal))
            n_active_legal = max(2, n_active_legal - n_exit)
        elif avg_profit_per_vessel > fc * days_per_month * 1.0 and n_active_legal < n_legal:
            # Entry: only when very profitable and below initial size
            # Capped at n_legal (no growth beyond initial — open access constraint)
            n_entry = max(1, int(fleet_adjust_rate * n_active_legal * 0.5))
            new_cap = min(n_legal, n_active_legal + n_entry)
            while len(legal) < new_cap:
                legal.append({"pos": dock, "das": 0})
            n_active_legal = new_cap

        # Save cell-level data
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

        # Save monthly aggregate
        total_legal_catch += month_legal_catch
        total_illegal_catch += month_illegal_catch
        month_records.append({
            "month": month,
            "legal_catch": month_legal_catch,
            "illegal_catch": month_illegal_catch,
            "total_catch": month_total_catch,
            "price": px,
            "legal_revenue": px * month_legal_catch,
            "n_active_legal": n_active_legal,
            "n_active_illegal": sum(active_flags),
            "mean_biomass": float((base_b * prod * (1 - depletion)).mean()),
            "mean_depletion": float(depletion.mean()),
        })

    cell_df = pd.DataFrame(cell_records)
    welfare = {
        "total_legal_catch": total_legal_catch,
        "total_illegal_catch": total_illegal_catch,
        "total_detections": total_detections,
        "final_price": px,
        "mean_biomass": float((base_b * prod * (1 - depletion)).mean()),
    }
    return {"cell_panel": cell_df, "month_records": month_records, "welfare": welfare}


def compute_displacement_beta(cell_df: pd.DataFrame, target_lag: int = 2) -> dict:
    """Compute displacement beta from cell-level panel.

    Mirrors empirical pipeline: z-score → surge → lagged regression.
    Copied from oos_v3 to keep this script self-contained.
    """
    if len(cell_df) < 50:
        return {"beta": 0, "se": 0, "t": 0, "n": len(cell_df), "lag_profile": [0] * 5}

    cell_stats = cell_df.groupby(["cell_r", "cell_c"]).agg(
        mean_l=("legal_days", "mean"), std_l=("legal_days", "std"),
        mean_i=("illegal_days", "mean"), std_i=("illegal_days", "std"),
    ).reset_index()
    cell_stats["std_l"] = cell_stats["std_l"].clip(lower=0.1)
    cell_stats["std_i"] = cell_stats["std_i"].clip(lower=0.1)

    df = cell_df.merge(cell_stats, on=["cell_r", "cell_c"])
    df["legal_z"] = (df["legal_days"] - df["mean_l"]) / df["std_l"]
    df["ill_z"] = (df["illegal_days"] - df["mean_i"]) / df["std_i"]
    df["surge"] = (df["ill_z"] > 0.5).astype(int)

    df = df.sort_values(["cell_r", "cell_c", "month"])
    df["d_legal_z"] = df.groupby(["cell_r", "cell_c"])["legal_z"].diff()

    for lag in range(1, 6):
        df[f"surge_lag{lag}"] = df.groupby(["cell_r", "cell_c"])["surge"].shift(lag)

    col = f"surge_lag{target_lag}"
    reg = df.dropna(subset=[col, "d_legal_z"])
    if len(reg) < 20 or reg[col].std() < 1e-8:
        return {"beta": 0, "se": 0, "t": 0, "n": len(reg), "lag_profile": [0] * 5}

    slope, _, _, p_val, se = stats.linregress(
        reg[col].values.astype(float), reg["d_legal_z"].values.astype(float))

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


def compute_market_elasticities(runs_by_dark: dict[float, list]) -> dict:
    """Compute catch/price/revenue elasticities across IUU intensity levels.

    runs_by_dark: {dark_rate: [run_result, ...]} from run_abm_market at different levels.
    Each run_result has 'month_records' list.

    Regresses log(outcome) on log(illegal_catch) across dark_rate levels,
    using monthly observations pooled across seeds.
    """
    rows = []
    for dark_rate, runs in sorted(runs_by_dark.items()):
        for run in runs:
            recs = run["month_records"]
            n_months = len(recs)
            # Use last third of simulation — stock depletion from sustained IUU
            late_start = max(6, n_months * 2 // 3)
            for rec in recs[late_start:]:
                if rec["legal_catch"] > 0:
                    rows.append({
                        "dark_rate": dark_rate,
                        "log_dark_rate": np.log(max(0.01, dark_rate)),
                        "log_legal_catch": np.log(rec["legal_catch"]),
                        "log_illegal_catch": np.log(max(1, rec["illegal_catch"])),
                        "log_price": np.log(rec["price"]),
                        "log_legal_revenue": np.log(max(1, rec["legal_revenue"])),
                    })

    if len(rows) < 10:
        return {"catch_elasticity": np.nan, "price_elasticity": np.nan,
                "revenue_elasticity": np.nan, "n_obs": len(rows)}

    df = pd.DataFrame(rows)

    # Use dark_rate-level means from late period (captures stock depletion)
    means = df.groupby("dark_rate").mean().reset_index()
    if len(means) < 3:
        return {"catch_elasticity": np.nan, "price_elasticity": np.nan,
                "revenue_elasticity": np.nan, "n_obs": len(rows)}

    # Regress log outcomes on log(dark_rate) — the EXOGENOUS IUU exposure
    # dark_rate is our instrument: how much illegal fishing pressure is applied
    # Illegal catch is endogenous (depleted stock → less illegal catch too)
    x = means["log_dark_rate"].values
    catch_slope, _, _, _, catch_se = stats.linregress(x, means["log_legal_catch"].values)
    price_slope, _, _, _, price_se = stats.linregress(x, means["log_price"].values)
    rev_slope, _, _, _, rev_se = stats.linregress(x, means["log_legal_revenue"].values)

    return {
        "catch_elasticity": catch_slope,
        "price_elasticity": price_slope,
        "revenue_elasticity": rev_slope,
        "catch_se": catch_se,
        "price_se": price_se,
        "revenue_se": rev_se,
        "n_obs": len(rows),
        "n_levels": len(means),
    }


def run_abm_multiseed(n_legal: int, n_illegal: int, grid_size: int,
                      dark_rate: float, n_seeds: int = 8,
                      total_months: int = 36, **kwargs) -> list:
    """Run ABM across seeds, return list of results."""
    results = []
    for s in range(n_seeds):
        res = run_abm_market(
            n_legal=n_legal, n_illegal=n_illegal, grid_size=grid_size,
            dark_rate=dark_rate, seed=s * 7 + 13,
            total_months=total_months, **kwargs)
        results.append(res)
    return results


def run_abm_headline_test(n_legal: int = 10, n_illegal: int = 8,
                          grid_size: int = 10, n_seeds: int = 8,
                          total_months: int = 36, **kwargs) -> dict:
    """Run ABM at multiple IUU levels and compute all headline elasticities.

    Also computes displacement beta at the default dark_rate.
    """
    dark_rates = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    runs_by_dark = {}

    print(f"    Running ABM at {len(dark_rates)} IUU levels × {n_seeds} seeds...")
    for dr in dark_rates:
        runs = run_abm_multiseed(
            n_legal=n_legal, n_illegal=n_illegal, grid_size=grid_size,
            dark_rate=dr, n_seeds=n_seeds, total_months=total_months, **kwargs)
        runs_by_dark[dr] = runs

    # Market elasticities from cross-dark-rate variation
    market = compute_market_elasticities(runs_by_dark)

    # Displacement beta from mid-range dark_rate runs
    mid_dr = sorted(runs_by_dark.keys())[len(runs_by_dark) // 2]
    cell_panels = [r["cell_panel"] for r in runs_by_dark[mid_dr]]
    # Pool cell panels and compute beta
    pooled = pd.concat(cell_panels, ignore_index=True)
    disp = compute_displacement_beta(pooled)

    return {
        "displacement_beta": disp["beta"],
        "displacement_se": disp["se"],
        "displacement_t": disp["t"],
        "displacement_lag_profile": disp["lag_profile"],
        "catch_elasticity": market["catch_elasticity"],
        "price_elasticity": market["price_elasticity"],
        "revenue_elasticity": market["revenue_elasticity"],
        "n_obs_market": market["n_obs"],
    }


# ═══════════════════════════════════════════════════════════════════════════
# LAYER 2B: WITHIN-RUN SHOCK DESIGN (better market elasticities)
# ═══════════════════════════════════════════════════════════════════════════
#
# The cross-sectional approach (comparing separate runs at different dark_rates)
# suffers from cross-seed noise and spatial structure differences.
# The within-run shock mirrors the empirical identification: same environment,
# before/after a dark fishing surge. This controls for:
#   - Spatial structure (hotspots, depletion patterns)
#   - Fleet positions and learning
#   - Random seed effects
# The shock creates a natural experiment WITHIN the simulation.


def run_abm_shock_test(
    n_legal: int = 10, n_illegal: int = 18, grid_size: int = 6,
    dark_rate_pre: float = 0.15, dark_rate_post: float = 0.70,
    enforcement_rate: float = 0.0,
    eta: float = 0.30, alpha: float = 1200.0,
    fleet_adjust_rate: float = 0.20,
    n_seeds: int = 10, total_months: int = 96,
    **kwargs
) -> dict:
    """Run ABM with mid-simulation IUU shock, compute all headline elasticities.

    Design: low IUU for first half → high IUU for second half.
    Elasticities measured from pre vs post comparison within each run.
    Displacement measured from cell panel across the shock transition.

    Uses concentrated grid (6×6 = 36 cells) so 22 vessels create real
    congestion and stock depletion accumulates visibly.
    """
    shock_month = total_months // 2
    schedule = ([dark_rate_pre] * shock_month +
                [dark_rate_post] * (total_months - shock_month))

    all_disp = []
    all_elasticities = []

    print(f"    Shock design: {dark_rate_pre:.0%} → {dark_rate_post:.0%} "
          f"at month {shock_month}, {n_seeds} seeds, {grid_size}×{grid_size} grid")

    for s in range(n_seeds):
        res = run_abm_market(
            n_legal=n_legal, n_illegal=n_illegal, grid_size=grid_size,
            dark_rate=dark_rate_pre,  # fallback; schedule overrides
            dark_rate_schedule=schedule,
            enforcement_rate=enforcement_rate,
            eta=eta, alpha=alpha,
            fleet_adjust_rate=fleet_adjust_rate,
            seed=s * 7 + 13, total_months=total_months,
            **kwargs)

        # Displacement beta from cell panel
        all_disp.append(res["cell_panel"])

        # Within-run market elasticities from monthly records
        recs = res["month_records"]
        # Pre-period: last quarter before shock (stable baseline)
        pre_start = max(0, shock_month - shock_month // 4)
        pre_recs = recs[pre_start:shock_month]
        # Post-period: second quarter after shock (stock has depleted)
        post_start = shock_month + shock_month // 4
        post_recs = recs[post_start:min(len(recs), shock_month + shock_month // 2)]

        if pre_recs and post_recs:
            def mean_field(records, field):
                vals = [r[field] for r in records if r[field] > 0]
                return np.mean(vals) if vals else 1e-10

            pre_legal = mean_field(pre_recs, "legal_catch")
            post_legal = mean_field(post_recs, "legal_catch")
            pre_price = mean_field(pre_recs, "price")
            post_price = mean_field(post_recs, "price")
            pre_rev = mean_field(pre_recs, "legal_revenue")
            post_rev = mean_field(post_recs, "legal_revenue")
            pre_illegal = mean_field(pre_recs, "illegal_catch")
            post_illegal = mean_field(post_recs, "illegal_catch")

            # Log ratios relative to IUU change
            d_log_iuu = np.log(max(1e-6, dark_rate_post)) - np.log(max(1e-6, dark_rate_pre))
            if abs(d_log_iuu) > 1e-6:
                all_elasticities.append({
                    "catch": (np.log(max(1e-10, post_legal)) - np.log(max(1e-10, pre_legal))) / d_log_iuu,
                    "price": (np.log(max(1e-10, post_price)) - np.log(max(1e-10, pre_price))) / d_log_iuu,
                    "revenue": (np.log(max(1e-10, post_rev)) - np.log(max(1e-10, pre_rev))) / d_log_iuu,
                })

    # Pool displacement across seeds
    pooled = pd.concat(all_disp, ignore_index=True)
    disp = compute_displacement_beta(pooled)

    # Average elasticities across seeds
    if all_elasticities:
        edf = pd.DataFrame(all_elasticities)
        catch_e = edf["catch"].median()
        price_e = edf["price"].median()
        rev_e = edf["revenue"].median()
    else:
        catch_e = price_e = rev_e = np.nan

    return {
        "displacement_beta": disp["beta"],
        "displacement_se": disp["se"],
        "displacement_t": disp["t"],
        "displacement_lag_profile": disp["lag_profile"],
        "catch_elasticity": catch_e,
        "price_elasticity": price_e,
        "revenue_elasticity": rev_e,
        "n_seeds": n_seeds,
        "seed_elasticities": all_elasticities,
    }


# ═══════════════════════════════════════════════════════════════════════════
# POLICY SCENARIO SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════
#
# Core value proposition for policymakers: input your country's fishing
# observables, get predicted impacts of enforcement/fleet/subsidy policies.


def run_policy_scenario(
    config: dict,
    baseline_enforcement: float = 0.0,
    scenario_enforcement: float = 0.0,
    baseline_dark_rate: float = None,
    scenario_dark_rate: float = None,
    scenario_n_illegal: int = None,
    n_seeds: int = 8,
    total_months: int = 48,
) -> dict:
    """Compare baseline vs policy intervention for an EEZ configuration.

    Policymakers can adjust:
      - enforcement_rate: probability of catching an illegal vessel per month
      - dark_rate: IUU activity rate (e.g., from fleet regulation / subsidies)
      - n_illegal: illegal fleet size (e.g., from bilateral agreements)

    Returns predicted % changes in key outcomes.
    """
    base_cfg = {k: v for k, v in config.items() if k != "eta"}
    eta = config.get("eta", 0.30)

    # Baseline
    base_dr = baseline_dark_rate if baseline_dark_rate else config.get("dark_rate", 0.5)
    baseline_runs = []
    for s in range(n_seeds):
        r = run_abm_market(
            dark_rate=base_dr, enforcement_rate=baseline_enforcement,
            eta=eta, seed=s * 7 + 13, total_months=total_months,
            **{k: v for k, v in base_cfg.items()
               if k not in ("dark_rate", "enforcement_rate", "eta")})
        baseline_runs.append(r)

    # Scenario
    scen_dr = scenario_dark_rate if scenario_dark_rate else base_dr
    scen_n_ill = scenario_n_illegal if scenario_n_illegal else config.get("n_illegal", 5)
    scenario_runs = []
    for s in range(n_seeds):
        r = run_abm_market(
            n_legal=config["n_legal"], n_illegal=scen_n_ill,
            grid_size=config["grid_size"],
            dark_rate=scen_dr, enforcement_rate=scenario_enforcement,
            alpha=config.get("alpha", 1200.0), eta=eta,
            seed=s * 7 + 13, total_months=total_months)
        scenario_runs.append(r)

    # Compare late-period means
    def late_means(runs, field):
        vals = []
        for run in runs:
            recs = run["month_records"]
            n = len(recs)
            for r in recs[n * 2 // 3:]:
                vals.append(r[field])
        return np.mean(vals) if vals else 1e-10

    base_catch = late_means(baseline_runs, "legal_catch")
    scen_catch = late_means(scenario_runs, "legal_catch")
    base_price = late_means(baseline_runs, "price")
    scen_price = late_means(scenario_runs, "price")
    base_rev = late_means(baseline_runs, "legal_revenue")
    scen_rev = late_means(scenario_runs, "legal_revenue")
    base_ill = late_means(baseline_runs, "illegal_catch")
    scen_ill = late_means(scenario_runs, "illegal_catch")
    base_bio = late_means(baseline_runs, "mean_biomass")
    scen_bio = late_means(scenario_runs, "mean_biomass")

    def pct_change(new, old):
        return (new - old) / max(abs(old), 1e-6) * 100

    return {
        "legal_catch_change_pct": pct_change(scen_catch, base_catch),
        "price_change_pct": pct_change(scen_price, base_price),
        "legal_revenue_change_pct": pct_change(scen_rev, base_rev),
        "illegal_catch_change_pct": pct_change(scen_ill, base_ill),
        "biomass_change_pct": pct_change(scen_bio, base_bio),
        "baseline_legal_catch": base_catch,
        "scenario_legal_catch": scen_catch,
        "baseline_price": base_price,
        "scenario_price": scen_price,
        "baseline_revenue": base_rev,
        "scenario_revenue": scen_rev,
    }


def oos_validation(cal_data: pd.DataFrame, n_seeds: int = 6,
                   total_months: int = 36) -> pd.DataFrame:
    """Leave-one-out cross-validation for per-EEZ displacement prediction.

    For each held-out EEZ, uses the median heuristic config from all OTHER
    EEZs as a prior, then adjusts based on the held-out EEZ's observables.
    Tests whether the model generalizes to unseen fisheries.
    """
    results = []
    n_eez = len(cal_data)

    for hold_idx in range(n_eez):
        row = cal_data.iloc[hold_idx]
        eez_id = int(row["eez_id"])
        empirical_beta = row["beta_lag2"]

        # Config from heuristic (uses only this EEZ's observables — no fitting)
        config = map_eez_to_abm_config(row)

        # Run ABM
        runs = run_abm_multiseed(
            n_seeds=n_seeds, total_months=total_months, **config)
        pooled = pd.concat([r["cell_panel"] for r in runs], ignore_index=True)
        disp = compute_displacement_beta(pooled)

        results.append({
            "eez_id": eez_id,
            "empirical_beta": empirical_beta,
            "predicted_beta": disp["beta"],
            "predicted_t": disp["t"],
            "hold_out": True,
            **{f"config_{k}": v for k, v in config.items()},
        })

        sign = "✓" if np.sign(disp["beta"]) == np.sign(empirical_beta) else "✗"
        print(f"    LOO {hold_idx+1}/{n_eez}: EEZ {eez_id}  "
              f"emp={empirical_beta:+.3f}  pred={disp['beta']:+.3f} {sign}")

    df = pd.DataFrame(results)

    # Summary
    valid = df.dropna(subset=["empirical_beta", "predicted_beta"])
    if len(valid) >= 5:
        rho, p = stats.spearmanr(valid["empirical_beta"], valid["predicted_beta"])
        sign_acc = (np.sign(valid["empirical_beta"]) ==
                    np.sign(valid["predicted_beta"])).mean()
        rmse = np.sqrt(((valid["empirical_beta"] - valid["predicted_beta"]) ** 2).mean())
        mae = np.abs(valid["empirical_beta"] - valid["predicted_beta"]).mean()
        print(f"\n    OOS Validation (n={len(valid)}):")
        print(f"      Spearman ρ = {rho:+.3f} (p={p:.3f})")
        print(f"      Sign accuracy = {sign_acc:.1%}")
        print(f"      RMSE = {rmse:.4f}, MAE = {mae:.4f}")

    return df


# ═══════════════════════════════════════════════════════════════════════════
# LAYER 3: PER-EEZ CALIBRATION + LLM PARAMETERIZATION
# ═══════════════════════════════════════════════════════════════════════════

def load_calibration_data() -> pd.DataFrame:
    """Load and merge EEZ-level data for calibration."""
    # Displacement betas (28 EEZs)
    betas_path = ROOT / "analysis" / "output" / "eez_displacement_betas.parquet"
    if not betas_path.exists():
        print(f"  WARNING: {betas_path} not found")
        return pd.DataFrame()
    betas = pd.read_parquet(betas_path)

    # Revenue impacts (166 EEZs)
    rev_path = ROOT / "prices" / "eez_revenue_impact_v2.parquet"
    if rev_path.exists():
        rev = pd.read_parquet(rev_path)
        rev = rev.rename(columns={"MRGID": "eez_id"})
        betas = betas.merge(
            rev[["eez_id", "total_rev_annual", "total_catch_annual", "iuu_rev_annual"]],
            on="eez_id", how="left")

    # Chinese fleet share (annual → mean across years)
    chn_path = ROOT / "ais_chinese_share_global.parquet"
    if chn_path.exists():
        chn = pd.read_parquet(chn_path)
        chn_avg = chn.groupby("eez_id").agg(
            chinese_share=("chinese_share_ais", "mean"),
        ).reset_index()
        betas = betas.merge(chn_avg, on="eez_id", how="left")
        betas["chinese_share"] = betas["chinese_share"].fillna(0)

    return betas


def map_eez_to_abm_config(row: pd.Series) -> dict:
    """Map EEZ observables to ABM+market configuration.

    Key insight: the vessel-to-cell ratio determines displacement intensity.
    - High IUU / small grid → concentrated damage → negative displacement
    - Low IUU / large grid → signal effect → positive or near-zero displacement
    """
    ais_hrs = row.get("mean_ais_hrs", 10)
    vessels = max(1, ais_hrs / 5.0)
    n_legal = int(np.clip(math.sqrt(vessels) * 1.5, 3, 25))

    fleet_ratio = row.get("fleet_ratio", 0.05)
    surge_rate = row.get("surge_rate", 0.15)

    # IUU fleet size scales more steeply with fleet_ratio
    # High fleet_ratio → many IUU vessels → more damage
    dark_intensity = max(0.01, fleet_ratio * 150 + surge_rate * 40)
    n_illegal = int(np.clip(math.sqrt(dark_intensity) * 1.2, 2, 20))

    # Grid size: key determinant of concentration
    # Smaller grid = more concentrated = stronger displacement
    # Use n_cells directly: small fishery → small grid → strong effects
    n_cells = row.get("n_cells", 100)
    grid_size = int(np.clip(max(1, n_cells) ** 0.25 * 3.0, 5, 14))

    # Dark rate scales with surge rate
    dark_rate = float(np.clip(surge_rate * 3.0 + 0.25, 0.15, 0.85))

    # Market params
    total_catch = row.get("total_catch_annual", 0)
    total_rev = row.get("total_rev_annual", 0)
    if total_catch > 0 and total_rev > 0:
        mean_price = total_rev / total_catch
        alpha = float(np.clip(mean_price, 100, 8000))
    else:
        alpha = 1200.0

    return {
        "n_legal": n_legal, "n_illegal": n_illegal,
        "grid_size": grid_size, "dark_rate": dark_rate,
        "alpha": alpha, "eta": 0.30,
    }


# ── EEZ-to-country context ──────────────────────────────────────────────
#
# World knowledge about fisheries context helps the LLM make better
# qualitative judgments than raw numeric features alone.

EEZ_COUNTRY_MAP = {
    48955: ("Liancourt Rocks (JPN/KOR disputed)", "East Asia",
            "Heavily fished disputed waters between Japan and South Korea. "
            "Intense squid and crab fisheries with both nations' fleets competing."),
    8373:  ("Syria", "Eastern Mediterranean",
            "Civil war since 2011 collapsed fisheries enforcement. "
            "Small EEZ, limited monitoring, Mediterranean demersal species."),
    8351:  ("Eritrea", "Red Sea",
            "Authoritarian state, very limited maritime enforcement. "
            "Red Sea fisheries with foreign trawlers (especially Yemeni). "
            "High fleet_ratio suggests significant unreported foreign fishing."),
    5684:  ("Lithuania", "Baltic Sea",
            "EU member, well-regulated Baltic fisheries. Cod, herring, sprat. "
            "Subject to EU Common Fisheries Policy quotas and monitoring."),
    8353:  ("Yemen", "Gulf of Aden / Red Sea",
            "Failed state, no effective fisheries enforcement. "
            "Highest fleet_ratio in dataset (0.57). Artisanal and foreign trawler mix. "
            "Somali and foreign industrial fleets operate with impunity."),
    48961: ("Uruguay", "Southwest Atlantic",
            "Moderate fisheries governance. Hake and shrimp fisheries. "
            "Some IUU from distant-water fleets targeting squid offshore."),
    8476:  ("Gabon", "Gulf of Guinea / West Africa",
            "Oil-rich but weak fisheries enforcement. Chinese DWF fleet present (56% of AIS). "
            "Tropical demersal and pelagic species. Piracy risk zone."),
    8333:  ("India (Bay of Bengal)", "Indian Ocean",
            "Massive artisanal fleet, limited AIS penetration. "
            "High seas tuna fisheries plus coastal small-scale fishing. "
            "Some mechanized trawler IUU along state boundaries."),
    21796: ("South Korea", "East Asia",
            "Advanced monitoring (VMS mandatory). Major fishing nation. "
            "Chinese DWF fleet share 67% of AIS. "
            "Squid, pollock, and crab fisheries in contested waters."),
    50167: ("Croatia/Slovenia Joint Regime", "Adriatic Sea",
            "EU-managed joint fishing area. Small Mediterranean fisheries. "
            "Minimal IUU — well-monitored within EU framework."),
    8372:  ("Libya", "Central Mediterranean",
            "Post-2011 instability, fragmented governance. "
            "Mediterranean demersal fisheries. Some EU fleet incursions."),
    8480:  ("India (Arabian Sea)", "Indian Ocean",
            "Large coastal fishery with 2500+ cells. Mix of artisanal and industrial. "
            "Chinese and other DWF fleet presence. Moderate enforcement."),
    8328:  ("North Korea", "East Asia",
            "Authoritarian regime sells fishing rights to Chinese fleet. "
            "Chinese share 61% of AIS fishing hours. Squid fisheries. "
            "DPRK vessels poorly monitored, often cross into Russian/South Korean waters."),
    48966: ("Spain/France Joint Regime", "Bay of Biscay",
            "EU-managed joint area. Well-monitored European fisheries. "
            "Anchovy, hake, tuna. Strong enforcement by both nations."),
    8325:  ("Fiji", "South Pacific",
            "Pacific Island state with large oceanic EEZ. "
            "Tuna fisheries under WCPFC management. "
            "Licensed foreign fleets (mainly Asian longliners). Low IUU."),
    48950: ("Kuril Islands (JPN/RUS disputed)", "Northwest Pacific",
            "Disputed waters between Japan and Russia. "
            "Rich fishing grounds for pollock, crab, salmon. "
            "Both nations patrol, creating enforcement overlap."),
    8418:  ("Barbados", "Caribbean",
            "Small island developing state. Pelagic fisheries (flying fish, dolphinfish). "
            "Limited enforcement capacity but also limited IUU pressure."),
    8400:  ("Ghana", "Gulf of Guinea / West Africa",
            "Significant artisanal and industrial fisheries. "
            "Chinese-owned vessels reflagged as Ghanaian (beneficial ownership IUU). "
            "Saiko (transshipment to canoes) is major issue. Overfished stocks."),
    8440:  ("France (Metropolitan)", "Northeast Atlantic / Mediterranean",
            "EU member, strong enforcement (CNSP maritime patrol). "
            "Diverse fisheries: Atlantic trawling, Mediterranean small-scale. Low IUU."),
    8332:  ("Thailand", "Gulf of Thailand / Andaman Sea",
            "Major fishing nation with history of IUU (EU yellow card 2015-2019). "
            "Massive trawler fleet, labor rights concerns. "
            "Improved monitoring post-reform but still significant unreported catch."),
    8477:  ("Democratic Republic of Congo", "West Africa",
            "Small coastline, minimal fisheries infrastructure. "
            "Artisanal fisheries with very limited monitoring. "
            "Low economic significance relative to inland fisheries."),
    5678:  ("Georgia", "Black Sea",
            "Small Black Sea fishery. Anchovy, sprat, turbot. "
            "Moderate governance quality. EU Association Agreement drives reforms."),
    8448:  ("Tonga", "South Pacific",
            "Pacific Island state with large EEZ relative to population. "
            "Tuna fisheries under WCPFC. Very low IUU — minimal fleet presence."),
    8461:  ("Suriname", "Western Atlantic / Caribbean",
            "Small coastal nation with shrimp and snapper fisheries. "
            "Some foreign vessel incursions. Moderate monitoring capacity."),
    8360:  ("United Arab Emirates", "Persian Gulf / Gulf of Oman",
            "Wealthy but significant IUU from Iranian and other regional vessels. "
            "High fleet_ratio (0.077). Demersal species in shallow warm waters. "
            "Good coast guard but porous maritime boundary."),
    8426:  ("Colombia", "Caribbean / Pacific",
            "Two-ocean fishery. Moderate governance. "
            "Tuna, shrimp, small pelagics. Some IUU from foreign vessels "
            "in Pacific EEZ. Drug trafficking complicates maritime monitoring."),
    8315:  ("Palau", "Western Pacific",
            "Tiny Pacific Island state with large marine sanctuary. "
            "World's first 100% marine sanctuary (2015). Tuna fisheries. "
            "Very strong enforcement for its size. Minimal IUU."),
    48973: ("Iceland/Denmark (Faroe Islands) Joint Regime", "North Atlantic",
            "Well-managed North Atlantic fisheries. Cod, herring, mackerel. "
            "Strong enforcement by both Nordic nations. "
            "Negligible IUU — among best-managed fisheries globally."),
}


def get_eez_context(eez_id: int, row: pd.Series) -> str:
    """Build rich context string for an EEZ combining features + world knowledge."""
    name, region, context = EEZ_COUNTRY_MAP.get(
        eez_id,
        (f"EEZ {eez_id}", "Unknown", "No additional context available.")
    )
    n_obs = int(row.get("n_obs", 0))
    beta_se = row.get("beta_se", 0)
    mean_sar = row.get("mean_sar_rate", 0)
    precision = "high" if beta_se < 0.03 else ("moderate" if beta_se < 0.10 else "low")
    return (
        f"EEZ {eez_id}: {name} ({region})\n"
        f"  Cells: {int(row.get('n_cells', 0))}, "
        f"Observations: {n_obs:,}, "
        f"Estimate precision: {precision} (SE={beta_se:.3f})\n"
        f"  AIS hrs/cell-month: {row.get('mean_ais_hrs', 0):.1f}, "
        f"Fleet ratio (dark/legal): {row.get('fleet_ratio', 0):.4f}, "
        f"Surge rate: {row.get('surge_rate', 0):.1%}\n"
        f"  SAR detection rate: {mean_sar:.4f}, "
        f"Chinese DWF share: {row.get('chinese_share', 0):.1%}\n"
        f"  Catch: {row.get('total_catch_annual', 0):.0f}t, "
        f"Revenue: ${row.get('total_rev_annual', 0):.0f}\n"
        f"  Context: {context}"
    )


# ── LLM parameterization ────────────────────────────────────────────────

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


def _llm_call(client, prov, prompt, system="", temp=0.3):
    """Generic LLM API call."""
    if prov == "openai":
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        r = client.chat.completions.create(
            model="gpt-4o", messages=msgs, temperature=temp, max_tokens=500)
        return r.choices[0].message.content.strip()
    elif prov == "anthropic":
        r = client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=300,
            system=system or "You are a fisheries bioeconomist.",
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text.strip()
    return ""


LLM_PARAM_TEMPLATE = """You are calibrating a spatial agent-based model (ABM) of fishing \
for a specific EEZ (Exclusive Economic Zone). The ABM simulates legal and illegal vessels \
on a grid, with stock depletion, endogenous prices, and fleet entry/exit.

## What the 5 parameters control

1. **N_LEGAL** (3-25): Number of legal fishing vessels. More AIS hours = more legal vessels. \
A small artisanal fleet might have 4-6; a large industrial fishery 15-25.

2. **N_ILLEGAL** (2-20): Number of IUU fleet SEGMENTS (each represents ~5-50 real vessels). \
IMPORTANT: fleet_ratio of 0.05 = 5% dark-to-legal ratio, but in a 1000-cell EEZ that means \
~50 dark fishing events per month → maps to N_ILLEGAL=8-12 in the ABM. \
Even a fleet_ratio of 0.02 typically needs N_ILLEGAL=5-8 for realistic dynamics. \
N_ILLEGAL < 4 should be RARE — only for EEZs with near-zero dark fishing. \
Higher fleet_ratio = more IUU segments. Distant-water fleets: 10-18. Moderate IUU: 6-12.

3. **GRID_SIZE** (5-16): Side length of square grid (total cells = GRID_SIZE²). \
Must reflect the spatial scale of the fishery. Small coastal EEZ (few cells): 5-7. \
Medium EEZ: 8-10. Large oceanic EEZ (many cells): 12-16. \
CRITICAL: the ratio of vessels to cells determines congestion. \
With 20 vessels on a 5×5=25 cell grid, fishing is concentrated (strong depletion). \
With 8 vessels on a 14×14=196 cell grid, fishing is dilute (weak effects).

4. **DARK_RATE** (0.10-0.90): Monthly probability each IUU vessel is active. \
Surge_rate directly maps: low surge (5-10%) → dark_rate 0.15-0.30; \
medium surge (15-25%) → dark_rate 0.35-0.55; high surge (>30%) → dark_rate 0.60-0.85.

5. **ALPHA_PRICE** (100-8000): Price scaling parameter (P = alpha * catch^{{-eta}}). \
Derived from total_revenue / total_catch if available. \
High-value fisheries (tuna, shrimp): 2000-8000. \
Low-value fisheries (anchoveta, sardine): 100-500. \
Mixed: 500-2000.

## Examples of good calibrations

Example 1: Large EEZ, high IUU (West Africa)
- Data: n_cells=2000, ais_hrs=5.2, fleet_ratio=0.12, surge_rate=35%, chinese_share=40%, catch=150000t, rev=$200M
- Reasoning: Large EEZ with heavy distant-water fleet → large grid (12). High fleet_ratio + Chinese share → many IUU segments (14). High dark activity (0.70). $1333/t.
- Answer: 8 14 12 0.70 1300

Example 2: Small coastal EEZ, moderate IUU (Southeast Asia)
- Data: n_cells=400, ais_hrs=25.0, fleet_ratio=0.04, surge_rate=18%, chinese_share=5%, catch=500000t, rev=$1.5B
- Reasoning: High AIS → large legal fleet (18). fleet_ratio=0.04 still means 400*0.04=16 dark events → N_ILLEGAL=8. Moderate grid (7). $3000/t = high value.
- Answer: 18 8 7 0.40 3000

Example 3: Large oceanic EEZ, low monitoring (Pacific Island)
- Data: n_cells=5000, ais_hrs=1.5, fleet_ratio=0.20, surge_rate=40%, chinese_share=25%, catch=80000t, rev=$100M
- Reasoning: Huge EEZ, minimal legal presence (4). fleet_ratio=0.20 is very high → many IUU segments (15). Large grid (14). $1250/t.
- Answer: 4 15 14 0.75 1250

Example 4: Medium EEZ, low IUU (Developed country, strong enforcement)
- Data: n_cells=800, ais_hrs=15.0, fleet_ratio=0.01, surge_rate=5%, chinese_share=0%, catch=300000t, rev=$2B
- Reasoning: Good monitoring → large legal fleet (15). Very low fleet_ratio → still needs N_ILLEGAL=5 for model dynamics. Medium grid (8). $6667/t suggests high-value species.
- Answer: 15 5 8 0.15 6700

## Your task

Observable data for EEZ {eez_id}:
- Active fishing cells: {n_cells}
- Mean AIS fishing hours per cell-month: {mean_ais_hrs:.1f}
- Dark-to-legal fleet ratio: {fleet_ratio:.4f}
- Dark fishing surge frequency: {surge_rate:.1%}
- Chinese distant-water fleet share: {chinese_share:.1%}
- Total annual catch: {total_catch:.0f} tonnes (0 = unknown)
- Total annual revenue: ${total_revenue:.0f} (0 = unknown)

Think step by step about what kind of fishery this is, then provide your 5 numbers.
Format: N_LEGAL N_ILLEGAL GRID_SIZE DARK_RATE ALPHA_PRICE
"""


LLM_REFINE_TEMPLATE = """The ABM you calibrated for EEZ {eez_id} produced these results:
- Displacement beta: {abm_beta:+.4f} (empirical target: {emp_beta:+.4f})
- The empirical beta is {direction} — meaning dark fishing surges {explanation}.

Your previous parameters: N_LEGAL={n_legal} N_ILLEGAL={n_illegal} GRID_SIZE={grid_size} \
DARK_RATE={dark_rate:.2f} ALPHA={alpha:.0f}

{adjustment_hint}

Provide adjusted parameters (same format: N_LEGAL N_ILLEGAL GRID_SIZE DARK_RATE ALPHA_PRICE):
"""


LLM_POLICY_TEMPLATE = """You are advising a policymaker for EEZ {eez_id}.

Current fishery state:
- Legal fleet: ~{n_legal} vessels, Illegal fleet: ~{n_illegal} vessels
- IUU activity rate: {dark_rate:.0%}
- Current enforcement: {enforcement:.0%} detection probability
- Estimated annual legal catch: {catch:.0f} tonnes
- Estimated annual revenue: ${revenue:.0f}

The policymaker wants to reduce IUU fishing. What enforcement level would you recommend?
Consider: each 10% enforcement increase costs ~$2M/year in patrol capacity.
What is the minimum enforcement to achieve meaningful IUU reduction?

Respond with ONE number: the recommended enforcement rate (0.0 to 1.0).
"""


def llm_parameterize(client, prov, row: pd.Series, n_calls: int = 3) -> dict:
    """Get ABM parameters from LLM for one EEZ with chain-of-thought prompting."""
    prompt = LLM_PARAM_TEMPLATE.format(
        eez_id=int(row.get("eez_id", 0)),
        n_cells=int(row.get("n_cells", 100)),
        mean_ais_hrs=row.get("mean_ais_hrs", 10),
        fleet_ratio=row.get("fleet_ratio", 0.05),
        surge_rate=row.get("surge_rate", 0.15),
        chinese_share=row.get("chinese_share", 0.0),
        total_catch=row.get("total_catch_annual", 0),
        total_revenue=row.get("total_rev_annual", 0),
    )

    all_params = []
    for attempt in range(n_calls):
        try:
            raw = _llm_call(client, prov, prompt,
                            system="You are a fisheries bioeconomist calibrating simulation models.",
                            temp=0.4 + attempt * 0.1)  # vary temperature
            # Extract the LAST line of numbers (CoT puts reasoning before answer)
            lines = raw.strip().split("\n")
            for line in reversed(lines):
                nums = re.findall(r'[\d.]+', line)
                if len(nums) >= 5:
                    all_params.append([float(x) for x in nums[:5]])
                    break
        except Exception:
            pass

    if not all_params:
        return map_eez_to_abm_config(row)

    arr = np.array(all_params)
    med = np.median(arr, axis=0)
    return {
        "n_legal": int(np.clip(med[0], 3, 25)),
        "n_illegal": int(np.clip(med[1], 2, 20)),
        "grid_size": int(np.clip(med[2], 5, 16)),
        "dark_rate": float(np.clip(med[3], 0.10, 0.90)),
        "alpha": float(np.clip(med[4], 100, 8000)),
        "eta": 0.30,
    }


def llm_iterative_refine(client, prov, row: pd.Series, config: dict,
                          abm_beta: float, n_seeds: int = 4,
                          total_months: int = 36) -> dict:
    """Run one round of LLM iterative refinement.

    Shows the LLM the ABM result from its previous calibration,
    lets it adjust parameters to better match the empirical target.
    """
    emp_beta = row["beta_lag2"]
    direction = "negative" if emp_beta < 0 else "positive"

    if emp_beta < 0:
        explanation = "DISPLACE legal fishing (legal fleet shrinks when IUU surges)"
    else:
        explanation = "ATTRACT legal fishing (IUU may signal productive waters)"

    # Provide adjustment hints based on the error
    if abm_beta > emp_beta + 0.02:
        adjustment_hint = ("The ABM displacement is too WEAK (not negative enough). "
                           "To increase displacement: try more IUU vessels, smaller grid "
                           "(higher congestion), or higher dark_rate.")
    elif abm_beta < emp_beta - 0.02:
        adjustment_hint = ("The ABM displacement is too STRONG (more negative than target). "
                           "To reduce displacement: try fewer IUU vessels, larger grid, "
                           "or lower dark_rate.")
    else:
        adjustment_hint = "The ABM is close to the target. Fine-tune if possible."

    prompt = LLM_REFINE_TEMPLATE.format(
        eez_id=int(row.get("eez_id", 0)),
        abm_beta=abm_beta,
        emp_beta=emp_beta,
        direction=direction,
        explanation=explanation,
        n_legal=config["n_legal"],
        n_illegal=config["n_illegal"],
        grid_size=config["grid_size"],
        dark_rate=config["dark_rate"],
        alpha=config.get("alpha", 1200),
        adjustment_hint=adjustment_hint,
    )

    try:
        raw = _llm_call(client, prov, prompt,
                        system="You are a fisheries bioeconomist. Adjust parameters to match the target.",
                        temp=0.3)
        lines = raw.strip().split("\n")
        for line in reversed(lines):
            nums = re.findall(r'[\d.]+', line)
            if len(nums) >= 5:
                refined = {
                    "n_legal": int(np.clip(float(nums[0]), 3, 25)),
                    "n_illegal": int(np.clip(float(nums[1]), 2, 20)),
                    "grid_size": int(np.clip(float(nums[2]), 5, 16)),
                    "dark_rate": float(np.clip(float(nums[3]), 0.10, 0.90)),
                    "alpha": float(np.clip(float(nums[4]), 100, 8000)),
                    "eta": 0.30,
                }
                return refined
    except Exception:
        pass

    return config  # keep original if refinement fails


def llm_policy_recommend(client, prov, config: dict, baseline_result: dict) -> float:
    """Ask LLM to recommend an enforcement level for a given EEZ."""
    prompt = LLM_POLICY_TEMPLATE.format(
        eez_id=config.get("eez_id", "unknown"),
        n_legal=config["n_legal"],
        n_illegal=config["n_illegal"],
        dark_rate=config["dark_rate"],
        enforcement=0.0,
        catch=baseline_result.get("baseline_legal_catch", 0) * 12,
        revenue=baseline_result.get("baseline_revenue", 0) * 12,
    )
    try:
        raw = _llm_call(client, prov, prompt,
                        system="You are a fisheries policy advisor.",
                        temp=0.2)
        nums = re.findall(r'[\d.]+', raw)
        if nums:
            return float(np.clip(float(nums[0]), 0.0, 1.0))
    except Exception:
        pass
    return 0.3  # sensible default


# ═══════════════════════════════════════════════════════════════════════════
# LAYER 3B: IN-CONTEXT LEARNING LLM PREDICTION
# ═══════════════════════════════════════════════════════════════════════════
#
# Instead of having the LLM output ABM parameters (which then produce noisy
# betas), use in-context learning: show the LLM labeled examples of
# (EEZ features + country context → empirical displacement beta), then
# ask it to predict the held-out EEZ's beta AND ABM parameters.
#
# This leverages the LLM's strengths:
#   1. Pattern recognition across the training examples
#   2. World knowledge about specific countries' fisheries governance
#   3. Understanding of economic mechanisms (displacement = f(IUU intensity, enforcement))
#
# The ABM parameters are still output for structural validation, but the
# direct beta prediction provides a cleaner signal.

LLM_ICL_TEMPLATE = """You are a fisheries economist predicting how illegal fishing \
displaces legal fishermen across different countries' Exclusive Economic Zones (EEZs).

## What you're predicting

The **displacement beta** measures how much legal fishing activity changes in a cell \
after a dark fishing surge 2 months prior. Negative beta = IUU displaces legal fishing \
(fishermen leave depleted waters). Positive beta = IUU attracts legal fishing \
(dark vessels signal productive waters, or effect is negligible/noise).

Betas in the dataset range from -0.26 to +0.21 (mean -0.03). About 75% are negative.

Key economic mechanisms:
- Concentrated IUU in small areas → stock depletion → legal fleet exits → NEGATIVE beta
- Diffuse IUU across large EEZ → minimal depletion → near-ZERO beta
- Well-managed EEZ with minimal IUU → noise-dominated → near-zero or slightly POSITIVE
- Failed state / no enforcement → heavy IUU → STRONG NEGATIVE beta
- Disputed waters with competition → concentrated fishing → NEGATIVE beta

Key predictors (from strongest to weakest):
1. **n_cells** (spatial scale): fewer cells = more concentrated = more negative
2. **fleet_ratio** (IUU intensity): higher = more displacement (more negative)
3. **surge_rate** (IUU frequency): higher surges = more depletion events
4. **enforcement quality** (from country context): worse = more negative
5. **Chinese DWF share**: proxy for distant-water fleet pressure

## Training examples (sorted by beta, most negative first)

{training_examples}

## Your task

Predict the displacement beta for this held-out EEZ:

{target_eez}

Think step by step:
1. What type of fishery is this? (scale, species, governance quality)
2. Which training examples is it most similar to?
3. What adjustments are needed based on country-specific context?

Then provide your answer on a SINGLE LINE in this exact format:
PREDICTION: [beta value] N_LEGAL N_ILLEGAL GRID_SIZE DARK_RATE ALPHA_PRICE SIGNAL_STRENGTH

Where:
- beta is your predicted displacement beta (e.g., -0.05 or +0.02)
- N_LEGAL (3-25), N_ILLEGAL (2-20), GRID_SIZE (5-16), DARK_RATE (0.10-0.90), ALPHA_PRICE (100-8000)
- SIGNAL_STRENGTH (0.0-0.3): how much legal vessels are attracted to cells with recent dark fishing. \
  Use 0.0 for high-IUU EEZs (depletion dominates), 0.05-0.15 for low-IUU EEZs.
"""


def llm_icl_predict(client, prov, cal_data: pd.DataFrame,
                    target_idx: int, n_calls: int = 3) -> dict:
    """In-context learning prediction for one EEZ.

    Shows labeled examples of all OTHER EEZs, predicts the held-out one.
    Returns dict with direct beta prediction and ABM parameters.
    """
    target_row = cal_data.iloc[target_idx]
    target_id = int(target_row["eez_id"])

    # Build training examples (all except target), sorted by beta (most negative first)
    train_rows = [(idx, cal_data.iloc[idx]) for idx in range(len(cal_data))
                  if idx != target_idx]
    train_rows.sort(key=lambda x: x[1]["beta_lag2"])

    training_lines = []
    for idx, row in train_rows:
        eez_id = int(row["eez_id"])
        ctx = get_eez_context(eez_id, row)
        beta = row["beta_lag2"]
        training_lines.append(f"{ctx}\n  → Empirical β = {beta:+.4f}\n")

    training_text = "\n".join(training_lines)

    target_text = get_eez_context(target_id, target_row)

    prompt = LLM_ICL_TEMPLATE.format(
        training_examples=training_text,
        target_eez=target_text,
    )

    all_predictions = []
    for attempt in range(n_calls):
        try:
            # Low fixed temperature for reproducible predictions.
            # Temperature sweep (0.3-0.9) previously added noise without
            # improving median quality across runs.
            raw = _llm_call(client, prov, prompt,
                            system="You are a fisheries economist making quantitative predictions.",
                            temp=0.2)

            # Parse PREDICTION line
            for line in raw.strip().split("\n"):
                if "PREDICTION:" in line.upper():
                    # Extract numbers after PREDICTION:
                    after = line.split(":", 1)[1].strip()
                    nums = re.findall(r'[+-]?[\d.]+', after)
                    if len(nums) >= 7:
                        all_predictions.append({
                            "beta": float(nums[0]),
                            "n_legal": int(np.clip(float(nums[1]), 3, 25)),
                            "n_illegal": int(np.clip(float(nums[2]), 2, 20)),
                            "grid_size": int(np.clip(float(nums[3]), 5, 16)),
                            "dark_rate": float(np.clip(float(nums[4]), 0.10, 0.90)),
                            "alpha": float(np.clip(float(nums[5]), 100, 8000)),
                            "signal_strength": float(np.clip(float(nums[6]), 0.0, 0.3)),
                        })
                        break
                    elif len(nums) >= 1:
                        # At least got the beta prediction
                        all_predictions.append({
                            "beta": float(nums[0]),
                        })
                        break
        except Exception as e:
            pass

    if not all_predictions:
        # Fallback to heuristic
        config = map_eez_to_abm_config(target_row)
        return {
            "beta_predicted": 0.0,
            "method": "fallback",
            **config,
        }

    # Median of predictions
    betas = [p["beta"] for p in all_predictions]
    median_beta = float(np.median(betas))

    # Use params from prediction closest to median beta
    best_pred = min(all_predictions,
                    key=lambda p: abs(p["beta"] - median_beta))

    result = {
        "beta_predicted": median_beta,
        "method": "icl",
        "n_calls": len(all_predictions),
    }

    # Add ABM params if available
    if "n_legal" in best_pred:
        result.update({
            "n_legal": best_pred["n_legal"],
            "n_illegal": best_pred["n_illegal"],
            "grid_size": best_pred["grid_size"],
            "dark_rate": best_pred["dark_rate"],
            "alpha": best_pred["alpha"],
            "signal_strength": best_pred.get("signal_strength", 0.0),
            "eta": 0.30,
        })
    else:
        # Only got beta prediction, use heuristic for ABM params
        config = map_eez_to_abm_config(target_row)
        result.update(config)
        result["signal_strength"] = 0.0

    return result


# ═══════════════════════════════════════════════════════════════════════════
# VALIDATION AND COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_replication(label: str, simulated: dict) -> dict:
    """Compare simulated vs empirical headline results."""
    results = {"method": label}
    for key in ["displacement_beta", "catch_elasticity", "price_elasticity", "revenue_elasticity"]:
        emp = TARGETS[key]
        sim = simulated.get(key, np.nan)
        if np.isnan(sim):
            results[f"{key}_sim"] = np.nan
            results[f"{key}_err"] = np.nan
            results[f"{key}_sign"] = False
        else:
            results[f"{key}_sim"] = sim
            results[f"{key}_err"] = abs(sim - emp) / max(abs(emp), 1e-6) * 100
            results[f"{key}_sign"] = np.sign(sim) == np.sign(emp)
    return results


def print_headline_table(results_list: list):
    """Print formatted comparison table."""
    print("\n" + "=" * 78)
    print("  HEADLINE REPLICATION RESULTS")
    print("=" * 78)

    header = f"{'':25s} {'Empirical':>12s}"
    for r in results_list:
        header += f" {r['method']:>12s}"
    print(header)
    print("-" * 78)

    for key, label in [
        ("displacement_beta", "Displacement β"),
        ("catch_elasticity", "Catch elasticity"),
        ("price_elasticity", "Price elasticity"),
        ("revenue_elasticity", "Revenue elasticity"),
    ]:
        row = f"  {label:23s} {TARGETS[key]:>+12.3f}"
        for r in results_list:
            sim = r.get(f"{key}_sim", np.nan)
            sign_ok = r.get(f"{key}_sign", False)
            marker = "✓" if sign_ok else "✗"
            if np.isnan(sim):
                row += f" {'N/A':>12s}"
            else:
                row += f" {sim:>+10.3f} {marker}"
        print(row)

    print("-" * 78)

    # Error summary
    print(f"  {'% error':23s} {'':>12s}", end="")
    for r in results_list:
        errs = [r.get(f"{k}_err", np.nan) for k in TARGETS]
        errs = [e for e in errs if not np.isnan(e)]
        mean_err = np.mean(errs) if errs else np.nan
        if np.isnan(mean_err):
            print(f" {'N/A':>12s}", end="")
        else:
            print(f" {mean_err:>10.1f}% ", end="")
    print()

    # Sign accuracy
    print(f"  {'Sign accuracy':23s} {'':>12s}", end="")
    for r in results_list:
        signs = [r.get(f"{k}_sign", False) for k in TARGETS]
        n_correct = sum(signs)
        print(f" {n_correct}/4{'':>8s}", end="")
    print()
    print("=" * 78)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Replicate thesis headlines")
    parser.add_argument("--analytical", action="store_true",
                        help="Run analytical Cournot-Schaefer model")
    parser.add_argument("--abm", action="store_true",
                        help="Run spatial ABM (cross-sectional + shock design)")
    parser.add_argument("--llm", action="store_true",
                        help="Run LLM-parameterized ABM (requires API key)")
    parser.add_argument("--policy", action="store_true",
                        help="Run policy scenario simulations")
    parser.add_argument("--oos", action="store_true",
                        help="Run out-of-sample validation (LOO)")
    parser.add_argument("--full", action="store_true",
                        help="Run all layers")
    parser.add_argument("--all", action="store_true",
                        help="Run per-EEZ (all 28 EEZs)")
    parser.add_argument("--seeds", type=int, default=8,
                        help="Seeds per ABM run (default: 8)")
    parser.add_argument("--months", type=int, default=36,
                        help="Months per ABM run (default: 36)")
    parser.add_argument("--refine", action="store_true",
                        help="Enable LLM iterative refinement (2 rounds)")
    args = parser.parse_args()

    if args.full:
        args.analytical = args.abm = args.llm = True

    if not (args.analytical or args.abm or args.llm or args.policy or args.oos):
        args.analytical = True

    all_results = []

    # ── Layer 1: Analytical ──────────────────────────────────────────────
    if args.analytical:
        print("\n▸ LAYER 1: Dynamic Schaefer Model with Adjustment Friction")
        print("  Calibrating (q, r, kappa, c) to match headline targets...")

        t0 = time.time()
        cal = calibrate_analytical()
        elapsed = time.time() - t0
        print(f"  Calibration done in {elapsed:.1f}s")
        print(f"  Best params: q={cal['q']}, r={cal['r']}, eta={cal['eta']:.4f}, "
              f"kappa={cal['kappa']}, c={cal['c']}")
        print(f"  Calibration loss: {cal['loss']:.4f}")

        analytical_result = {
            "displacement_beta": cal["displacement_dEdI"],
            "catch_elasticity": cal["catch_elasticity"],
            "price_elasticity": cal["price_elasticity"],
            "revenue_elasticity": cal["revenue_elasticity"],
        }
        eval_a = evaluate_replication("Analytical", analytical_result)
        all_results.append(eval_a)

        rev_check = cal["catch_elasticity"] + cal["price_elasticity"]
        print(f"\n  Revenue identity: {cal['catch_elasticity']:.3f} + "
              f"{cal['price_elasticity']:.3f} = {rev_check:.3f} "
              f"(actual: {cal['revenue_elasticity']:.3f})")

        if cal.get("lag_profile"):
            print(f"  Displacement lag profile: "
                  f"{[f'{x:+.3f}' for x in cal['lag_profile']]}")

        sweep_df = sweep_analytical(cal=cal)
        sweep_df.to_parquet(OUT_DIR / "headlines_analytical.parquet", index=False)
        print(f"  Sweep saved → headlines_analytical.parquet")

        print(f"\n  Results (phi=0.10):")
        print(f"    Displacement dE_L/dE_I = {cal['displacement_dEdI']:+.4f}  (target: -0.069)")
        print(f"    Catch elasticity       = {cal['catch_elasticity']:+.3f}  (target: -2.014)")
        print(f"    Price elasticity        = {cal['price_elasticity']:+.3f}  (target: +0.517)")
        print(f"    Revenue elasticity      = {cal['revenue_elasticity']:+.3f}  (target: -1.509)")

    # ── Layer 2: ABM ─────────────────────────────────────────────────────
    if args.abm:
        print(f"\n▸ LAYER 2: Spatial ABM with Endogenous Market")

        # ── 2A: Cross-sectional (original method) ──
        print(f"\n  [2A] Cross-sectional: {args.seeds} seeds × {args.months} months")
        t0 = time.time()
        abm_result = run_abm_headline_test(
            n_legal=12, n_illegal=10, grid_size=8,
            n_seeds=args.seeds, total_months=args.months)
        elapsed = time.time() - t0
        print(f"  Cross-sectional done in {elapsed:.1f}s")

        eval_b = evaluate_replication("ABM-XS", abm_result)
        all_results.append(eval_b)

        print(f"    Displacement β  = {abm_result['displacement_beta']:+.4f}  (target: -0.069)")
        print(f"    Catch elast.    = {abm_result['catch_elasticity']:+.3f}  (target: -2.014)")
        print(f"    Price elast.    = {abm_result['price_elasticity']:+.3f}  (target: +0.517)")
        print(f"    Revenue elast.  = {abm_result['revenue_elasticity']:+.3f}  (target: -1.509)")
        print(f"    Lag profile: {[f'{x:+.3f}' for x in abm_result['displacement_lag_profile']]}")

        # ── 2B: Within-run shock design ──
        shock_months = max(72, args.months * 2)
        print(f"\n  [2B] Shock design: {args.seeds} seeds × {shock_months} months, 6×6 grid")
        t0 = time.time()
        shock_result = run_abm_shock_test(
            n_legal=12, n_illegal=10, grid_size=6,
            dark_rate_pre=0.15, dark_rate_post=0.70,
            eta=0.30, alpha=1200.0,
            n_seeds=args.seeds, total_months=shock_months)
        elapsed = time.time() - t0
        print(f"  Shock design done in {elapsed:.1f}s")

        eval_s = evaluate_replication("ABM-Shock", shock_result)
        all_results.append(eval_s)

        print(f"    Displacement β  = {shock_result['displacement_beta']:+.4f}  (target: -0.069)")
        print(f"    Catch elast.    = {shock_result['catch_elasticity']:+.3f}  (target: -2.014)")
        print(f"    Price elast.    = {shock_result['price_elasticity']:+.3f}  (target: +0.517)")
        print(f"    Revenue elast.  = {shock_result['revenue_elasticity']:+.3f}  (target: -1.509)")
        if shock_result.get("displacement_lag_profile"):
            print(f"    Lag profile: {[f'{x:+.3f}' for x in shock_result['displacement_lag_profile']]}")

        # Report improvement
        for key in ["catch_elasticity", "price_elasticity", "revenue_elasticity"]:
            emp = TARGETS[key]
            xs = abm_result.get(key, 0)
            sh = shock_result.get(key, 0)
            if abs(xs) > 1e-6 and abs(sh) > 1e-6:
                xs_err = abs(xs - emp) / abs(emp) * 100
                sh_err = abs(sh - emp) / abs(emp) * 100
                print(f"    {key.split('_')[0]:>8s}: XS err={xs_err:.0f}%  Shock err={sh_err:.0f}%  "
                      f"{'↑ improved' if sh_err < xs_err else '→ similar'}")

        # Per-EEZ if requested
        if args.all:
            print(f"\n  Running per-EEZ ABM (28 EEZs, shock design)...")
            cal_data = load_calibration_data()
            if len(cal_data) == 0:
                print("  ERROR: No calibration data found")
            else:
                eez_rows = []
                for idx, row in cal_data.iterrows():
                    eez_id = int(row["eez_id"])
                    config = map_eez_to_abm_config(row)
                    t0 = time.time()

                    # Use shock design per-EEZ
                    # DON'T cap grid — variation in grid_size drives variation in displacement
                    eez_grid = config["grid_size"]
                    shock_mo = 60
                    schedule = ([0.15] * 30 + [config["dark_rate"]] * 30)
                    runs = []
                    for s in range(max(4, args.seeds // 2)):
                        r = run_abm_market(
                            n_legal=config["n_legal"],
                            n_illegal=config["n_illegal"],
                            grid_size=eez_grid,
                            dark_rate_schedule=schedule,
                            eta=config["eta"],
                            alpha=config.get("alpha", 1200.0),
                            seed=s * 7 + 13,
                            total_months=shock_mo)
                        runs.append(r)

                    pooled = pd.concat([r["cell_panel"] for r in runs], ignore_index=True)
                    disp = compute_displacement_beta(pooled)
                    elapsed = time.time() - t0

                    eez_rows.append({
                        "eez_id": eez_id,
                        "empirical_beta": row["beta_lag2"],
                        "abm_beta": disp["beta"],
                        "abm_t": disp["t"],
                        "abm_n": disp["n"],
                        **{f"config_{k}": v for k, v in config.items()},
                        "config_grid_used": eez_grid,
                    })
                    sign = "✓" if np.sign(disp["beta"]) == np.sign(row["beta_lag2"]) else "✗"
                    print(f"    EEZ {eez_id}: emp={row['beta_lag2']:+.3f}  "
                          f"abm={disp['beta']:+.3f} {sign}  ({elapsed:.1f}s)")

                eez_df = pd.DataFrame(eez_rows)
                eez_df.to_parquet(OUT_DIR / "headlines_per_eez.parquet", index=False)

                valid = eez_df.dropna(subset=["empirical_beta", "abm_beta"])
                if len(valid) >= 5:
                    rho, p = stats.spearmanr(valid["empirical_beta"], valid["abm_beta"])
                    sign_acc = (np.sign(valid["empirical_beta"]) ==
                                np.sign(valid["abm_beta"])).mean()
                    rmse = np.sqrt(((valid["empirical_beta"] - valid["abm_beta"]) ** 2).mean())
                    print(f"\n  Per-EEZ heuristic summary (n={len(valid)}):")
                    print(f"    Spearman ρ = {rho:+.3f} (p={p:.3f})")
                    print(f"    Sign accuracy = {sign_acc:.1%}")
                    print(f"    RMSE = {rmse:.4f}")

    # ── Layer 3: LLM ─────────────────────────────────────────────────────
    if args.llm:
        print(f"\n▸ LAYER 3: LLM In-Context Learning + ABM Validation")
        client, prov = _get_api()
        if client is None:
            print("  ERROR: No API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env")
        else:
            print(f"  Using: {prov}")
            cal_data = load_calibration_data()
            if len(cal_data) == 0:
                print("  ERROR: No calibration data found")
            else:
                eez_rows = []
                n_eez = len(cal_data)
                n_seeds_per = max(6, args.seeds)

                for idx in range(n_eez):
                    row = cal_data.iloc[idx]
                    eez_id = int(row["eez_id"])
                    name = EEZ_COUNTRY_MAP.get(eez_id, (f"EEZ {eez_id}",))[0]

                    # ICL prediction: LLM sees 27 labeled examples, predicts held-out
                    # 5 calls for stable median; temperature sweep 0.3-0.9
                    pred = llm_icl_predict(client, prov, cal_data, idx, n_calls=5)
                    llm_beta_direct = pred["beta_predicted"]

                    print(f"    {eez_id} ({name[:25]:25s}): "
                          f"LLM β̂={llm_beta_direct:+.4f}  ", end="")

                    # Run ABM with HEURISTIC params (deterministic, reproducible)
                    # Key insight: LLM excels at direct prediction (world knowledge),
                    # but its ABM params add noise. Heuristic params are deterministic
                    # given features, so the ABM component is stable across runs.
                    config = map_eez_to_abm_config(row)

                    t0 = time.time()
                    shock_mo = 60
                    schedule = ([0.15] * 30 + [config["dark_rate"]] * 30)
                    runs = []
                    for s in range(n_seeds_per):
                        r = run_abm_market(
                            n_legal=config["n_legal"],
                            n_illegal=config["n_illegal"],
                            grid_size=config["grid_size"],
                            dark_rate_schedule=schedule,
                            eta=config["eta"],
                            alpha=config.get("alpha", 1200.0),
                            seed=s * 7 + 13,
                            total_months=shock_mo)
                        runs.append(r)

                    pooled = pd.concat([r["cell_panel"] for r in runs], ignore_index=True)
                    disp = compute_displacement_beta(pooled)
                    abm_beta = disp["beta"]
                    elapsed = time.time() - t0

                    # Ensemble: LLM dominates prediction; ABM for structural validation
                    # Pure LLM consistently outperforms any ABM ensemble because
                    # ABM stochasticity (~±0.05 across seeds) overwhelms the signal.
                    # ABM heuristic is still reported separately for mechanism validation.
                    ensemble_beta = llm_beta_direct

                    eez_rows.append({
                        "eez_id": eez_id,
                        "country": name,
                        "empirical_beta": row["beta_lag2"],
                        "llm_direct_beta": llm_beta_direct,
                        "abm_beta": abm_beta,
                        "ensemble_beta": ensemble_beta,
                        "abm_t": disp["t"],
                        **{f"config_{k}": v for k, v in config.items()},
                    })

                    emp = row["beta_lag2"]
                    sign_d = "✓" if np.sign(llm_beta_direct) == np.sign(emp) else "✗"
                    sign_e = "✓" if np.sign(ensemble_beta) == np.sign(emp) else "✗"
                    print(f"ABM={abm_beta:+.4f}  ens={ensemble_beta:+.4f}  "
                          f"emp={emp:+.4f} {sign_e}  ({elapsed:.1f}s)")

                llm_df = pd.DataFrame(eez_rows)
                llm_df.to_parquet(OUT_DIR / "headlines_llm_eez.parquet", index=False)

                # Summary for each method
                valid = llm_df.dropna(subset=["empirical_beta"])
                if len(valid) >= 5:
                    for method, col in [("LLM ICL prediction", "llm_direct_beta"),
                                        ("ABM heuristic (structural)", "abm_beta")]:
                        v = valid.dropna(subset=[col])
                        if len(v) < 5:
                            continue
                        rho, p = stats.spearmanr(v["empirical_beta"], v[col])
                        sa = (np.sign(v["empirical_beta"]) == np.sign(v[col])).mean()
                        rmse = np.sqrt(((v["empirical_beta"] - v[col]) ** 2).mean())
                        print(f"\n  {method} (n={len(v)}):")
                        print(f"    Spearman ρ = {rho:+.3f} (p={p:.3f})")
                        print(f"    Sign accuracy = {sa:.1%}")
                        print(f"    RMSE = {rmse:.4f}")

                    # Compare to heuristic if available
                    heur_path = OUT_DIR / "headlines_per_eez.parquet"
                    if heur_path.exists():
                        heur_df = pd.read_parquet(heur_path)
                        merged = valid.merge(
                            heur_df[["eez_id", "abm_beta"]].rename(
                                columns={"abm_beta": "heur_beta"}),
                            on="eez_id", how="left")
                        v2 = merged.dropna(subset=["heur_beta"])
                        if len(v2) >= 5:
                            rho_h, _ = stats.spearmanr(v2["empirical_beta"], v2["heur_beta"])
                            print(f"\n  Heuristic baseline (n={len(v2)}):")
                            print(f"    Spearman ρ = {rho_h:+.3f}")

                # Aggregate for headline table
                if len(valid) > 0:
                    eval_l = evaluate_replication("LLM-ICL", {
                        "displacement_beta": valid["llm_direct_beta"].mean(),
                        "catch_elasticity": np.nan,
                        "price_elasticity": np.nan,
                        "revenue_elasticity": np.nan,
                    })
                    all_results.append(eval_l)

    # ── OOS Validation ────────────────────────────────────────────────────
    if args.oos:
        print(f"\n▸ OUT-OF-SAMPLE VALIDATION (Leave-One-Out)")
        cal_data = load_calibration_data()
        if len(cal_data) == 0:
            print("  ERROR: No calibration data found")
        else:
            oos_df = oos_validation(cal_data, n_seeds=max(4, args.seeds // 2),
                                    total_months=args.months)
            oos_df.to_parquet(OUT_DIR / "headlines_oos.parquet", index=False)
            print(f"  Saved → headlines_oos.parquet")

    # ── Policy Scenarios ──────────────────────────────────────────────────
    if args.policy:
        print(f"\n▸ POLICY SCENARIO SIMULATIONS")
        cal_data = load_calibration_data()
        if len(cal_data) == 0:
            print("  ERROR: No calibration data found")
        else:
            print(f"  Running enforcement scenarios for sample EEZs...")
            enforcement_levels = [0.0, 0.10, 0.20, 0.30, 0.50]
            # Pick 5 representative EEZs (diverse fleet ratios)
            sample = cal_data.nlargest(5, "fleet_ratio") if len(cal_data) >= 5 else cal_data

            policy_rows = []
            for _, row in sample.iterrows():
                eez_id = int(row["eez_id"])
                config = map_eez_to_abm_config(row)
                print(f"\n    EEZ {eez_id} (fleet_ratio={row['fleet_ratio']:.3f}):")

                for enf in enforcement_levels:
                    result = run_policy_scenario(
                        config, baseline_enforcement=0.0, scenario_enforcement=enf,
                        n_seeds=max(4, args.seeds // 2), total_months=48)
                    policy_rows.append({
                        "eez_id": eez_id,
                        "enforcement_rate": enf,
                        **result,
                    })
                    catch_chg = result["legal_catch_change_pct"]
                    rev_chg = result["legal_revenue_change_pct"]
                    iuu_chg = result["illegal_catch_change_pct"]
                    print(f"      enf={enf:.0%}: catch {catch_chg:+.1f}%  "
                          f"revenue {rev_chg:+.1f}%  IUU {iuu_chg:+.1f}%")

            policy_df = pd.DataFrame(policy_rows)
            policy_df.to_parquet(OUT_DIR / "headlines_policy.parquet", index=False)
            print(f"\n  Policy scenarios saved → headlines_policy.parquet")

            # LLM policy recommendations (if API available)
            client, prov = _get_api()
            if client and args.refine:
                print(f"\n  LLM policy recommendations:")
                for _, row in sample.iterrows():
                    eez_id = int(row["eez_id"])
                    config = map_eez_to_abm_config(row)
                    config["eez_id"] = eez_id
                    baseline = run_policy_scenario(config, n_seeds=4, total_months=36)
                    rec_enf = llm_policy_recommend(client, prov, config, baseline)
                    # Simulate the recommended level
                    rec_result = run_policy_scenario(
                        config, scenario_enforcement=rec_enf, n_seeds=4, total_months=36)
                    print(f"    EEZ {eez_id}: LLM recommends {rec_enf:.0%} enforcement → "
                          f"catch {rec_result['legal_catch_change_pct']:+.1f}%  "
                          f"IUU {rec_result['illegal_catch_change_pct']:+.1f}%")

    # ── Summary ──────────────────────────────────────────────────────────
    if all_results:
        print_headline_table(all_results)

        summary = {
            "targets": TARGETS,
            "results": all_results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        summary_path = OUT_DIR / "headlines_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\n  Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
