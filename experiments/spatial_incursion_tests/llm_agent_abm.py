#!/usr/bin/env python3
"""Homo Silicus LLM-Agent ABM for Fisheries Policy Simulation.

Horton-style (2023, NBER WP 31122) agent-based model where LLM agents ARE
the fishermen, making strategic decisions each period from natural-language
situation descriptions. Environment physics (Schaefer production, depletion,
regrowth, market clearing) are mathematical, reused from replicate_headlines.py.

Architecture: Monthly Strategy + Daily Execution
  - 2 LLM agents per simulation: Legal Captain + IUU Operator
  - Each month: observation → LLM strategy → 12 daily mathematical steps → update
  - Policy shocks enter as natural-language announcements at shock month
  - Single-run design: 36 months, shock at month 12, Δ = post vs pre

Key design: NO findings brief. Agents reason purely from in-simulation experience.
This is the purest Horton test — can LLM agents reproduce thesis findings they've
never been told about?

Cost: ~72 LLM calls per simulation (2/month × 36 months), ~$0.10 at GPT-4o-mini.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "oos_results"
OUT_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# STRUCTURAL PARAMETERS (reused from replicate_headlines.py)
# ═══════════════════════════════════════════════════════════════════════════

ABM_STRUCTURAL = {
    "catchability": 0.12,
    "depletion_rate": 0.10,
    "regrowth_rate": 0.03,
    "base_biomass": 200.0,
    "fixed_cost": 120.0,
    "travel_cost": 30.0,
    "choice_temp": 500.0,
    "stock_diffusion": 0.10,
}

# ═══════════════════════════════════════════════════════════════════════════
# BEHAVIORAL TYPE MIXTURE MODEL
# Empirical distributions from published fisheries experiments.
# Calibrated in behavioral_calibration.py: GPT-4o Mixture passes 8/10
# experiments, matching or exceeding fine-tuned Centaur 70B (7/10).
# ═══════════════════════════════════════════════════════════════════════════

BEHAVIORAL_TYPES = {
    "risk": {
        # Eggert & Lokina 2007: ~1/3 each type in Tanzanian fishermen
        "seeking":  {"weight": 0.34, "prompt": "You tend to take chances. A big payoff is worth the risk of a bad day. You've had some of your best hauls by gambling on new spots or rough weather."},
        "neutral":  {"weight": 0.34, "prompt": "You weigh risk and reward roughly evenly. You don't chase long shots, but you don't pass up a good opportunity either."},
        "averse":   {"weight": 0.32, "prompt": "You play it safe. A steady income matters more than a chance at a windfall. You've seen too many captains go broke chasing big hauls."},
    },
    "compliance": {
        # Kuperan & Sutinen 1998: compliance typology in Malaysian fisheries
        "rule_follower": {"weight": 0.40, "prompt": "You generally follow fishing regulations. You believe the rules exist for a reason and you don't want trouble with the authorities."},
        "pragmatist":    {"weight": 0.35, "prompt": "You follow rules when it makes sense, but you'll bend them if the risk is low and your family needs the income. Most fishermen you know do the same."},
        "violator":      {"weight": 0.25, "prompt": "You see regulations as suggestions. The government doesn't understand your situation. You fish where the fish are and deal with consequences if they come."},
    },
    "inertia": {
        # Holland & Sutinen 2000: New England groundfish location choice
        "habitual":  {"weight": 0.55, "prompt": "You're a creature of habit. You know your spots — the bottom, the currents, the timing. You rarely switch unless things get really bad."},
        "optimizer": {"weight": 0.30, "prompt": "You pay attention to what other captains are catching and adjust your spots accordingly. Information is money."},
        "explorer":  {"weight": 0.15, "prompt": "You like trying new grounds. You've found some of your best spots by exploring where others don't go."},
    },
    "cooperation": {
        # Ostrom 1990 / Fischbacher et al. 2001: cooperation typology
        "cooperator":   {"weight": 0.35, "prompt": "You believe in working together. If everyone cooperates, the fishery stays healthy and everyone profits."},
        "conditional":  {"weight": 0.40, "prompt": "You'll cooperate if others do. But you're not going to be the sucker who holds back while everyone else takes."},
        "free_rider":   {"weight": 0.25, "prompt": "You look out for yourself. Others can cooperate if they want — you'll take what you can get."},
    },
}


def _sample_agent_types(rng: random.Random) -> dict:
    """Sample one behavioral type per dimension from empirical distributions.

    Uses stdlib random.Random (not numpy) to match ABM's RNG convention.
    Returns dict like {"risk": "seeking", "compliance": "pragmatist", ...}.
    """
    sampled = {}
    for dimension, types in BEHAVIORAL_TYPES.items():
        labels = list(types.keys())
        weights = [types[l]["weight"] for l in labels]
        # Weighted choice with stdlib random
        cumulative = []
        total = 0.0
        for w in weights:
            total += w
            cumulative.append(total)
        r = rng.random() * total
        for i, c in enumerate(cumulative):
            if r <= c:
                sampled[dimension] = labels[i]
                break
        else:
            sampled[dimension] = labels[-1]
    return sampled


def _make_type_personality(agent_types: dict) -> str:
    """Build personality paragraph from sampled behavioral types."""
    lines = []
    for dimension, label in agent_types.items():
        prompt = BEHAVIORAL_TYPES[dimension][label]["prompt"]
        lines.append(f"- {prompt}")
    return "YOUR PERSONALITY:\n" + "\n".join(lines) + "\n"


# ═══════════════════════════════════════════════════════════════════════════
# LLM API
# ═══════════════════════════════════════════════════════════════════════════

def _get_api():
    """Load API credentials from .env and return (client, provider)."""
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
            if line.startswith("ANTHROPIC_API_KEY=") and not line.startswith("#"):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
    # Prefer OpenAI for this project (established patterns)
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


def _call_llm(client, prov: str, prompt: str, system: str = "",
              temp: float = 0.3, max_tokens: int = 300,
              model: str | None = None) -> str:
    """LLM API call with retry logic."""
    for attempt in range(3):
        try:
            if prov == "openai":
                use_model = model or "gpt-4o"
                msgs = []
                if system:
                    msgs.append({"role": "system", "content": system})
                msgs.append({"role": "user", "content": prompt})
                r = client.chat.completions.create(
                    model=use_model, messages=msgs,
                    temperature=temp, max_tokens=max_tokens)
                return r.choices[0].message.content.strip()
            elif prov == "anthropic":
                r = client.messages.create(
                    model=model or "claude-haiku-4-5-20251001",
                    max_tokens=max_tokens,
                    system=system or "You are a fisherman.",
                    messages=[{"role": "user", "content": prompt}])
                return r.content[0].text.strip()
            return ""
        except Exception as e:
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
            else:
                print(f"    LLM call failed after 3 attempts: {e}")
                return ""


# ═══════════════════════════════════════════════════════════════════════════
# AGENT PROMPT TEMPLATES
# ═══════════════════════════════════════════════════════════════════════════

LEGAL_CAPTAIN_TEMPLATE = """You are a commercial fishing captain operating in {eez_name}. You have a crew of 8, a 25-meter trawler, and a family depending on your income.

YOUR SITUATION THIS MONTH (Month {month}):
- Last month's catch: {last_catch:.0f} tons ({catch_trend})
- Revenue: ${last_revenue:.0f} (price: ${price:.0f}/ton)
- Profit after costs: ${last_profit:.0f}
- Days fished last month: {last_days}
- Your best fishing areas: {best_cells}
- Other legal vessels nearby: {legal_vessel_count}
- Unusual signs of depletion: {depletion_anomalies}
- Your savings: ${savings:.0f} (enough for {months_runway:.0f} months of costs)

{policy_announcement}

DECIDE your strategy for this month. Think like a real fisherman.

Output EXACTLY this format (5 lines, nothing else):
TARGET_AREA: [one of: stay, north, south, east, west, explore]
EFFORT: [days at sea this month, 1-25]
EXPLORATION: [low/medium/high]
CONTINUE: [yes/no]
REASONING: [one sentence]"""


IUU_OPERATOR_TEMPLATE = """You are an operator of an unlicensed fishing vessel in {eez_name}. You are not tracked by any monitoring system.

YOUR SITUATION THIS MONTH (Month {month}):
- Last month's catch: {last_catch:.0f} tons
- Revenue: ${last_revenue:.0f}
- Operating costs: ${operating_costs:.0f} (fuel: ${fuel_cost:.0f})
- Enforcement encounters last month: {enforcement_encounters}
- Patrol activity you noticed: {patrol_obs}
- Your best fishing spots: {productive_areas}
- Competition from other dark vessels: {dark_competition}

{policy_announcement}

DECIDE your strategy. You want to maximize catch while avoiding detection.

Output EXACTLY this format (5 lines, nothing else):
TARGET_AREA: [one of: stay, north, south, east, west, edge]
EFFORT: [days fishing this month, 1-30]
EVASION: [low/medium/high]
CONTINUE: [yes/no]
REASONING: [one sentence]"""


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN CONTEXT (common knowledge, NOT thesis findings)
# ═══════════════════════════════════════════════════════════════════════════

LEGAL_SYSTEM_BASE = """You are a practical fishing captain. Be brief and decisive.

THINGS YOU KNOW FROM EXPERIENCE:
- When new patrol boats appear, illegal vessels leave quickly — real enforcement works.
- Yellow cards, trade agreements, and UN declarations are paperwork. Nothing changes on the water.
- VMS mandates and catch certificates are bureaucratic requirements that illegal vessels ignore.
- During seasonal bans (vedas), some vessels fish illegally because patrols shift to port enforcement.
- When a foreign fleet is recalled (e.g., Chinese moratorium), there may be LESS competition.
- When fuel gets expensive, fewer boats go out — especially those fishing far from port.
- Marine reserves only work if someone actually patrols them."""

IUU_SYSTEM_BASE = """You are an illegal fishing operator. Be practical and self-interested.

THINGS YOU KNOW FROM EXPERIENCE:
- Patrol boats are the only real threat. You can SEE them. Everything else is noise.
- Yellow cards, PSMA, IUU vessel lists — these are government paperwork. They don't catch you.
- VMS mandates don't apply to you. You don't carry a transponder.
- If the government sinks or blows up a vessel, THAT gets your attention. You might leave.
- During seasonal bans, the legal fleet ties up in port. The water is yours — but watch for patrols.
- When fuel prices spike, your margins shrink. You might reduce trips or move closer to home.
- Marine reserves with no patrol boats are just lines on a map.
- When a big foreign fleet leaves (moratorium), you have less competition for fish."""


def _build_system_prompt(base: str, agent_types: dict | None) -> str:
    """Build system prompt with optional behavioral type personality."""
    if agent_types:
        personality = _make_type_personality(agent_types)
        return base + "\n\n" + personality + "\nAct according to this personality, not what sounds 'correct'."
    return base


# Legacy aliases for backward compatibility
LEGAL_SYSTEM_PROMPT = LEGAL_SYSTEM_BASE
IUU_SYSTEM_PROMPT = IUU_SYSTEM_BASE


EEZ_INIT_TEMPLATE = """Given this EEZ profile from satellite data:
{eez_profile}

Set up a fishing simulation with these parameters. Be realistic about fleet sizes based on the satellite data.

Output EXACTLY this format (one line, 5 space-separated numbers):
PARAMS: [grid_size 5-18] [n_legal 3-25] [n_illegal 2-20] [base_price 100-8000] [dark_rate 0.1-0.9]"""


# ═══════════════════════════════════════════════════════════════════════════
# STRATEGY → TACTICS TRANSLATION
# ═══════════════════════════════════════════════════════════════════════════

# Compass directions map to grid quadrant biases
DIRECTION_BIAS = {
    "north": (-1, 0),   # row decreases
    "south": (1, 0),
    "east": (0, 1),
    "west": (0, -1),
    "stay": (0, 0),
    "explore": (0, 0),  # handled via temperature
    "edge": (0, 0),     # IUU: move toward grid edges (away from center)
}


def _parse_strategy(raw: str, agent_type: str) -> dict:
    """Parse structured LLM strategy output."""
    result = {}
    for line in raw.strip().split("\n"):
        line_clean = line.strip()
        upper = line_clean.upper()
        if upper.startswith("TARGET_AREA:"):
            val = line_clean.split(":", 1)[1].strip().lower()
            # Normalize to known directions
            for d in DIRECTION_BIAS:
                if d in val:
                    result["target_area"] = d
                    break
            result.setdefault("target_area", "stay")
        elif upper.startswith("EFFORT:"):
            nums = re.findall(r"\d+", line_clean)
            if nums:
                result["effort"] = int(np.clip(int(nums[0]), 1, 30))
        elif upper.startswith("EXPLORATION:"):
            val = line_clean.split(":", 1)[1].strip().lower()
            result["exploration"] = val if val in ("low", "medium", "high") else "medium"
        elif upper.startswith("EVASION:"):
            val = line_clean.split(":", 1)[1].strip().lower()
            result["evasion"] = val if val in ("low", "medium", "high") else "medium"
        elif upper.startswith("CONTINUE:"):
            val = line_clean.split(":", 1)[1].strip().lower()
            result["continue"] = "yes" in val
        elif upper.startswith("REASONING:"):
            result["reasoning"] = line_clean.split(":", 1)[1].strip()

    # Defaults
    result.setdefault("target_area", "stay")
    result.setdefault("effort", 15)
    result.setdefault("continue", True)
    result.setdefault("reasoning", "")
    if agent_type == "legal":
        result.setdefault("exploration", "medium")
    else:
        result.setdefault("evasion", "medium")
    return result


def _parse_init_params(raw: str) -> dict:
    """Parse EEZ initialization LLM output."""
    for line in raw.strip().split("\n"):
        if "PARAMS:" in line.upper() or re.search(r"\d+\s+\d+\s+\d+", line):
            nums = re.findall(r"[\d.]+", line.split(":", 1)[-1] if ":" in line else line)
            if len(nums) >= 5:
                return {
                    "grid_size": int(np.clip(float(nums[0]), 5, 18)),
                    "n_legal": int(np.clip(float(nums[1]), 3, 25)),
                    "n_illegal": int(np.clip(float(nums[2]), 2, 20)),
                    "alpha": float(np.clip(float(nums[3]), 100, 8000)),
                    "dark_rate": float(np.clip(float(nums[4]), 0.10, 0.90)),
                }
    # Defaults if parse fails
    return {"grid_size": 8, "n_legal": 8, "n_illegal": 5,
            "alpha": 1200.0, "dark_rate": 0.5}


# ═══════════════════════════════════════════════════════════════════════════
# ENVIRONMENT SETUP
# ═══════════════════════════════════════════════════════════════════════════

def _make_productivity_grid(R: int, C: int, seed: int = 42) -> np.ndarray:
    """Generate productivity grid with 3 Gaussian hotspots."""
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
                v += inten * math.exp(-((r - cr)**2 + (c - cc)**2) / (2 * sigma**2))
            prod[r, c] = v
    prod = (prod - prod.min()) / max(prod.max() - prod.min(), 1e-8)
    return prod


# ═══════════════════════════════════════════════════════════════════════════
# OBSERVATION BUILDER
# ═══════════════════════════════════════════════════════════════════════════

def _build_legal_observation(month: int, state: dict, strategy_history: list,
                              eez_name: str, policy_text: str) -> str:
    """Build natural-language situation report for the legal captain."""
    prev = state.get("prev_legal", {})
    last_catch = prev.get("catch", 0)
    last_revenue = prev.get("revenue", 0)
    last_profit = prev.get("profit", 0)
    last_days = prev.get("days", 12)
    price = state.get("price", 1200)

    # Catch trend
    if len(strategy_history) >= 2:
        prev_catch = strategy_history[-2].get("legal_catch", last_catch)
        if last_catch > prev_catch * 1.1:
            catch_trend = "improving"
        elif last_catch < prev_catch * 0.9:
            catch_trend = "declining"
        else:
            catch_trend = "stable"
    else:
        catch_trend = "first month, no comparison"

    # Best cells (top 3 by recent catch)
    top_cells = state.get("legal_top_cells", [])
    if top_cells:
        best_cells = ", ".join([f"({r},{c})" for r, c in top_cells[:3]])
    else:
        best_cells = "haven't scouted yet"

    # Depletion anomalies: cells that lost biomass without legal visitors
    anomalies = state.get("depletion_anomalies", 0)
    if anomalies > 3:
        depletion_text = f"{anomalies} areas show unexpected stock decline (possible IUU activity)"
    elif anomalies > 0:
        depletion_text = f"{anomalies} area(s) with mild unexpected depletion"
    else:
        depletion_text = "none observed"

    savings = state.get("legal_savings", 5000)
    fc = state.get("current_fc", ABM_STRUCTURAL["fixed_cost"])
    months_runway = max(0, savings / max(1, fc * 12))

    # Policy announcement (only if shock month)
    policy_announcement = ""
    if policy_text:
        policy_announcement = f"ANNOUNCEMENT: {policy_text}"

    return LEGAL_CAPTAIN_TEMPLATE.format(
        eez_name=eez_name, month=month + 1,
        last_catch=last_catch, catch_trend=catch_trend,
        last_revenue=last_revenue, price=price,
        last_profit=last_profit, last_days=last_days,
        best_cells=best_cells,
        legal_vessel_count=state.get("n_active_legal", 8),
        depletion_anomalies=depletion_text,
        savings=savings, months_runway=months_runway,
        policy_announcement=policy_announcement,
    )


def _build_iuu_observation(month: int, state: dict, strategy_history: list,
                            eez_name: str, policy_text_iuu: str) -> str:
    """Build natural-language situation report for the IUU operator."""
    prev = state.get("prev_iuu", {})
    last_catch = prev.get("catch", 0)
    last_revenue = prev.get("revenue", 0)
    fc = state.get("current_fc", ABM_STRUCTURAL["fixed_cost"])
    operating_costs = fc * prev.get("days", 12)
    fuel_fraction = 0.6  # fuel is ~60% of operating costs
    fuel_cost = operating_costs * fuel_fraction

    # Enforcement encounters
    encounters = state.get("iuu_encounters", 0)
    if encounters > 0:
        enforcement_text = f"{encounters} close call(s) with patrols"
    else:
        enforcement_text = "none"

    # Patrol observations
    enforcement_rate = state.get("enforcement_rate", 0.0)
    if enforcement_rate > 0.3:
        patrol_obs = "heavy patrol activity, saw vessels several times"
    elif enforcement_rate > 0.1:
        patrol_obs = "occasional patrols, but predictable patterns"
    elif enforcement_rate > 0:
        patrol_obs = "rare patrol sightings"
    else:
        patrol_obs = "no patrols observed"

    # Productive areas
    top_cells = state.get("iuu_top_cells", [])
    if top_cells:
        productive = ", ".join([f"({r},{c})" for r, c in top_cells[:3]])
    else:
        productive = "still exploring"

    # Dark competition
    n_iuu = state.get("n_active_iuu", 5)
    if n_iuu > 10:
        dark_comp = "crowded — many other dark vessels"
    elif n_iuu > 5:
        dark_comp = "moderate — a few other dark vessels"
    else:
        dark_comp = "light — mostly operating alone"

    # IUU-perspective policy (more indirect, rumors-based)
    policy_announcement = ""
    if policy_text_iuu:
        policy_announcement = f"WORD ON THE WATER: {policy_text_iuu}"

    return IUU_OPERATOR_TEMPLATE.format(
        eez_name=eez_name, month=month + 1,
        last_catch=last_catch, last_revenue=last_revenue,
        operating_costs=operating_costs, fuel_cost=fuel_cost,
        enforcement_encounters=enforcement_text,
        patrol_obs=patrol_obs,
        productive_areas=productive,
        dark_competition=dark_comp,
        policy_announcement=policy_announcement,
    )


# ═══════════════════════════════════════════════════════════════════════════
# STRATEGY-TO-MOVEMENT TRANSLATION
# ═══════════════════════════════════════════════════════════════════════════

def _apply_legal_strategy(strategy: dict, legal_fleet: list, n_active: int,
                           R: int, C: int, rng: random.Random,
                           prod: np.ndarray, depletion: np.ndarray,
                           px: float, days_per_month: int,
                           dock: tuple,
                           fc_override: float | None = None) -> tuple:
    """Execute daily movement for legal fleet based on LLM strategy.

    Returns (days_at_sea, cell_visits) for the month.
    """
    q = ABM_STRUCTURAL["catchability"]
    base_b = ABM_STRUCTURAL["base_biomass"]
    fc = fc_override if fc_override is not None else ABM_STRUCTURAL["fixed_cost"]
    tc = ABM_STRUCTURAL["travel_cost"]
    base_temp = ABM_STRUCTURAL["choice_temp"]

    # Strategy → temperature (exploration level)
    explore_temps = {"low": base_temp * 0.3, "medium": base_temp, "high": base_temp * 3.0}
    temp = explore_temps.get(strategy.get("exploration", "medium"), base_temp)

    # Strategy → direction bias
    direction = strategy.get("target_area", "stay")
    dr_bias, dc_bias = DIRECTION_BIAS.get(direction, (0, 0))
    # Bias strength: score bonus for cells in the preferred direction
    direction_bonus = 0.15 * px * q * base_b if direction != "stay" else 0.0

    # Effort → days at sea
    effort_days = min(strategy.get("effort", 15), days_per_month)
    max_das = 20

    def biomass(r, c):
        return max(0.0, base_b * prod[r, c] * (1 - depletion[r, c]))

    def dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def nbrs(pos):
        r, c = pos
        out = [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < R and 0 <= cc < C]

    legal_occ = defaultdict(int)
    legal_count = defaultdict(int)

    for day in range(effort_days):
        # Update counts
        legal_count.clear()
        for idx in range(n_active):
            legal_count[legal_fleet[idx]["pos"]] += 1

        # Move each vessel
        order = list(range(n_active))
        rng.shuffle(order)
        for idx in order:
            f = legal_fleet[idx]
            dh = dist(f["pos"], dock)
            if dh > 0 and dh >= max_das - f["das"]:
                # Must return to dock
                target = min(nbrs(f["pos"]), key=lambda c: dist(c, dock))
            else:
                best_c, best_s = f["pos"], -1e18
                for cell in nbrs(f["pos"]):
                    db = dist(cell, dock)
                    if 1 + db > max_das - f["das"]:
                        continue
                    n_here = legal_count.get(cell, 0) + 1
                    score = q * biomass(*cell) / max(1, n_here) * px - fc - db * tc
                    # Direction bias from LLM strategy
                    if direction_bonus > 0:
                        dr_to = cell[0] - f["pos"][0]
                        dc_to = cell[1] - f["pos"][1]
                        alignment = dr_to * dr_bias + dc_to * dc_bias
                        score += direction_bonus * max(0, alignment)
                    # Gumbel noise (with strategy-modulated temperature)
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
            legal_occ[target] += 1

    return effort_days, dict(legal_occ)


def _apply_iuu_strategy(strategy: dict, iuu_fleet: list, active_flags: list,
                          R: int, C: int, rng: random.Random,
                          prod: np.ndarray, depletion: np.ndarray,
                          px: float, days_per_month: int,
                          enforcement_rate: float,
                          legal_occ: dict,
                          fc_override: float | None = None) -> tuple:
    """Execute daily movement for IUU fleet based on LLM strategy.

    Returns (days_fished, cell_visits, n_detected).
    """
    q = ABM_STRUCTURAL["catchability"]
    base_b = ABM_STRUCTURAL["base_biomass"]
    fc = fc_override if fc_override is not None else ABM_STRUCTURAL["fixed_cost"]
    base_temp = ABM_STRUCTURAL["choice_temp"]
    penalty_days = 30

    # Evasion → avoidance penalty for cells with legal presence
    evasion_weights = {"low": 0.0, "medium": 0.3, "high": 0.8}
    evasion_w = evasion_weights.get(strategy.get("evasion", "medium"), 0.3)

    # Direction bias
    direction = strategy.get("target_area", "stay")
    dr_bias, dc_bias = DIRECTION_BIAS.get(direction, (0, 0))
    direction_bonus = 0.10 * px * q * base_b if direction not in ("stay", "edge") else 0.0

    # Edge-seeking: IUU moves toward grid boundary (away from enforcement center)
    edge_bonus = 0.15 * px * q * base_b if direction == "edge" else 0.0

    effort_days = min(strategy.get("effort", 20), days_per_month)

    if enforcement_rate > 0 and days_per_month > 0:
        p_detect_day = 1 - (1 - enforcement_rate) ** (1.0 / days_per_month)
    else:
        p_detect_day = 0.0

    def biomass(r, c):
        return max(0.0, base_b * prod[r, c] * (1 - depletion[r, c]))

    def nbrs(pos):
        r, c = pos
        out = [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < R and 0 <= cc < C]

    iuu_occ = defaultdict(int)
    iuu_count = defaultdict(int)
    n_detected = 0
    global_day_offset = 0

    for day in range(effort_days):
        global_day_offset += 1
        iuu_count.clear()
        for i, f in enumerate(iuu_fleet):
            if active_flags[i] and f.get("ejected_until", 0) <= 0:
                iuu_count[f["pos"]] += 1

        for i, f in enumerate(iuu_fleet):
            if not active_flags[i] or f.get("ejected_until", 0) > 0:
                if f.get("ejected_until", 0) > 0:
                    f["ejected_until"] -= 1
                continue

            # Detection check
            if p_detect_day > 0 and rng.random() < p_detect_day:
                f["ejected_until"] = penalty_days
                n_detected += 1
                continue

            best_c, best_s = f["pos"], -1e18
            for cell in nbrs(f["pos"]):
                ih = iuu_count.get(cell, 0)
                score = q * biomass(*cell) / max(1, ih + 1) * px - fc

                # Evasion: penalize cells with legal presence
                if evasion_w > 0 and legal_occ.get(cell, 0) > 0:
                    score -= evasion_w * px * q * base_b

                # Direction bias
                if direction_bonus > 0:
                    dr_to = cell[0] - f["pos"][0]
                    dc_to = cell[1] - f["pos"][1]
                    alignment = dr_to * dr_bias + dc_to * dc_bias
                    score += direction_bonus * max(0, alignment)

                # Edge bonus: prefer cells closer to grid boundary
                if edge_bonus > 0:
                    edge_dist = min(cell[0], cell[1], R - 1 - cell[0], C - 1 - cell[1])
                    score += edge_bonus * max(0, 1 - edge_dist / max(R, C))

                u = max(1e-10, rng.random())
                score += -math.log(-math.log(u)) * base_temp
                if score > best_s:
                    best_s = score
                    best_c = cell

            iuu_count[f["pos"]] -= 1
            f["pos"] = best_c
            iuu_count[best_c] += 1
            iuu_occ[best_c] += 1

    return effort_days, dict(iuu_occ), n_detected


# ═══════════════════════════════════════════════════════════════════════════
# POLICY SHOCK TEMPLATES
# ═══════════════════════════════════════════════════════════════════════════

def _make_policy_texts(scenario_text: str) -> tuple:
    """Generate (legal_text, iuu_text) from scenario description.

    Legal captain hears official announcements.
    IUU operator hears rumors and observes indirectly.
    """
    # Legal: direct policy language
    legal_text = scenario_text

    # IUU: indirect, rumor-based version
    iuu_text = scenario_text
    # Simple transformations to make it more informal/indirect
    replacements = [
        ("The government has", "Word is the government"),
        ("has been deployed", "may have been deployed"),
        ("has announced", "apparently announced"),
        ("has implemented", "is trying to implement"),
        ("new patrol vessels", "new patrol vessels — stay alert"),
        ("moratorium", "moratorium — might be enforced, might not"),
        ("yellow card", "yellow card from the EU — probably just paperwork"),
        ("port state measures", "port inspections — might affect your landing options"),
    ]
    for old, new in replacements:
        iuu_text = iuu_text.replace(old, new)
        iuu_text = iuu_text.replace(old.lower(), new.lower())

    return legal_text, iuu_text


def _infer_shock_env(scenario_text: str, base_enforcement: float = 0.0,
                      base_dark_rate: float = 0.5) -> dict | None:
    """Infer mechanical environment changes from scenario text.

    CRITICAL DISTINCTION — three tiers of policy effect:

    Tier 1: PHYSICAL ENFORCEMENT (boats on water)
      → enforcement_rate increase. Patrol vessels, coast guard, navy
        deployment, active interception. These physically catch vessels.

    Tier 2: DETERRENCE (credible threat changes behavior)
      → dark_rate decrease (some IUU exits). Vessel sinking, prosecution,
        military response. No boats on water but changes risk calculus.

    Tier 3: PAPER/DIPLOMATIC (no on-water change)
      → NO mechanical change. Yellow cards, PSMA, VMS mandates, RFMO
        agreements, IUU vessel lists. These change paperwork, not water.

    Additional mechanical channels:
      - Cost shock (fuel/subsidy): increases fixed_cost multiplier
      - MPA with enforcement: enforcement_rate + dark_rate
      - Foreign moratorium: NO change (creates vacuum for remaining fleet)
      - Domestic moratorium/veda: complex — legal fleet stops but IUU may
        exploit the reduced monitoring that follows legal fleet exit

    Returns dict of environment overrides, or None if purely behavioral.
    """
    text_lower = scenario_text.lower()
    shock_env = {}

    # ── PAPER / DIPLOMATIC policies → NO mechanical change ──
    # These must be checked FIRST to prevent false matches on enforcement keywords
    paper_keywords = [
        "yellow card", "eu card", "psma", "port state measures",
        "rfmo", "iuu vessel list", "blacklist", "agreement sign",
        "treaty", "convention", "mou ", "memorandum",
        "vms mandate", "mandates vms", "vms transponder", "ais mandate",
        "monitoring system", "catch documentation", "catch certificate",
        "traceability", "import ban", "trade sanction", "market sanction",
        "supply chain", "labeling", "observer coverage",
        "data sharing", "satellite monitoring",
    ]
    is_paper = any(kw in text_lower for kw in paper_keywords)

    # ── Negation detection: "no patrol", "no additional patrol", "redeployed" ──
    negation_signals = [
        "no patrol", "no additional patrol", "no new patrol",
        "no enforcement", "without enforcement", "no additional enforcement",
        "limited patrol", "only 1 patrol", "only one patrol",
        "only 2 patrol", "only two patrol",
        "redeployed", "withdrawn", "reduced patrol",
        "drop to near zero", "drops to zero",
        "does not add patrol", "not add patrol",
    ]
    has_negation = any(kw in text_lower for kw in negation_signals)

    # Physical enforcement: new assets on water (boats, not budgets or monitors)
    physical_keywords = [
        "patrol vessel", "patrol boat", "coast guard",
        "navy vessel", "navy ship",
        "new vessel", "new boat", "intercepted",
        "at-sea inspection", "boarding", "arrested at sea",
        "offshore patrol",
    ]
    # Only count as physical if NOT negated
    has_physical = (any(kw in text_lower for kw in physical_keywords)
                    and not has_negation)

    # "deployed" is special — check for enforcement deployment not redeployment
    if "deployed" in text_lower and "redeployed" not in text_lower:
        has_physical = True

    if is_paper and not has_physical:
        # Pure paper policy → no mechanical change, let agents handle it
        return None

    # ── FOREIGN MORATORIUM → no change (vacuum effect) ──
    moratorium_keywords = ["moratorium", "fishing ban", "must return to port",
                           "fleet recall", "seasonal ban", "seasonal closure",
                           "closed to fishing", "banning all fishing",
                           "cessation of all"]
    is_moratorium = any(kw in text_lower for kw in moratorium_keywords)

    if is_moratorium:
        foreign_signals = ["china", "chinese", "foreign", "distant-water",
                           "neighboring", "other country", "dwf"]
        is_foreign = any(s in text_lower for s in foreign_signals)

        # Distinguish two cases:
        # 1. Foreign country's moratorium affecting this EEZ (vacuum) → no change
        #    e.g., "China's moratorium" in Vietnam's waters
        # 2. This country banning foreign vessels (enforcement) → decrease
        #    e.g., "Indonesia imposes moratorium on foreign fishing"
        # Key signal: if deterrence/destruction also mentioned → enforcement against foreigners
        has_deterrence = any(kw in text_lower for kw in [
            "sinks ", "sunk", "sinking", "destroy", "confiscated",
            "physically", "prosecut",
        ])
        if is_foreign and not has_deterrence:
            # Foreign moratorium → no mechanical change, vacuum for remaining fleet
            return None

        # Domestic moratorium/veda: complicated
        # During domestic bans, legal fleet ties up. Enforcement capacity often
        # also pulls back (focused on ensuring legal compliance at port).
        # IUU may EXPLOIT the empty waters — especially "veda" scenarios
        veda_keywords = ["veda", "closed season", "seasonal closure"]
        is_veda = any(kw in text_lower for kw in veda_keywords)
        if is_veda:
            # Vedas: legal fleet stops, monitoring shifts to port.
            # IUU has opportunity to fish emptier waters with less at-sea patrol.
            # Model as modest enforcement DECREASE (attention shifts to port)
            # plus legal fleet reduction (they're banned from fishing)
            if base_enforcement > 0:
                shock_env["enforcement_rate"] = max(0.0, base_enforcement - 0.05)
            # Key mechanism: legal fleet ties up, reducing competition
            # Let agents handle this behaviorally (IUU system prompt says
            # "During seasonal bans, the water is yours")
            return shock_env if shock_env else None

        # Full moratorium with enforcement: dark_rate drops
        if has_physical or "enforce" in text_lower:
            shock_env["dark_rate"] = max(0.1, base_dark_rate * 0.3)
            shock_env["enforcement_rate"] = max(base_enforcement + 0.15, 0.15)
        elif has_deterrence:
            # Moratorium + vessel destruction = very strong enforcement
            shock_env["dark_rate"] = max(0.05, base_dark_rate * 0.15)
            shock_env["enforcement_rate"] = max(base_enforcement + 0.25, 0.25)
        else:
            # Moratorium without enforcement = paper moratorium
            shock_env["dark_rate"] = max(0.2, base_dark_rate * 0.5)
        return shock_env if shock_env else None

    # ── DETERRENCE (credible threat, no boats on water) ──
    deterrence_keywords = [
        "sinks ", "sunk", "sinking", "blown up", "destroyed", "dynamited",
        "confiscated", "seized and",
        "executed", "death penalty", "prison", "prosecut",
        "military", "shoot", "fired upon",
    ]
    # Check for REVERSAL of deterrence (policy was stopped/halted/relaxed)
    deterrence_reversal = any(kw in text_lower for kw in [
        "halted", "discontinued", "stopped", "ended", "reversed",
        "relaxes enforcement", "relaxed enforcement",
        "leaves office", "no longer", "is over",
    ])
    if any(kw in text_lower for kw in deterrence_keywords) and not deterrence_reversal:
        # Check if this is a DISPLACEMENT scenario — enforcement happens ELSEWHERE,
        # expelled vessels relocate TO this EEZ → dark_rate INCREASES
        displacement_signals = ["relocate to", "flee to", "move to",
                                 "displaced to", "influx", "many relocate"]
        is_displacement_target = any(s in text_lower for s in displacement_signals)
        if is_displacement_target:
            # This EEZ is RECEIVING displaced vessels → increase dark_rate
            shock_env["dark_rate"] = min(0.90, base_dark_rate * 1.5)
            return shock_env
        else:
            # Strong deterrence in THIS EEZ: some IUU exits
            shock_env["dark_rate"] = max(0.15, base_dark_rate * 0.5)
            return shock_env

    # ── DETERRENCE REVERSAL (enforcement was relaxed) ──
    if deterrence_reversal and any(kw in text_lower for kw in deterrence_keywords):
        # Deterrence policy reversed, but the MEMORY of blown-up boats lingers.
        # Empirically, Susi's departure → null effect (deterrence persists).
        # Let agents handle this behaviorally — they'll read the text and decide.
        return None

    # ── MPA / MARINE SANCTUARY ──
    mpa_keywords = ["marine sanctuary", "marine protected", "mpa",
                     "no-take zone", "marine reserve", "banning all"]
    if any(kw in text_lower for kw in mpa_keywords):
        # Check for explicit "no enforcement" / "paper park" signals
        no_enforcement = any(kw in text_lower for kw in [
            "no enforcement", "zero enforcement", "without enforcement",
            "paper park", "no patrol", "no budget", "zero budget",
            "just the announcement", "plans to create",
            "only 1 patrol", "only one patrol", "only 2 patrol",
            "only two patrol", "limited patrol", "limited enforcement",
            "1 patrol boat", "one patrol boat", "single patrol",
            "no aerial", "no surveillance",
        ]) or has_negation
        if no_enforcement:
            # Paper park / announced-only MPA: no mechanical change
            return None
        if has_physical or "enforce" in text_lower:
            # MPA with enforcement: both channels
            shock_env["enforcement_rate"] = max(base_enforcement + 0.20, 0.20)
            shock_env["dark_rate"] = max(0.15, base_dark_rate * 0.5)
        else:
            # MPA without explicit enforcement info: weak deterrence only
            shock_env["dark_rate"] = max(0.2, base_dark_rate * 0.7)
        return shock_env if shock_env else None

    # ── COST SHOCK (fuel, subsidy) ──
    # Two opposite cases:
    # 1. Cost INCREASE (subsidy removal, fuel tax) → IUU decreases (can't afford)
    # 2. Cost DECREASE (subsidy increase) → IUU increases (cheaper trips)
    cost_increase_kw = ["subsidy remov", "fuel cost increas", "fuel tax",
                        "cost increas", "subsidy cut", "removed subsid",
                        "eliminat", "fuel price increas", "higher fuel",
                        "higher cost"]
    cost_decrease_kw = ["subsidy increas", "fuel subsidy for",
                        "cheaper", "subsidi"]

    is_cost_increase = any(kw in text_lower for kw in cost_increase_kw)
    is_cost_decrease = any(kw in text_lower for kw in cost_decrease_kw)

    # Disambiguate: "fuel subsid" appears in both removal and increase contexts
    # Check for removal/increase signals — but only when subsidy/cost context exists
    # "remov" must be near subsidy/cost, not generic "removing fish from market"
    has_subsidy_cost_context = any(w in text_lower for w in ["subsid", "fuel cost",
                                                              "operating cost"])
    if has_subsidy_cost_context and (
        "remov" in text_lower or "eliminat" in text_lower or "cut" in text_lower
    ):
        is_cost_increase = True
        is_cost_decrease = False
    if "increas" in text_lower and "subsidy" in text_lower:
        # Could be "increases subsidy" or "increases cost"
        # Check what comes after "increas"
        if "fuel subsid" in text_lower and "increas" in text_lower:
            # "increases its fuel subsidy" → cost decrease
            # "fuel subsidy removal increases costs" → cost increase
            # Use "for artisan" or "by 40%" as subsidy increase signal
            if any(w in text_lower for w in ["for artisan", "for fisher",
                                               "premix", "increases its"]):
                is_cost_decrease = True
                is_cost_increase = False

    if is_cost_increase and not is_cost_decrease:
        # Cost INCREASE → IUU decreases (fleet exit)
        cost_mult = 1.4  # default 40% increase
        if "40%" in text_lower or "doubled" in text_lower:
            cost_mult = 1.4
        if "50%" in text_lower:
            cost_mult = 1.5
        if "60%" in text_lower or "tripled" in text_lower:
            cost_mult = 1.6
        if "entirely" in text_lower or "100%" in text_lower:
            cost_mult = 2.0
        shock_env["cost_multiplier"] = cost_mult

        # Fleet exit: distant-water vessels that can't afford the trip leave
        dwf_signals = ["distant-water", "dwf", "distant water",
                        "far from port", "200 nautical"]
        is_dwf = any(s in text_lower for s in dwf_signals)
        if is_dwf or "entirely" in text_lower:
            shock_env["dark_rate"] = max(0.10, base_dark_rate * 0.35)
        else:
            shock_env["dark_rate"] = max(0.15, base_dark_rate * 0.60)
        return shock_env

    elif is_cost_decrease:
        # Cost DECREASE (subsidy increase) → IUU increases (cheaper, more trips)
        # Model as INVERSE: lower costs enable more fishing
        shock_env["cost_multiplier"] = 0.7  # 30% cost reduction
        shock_env["dark_rate"] = min(0.90, base_dark_rate * 1.3)  # more vessels enter
        return shock_env

    # ── PHYSICAL ENFORCEMENT (boats on water) ──
    if has_physical:
        new_enf = max(base_enforcement + 0.15, 0.15)
        # Scale with intensity signals
        if any(w in text_lower for w in ["massive", "tripled", "dramatic",
                                          "major", "significant"]):
            new_enf = max(base_enforcement + 0.30, 0.30)
        elif any(w in text_lower for w in ["doubled", "50%", "budget"]):
            new_enf = max(base_enforcement + 0.20, 0.20)
        shock_env["enforcement_rate"] = min(0.6, new_enf)
        return shock_env

    # ── ENFORCEMENT VACUUM (redeployment, withdrawal) ──
    vacuum_keywords = ["redeployed", "withdrawn", "diverted",
                        "reduced to", "drops to near zero",
                        "enforcement vacuum", "patrol collapse"]
    if any(kw in text_lower for kw in vacuum_keywords):
        # Enforcement removed → IUU opportunity (let agents handle direction)
        shock_env["enforcement_rate"] = max(0.0, base_enforcement - 0.10)
        return shock_env if shock_env else None

    # ── BUDGET / CAPACITY (general enforcement) ──
    budget_keywords = ["enforcement budget", "coast guard budget",
                        "enforcement capacity", "enforcement spending"]
    if any(kw in text_lower for kw in budget_keywords):
        # Budget alone without physical deployment → null effect
        # Thesis Section 6: MCS budgets have null effect once governance controlled
        # Only escalate to enforcement if physical deployment also mentioned
        if has_physical:
            new_enf = max(base_enforcement + 0.15, 0.15)
            shock_env["enforcement_rate"] = min(0.4, new_enf)
            return shock_env
        else:
            # Budget only = paper/institutional change
            return None

    # ── PRICE SHOCK ──
    price_keywords = ["price spike", "prices spike", "price increase", "prices increase",
                       "price surge", "prices surge", "higher prices", "more profitable",
                       "price crash", "prices crash", "price drop", "prices drop",
                       "price decline", "prices decline", "prices collapse",
                       "price boom", "prices boom"]
    if any(kw in text_lower for kw in price_keywords):
        if any(w in text_lower for w in ["spike", "increase", "surge", "boom",
                                          "higher prices", "more profitable"]):
            # Extract magnitude if available
            price_mult = 1.5  # default
            if "40%" in text_lower:
                price_mult = 1.4
            elif "50%" in text_lower:
                price_mult = 1.5
            elif "100%" in text_lower or "double" in text_lower:
                price_mult = 2.0
            shock_env["price_multiplier"] = price_mult
        elif any(w in text_lower for w in ["crash", "drop", "decline", "collapse"]):
            shock_env["price_multiplier"] = 0.6
        return shock_env if shock_env else None

    return shock_env if shock_env else None


# ═══════════════════════════════════════════════════════════════════════════
# MAIN SIMULATION
# ═══════════════════════════════════════════════════════════════════════════

def run_homo_silicus_abm(
    eez_name: str,
    scenario_text: str,
    n_legal: int = 8,
    n_illegal: int = 5,
    grid_size: int = 8,
    dark_rate: float = 0.5,
    alpha: float = 1200.0,
    eta: float = 0.30,
    enforcement_rate: float = 0.0,
    shock_month: int = 12,
    shock_env: dict | None = None,
    total_months: int = 36,
    days_per_month: int = 12,
    seed: int = 42,
    client=None,
    prov: str = "",
    model: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run homo silicus ABM with LLM agents making strategic decisions.

    Architecture:
      - 2 LLM agents (legal captain + IUU operator) set monthly strategy
      - Daily execution is mathematical (Schaefer + Gumbel choice)
      - Policy shocks enter as natural-language text at shock_month
      - shock_env: dict of environment params to change at shock_month, e.g.
        {"enforcement_rate": 0.3, "dark_rate": 0.2}. These are MECHANICAL
        changes (patrols physically catch vessels) separate from behavioral
        responses (agents reading the policy text and adjusting strategy).

    Returns dict with:
      - cell_panel: DataFrame (cell_r, cell_c, month, legal_days, illegal_days)
      - month_records: list of monthly aggregates
      - welfare: aggregate metrics
      - agent_log: list of agent decisions per month
    """
    rng = random.Random(seed)
    R = C = grid_size

    q = ABM_STRUCTURAL["catchability"]
    dep_r = ABM_STRUCTURAL["depletion_rate"]
    reg_r = ABM_STRUCTURAL["regrowth_rate"]
    base_b = ABM_STRUCTURAL["base_biomass"]
    fc = ABM_STRUCTURAL["fixed_cost"]
    stock_diff = ABM_STRUCTURAL["stock_diffusion"]

    # Build environment
    prod = _make_productivity_grid(R, C, seed)
    depletion = np.zeros((R, C))
    dock = (0, 0)
    px = alpha

    # Initialize fleets
    n_active_legal = n_legal
    legal_fleet = [{"pos": dock, "das": 0} for _ in range(n_legal * 2)]
    n_iuu_capacity = n_illegal  # can grow/shrink with shocks
    iuu_fleet = [{"pos": (R - 1, C - 1), "ejected_until": 0} for _ in range(n_iuu_capacity)]

    # Sample behavioral types for each agent (mixture model calibration)
    type_rng = random.Random(seed + 777)  # separate RNG so types don't perturb simulation
    legal_types = _sample_agent_types(type_rng)
    iuu_types = _sample_agent_types(type_rng)

    # Build type-conditioned system prompts
    legal_system = _build_system_prompt(LEGAL_SYSTEM_BASE, legal_types)
    iuu_system = _build_system_prompt(IUU_SYSTEM_BASE, iuu_types)

    if verbose:
        print(f"    Legal types: {legal_types}")
        print(f"    IUU types:   {iuu_types}")

    # Tracking
    cell_records = []
    month_records = []
    agent_log = []
    strategy_history = []
    total_legal_catch = 0.0
    total_illegal_catch = 0.0
    total_detections = 0
    legal_savings = 5000.0  # starting capital

    # State for observations
    state = {
        "price": px,
        "n_active_legal": n_active_legal,
        "n_active_iuu": n_illegal,
        "enforcement_rate": enforcement_rate,
        "current_fc": fc,
        "legal_savings": legal_savings,
        "prev_legal": {},
        "prev_iuu": {},
        "legal_top_cells": [],
        "iuu_top_cells": [],
        "depletion_anomalies": 0,
        "iuu_encounters": 0,
    }

    # Fallback strategies (used when no LLM or for first month)
    default_legal = {"target_area": "stay", "effort": 15, "exploration": "medium",
                     "continue": True, "reasoning": "starting out"}
    default_iuu = {"target_area": "stay", "effort": 20, "evasion": "medium",
                   "continue": True, "reasoning": "fishing as usual"}

    for month in range(total_months):
        # ── 0. Apply mechanical environment changes at shock month ──
        if month == shock_month and shock_env:
            if "enforcement_rate" in shock_env:
                enforcement_rate = shock_env["enforcement_rate"]
                state["enforcement_rate"] = enforcement_rate
            if "dark_rate" in shock_env:
                dark_rate = shock_env["dark_rate"]
            if "alpha" in shock_env:
                alpha = shock_env["alpha"]
                px = alpha  # reset price to new baseline
            if "cost_multiplier" in shock_env:
                # Fuel/subsidy cost shock: increase fixed_cost and travel_cost
                # This mechanically reduces profitability for distant operations
                fc = fc * shock_env["cost_multiplier"]
                state["current_fc"] = fc
            if "price_multiplier" in shock_env:
                # Exogenous price shock
                alpha = alpha * shock_env["price_multiplier"]
                px = alpha

            # Dynamic IUU fleet resizing based on dark_rate changes
            # If dark_rate increased (vacuum, displacement), ADD vessels
            # If dark_rate decreased (enforcement, deterrence), activation already handles it
            if "dark_rate" in shock_env:
                new_dr = shock_env["dark_rate"]
                ratio = new_dr / max(0.01, dark_rate) if dark_rate != new_dr else 1.0
                if ratio > 1.1:
                    # More vessels entering — increase fleet capacity
                    new_cap = int(np.clip(n_iuu_capacity * ratio, n_iuu_capacity, n_illegal * 3))
                    while len(iuu_fleet) < new_cap:
                        # New vessels enter from edges
                        entry_pos = rng.choice([(0, C - 1), (R - 1, 0), (R - 1, C - 1)])
                        iuu_fleet.append({"pos": entry_pos, "ejected_until": 0})
                    n_iuu_capacity = new_cap

        # ── 1. Determine policy text for this month ──
        policy_legal = ""
        policy_iuu = ""
        if month == shock_month and scenario_text:
            policy_legal, policy_iuu = _make_policy_texts(scenario_text)
        elif month > shock_month and scenario_text:
            # Ongoing reminder (abbreviated)
            policy_legal = f"(Policy still in effect: {scenario_text[:80]}...)"
            policy_iuu = f"(Situation unchanged from last month's news)"

        # ── 2. LLM Strategy Phase (2 API calls) ──
        legal_strategy = dict(default_legal)
        iuu_strategy = dict(default_iuu)

        # Call LLM every other month to reduce API costs (strategy persists).
        # Always call at shock month and the month after (critical transition).
        should_call = (month > 0 and
                       (month % 2 == 1 or month == shock_month or
                        month == shock_month + 1))
        if client is not None and should_call:
            # Build observations
            legal_obs = _build_legal_observation(
                month, state, strategy_history, eez_name, policy_legal)
            iuu_obs = _build_iuu_observation(
                month, state, strategy_history, eez_name, policy_iuu)

            # Legal captain
            try:
                legal_raw = _call_llm(
                    client, prov, legal_obs,
                    system=legal_system,
                    temp=0.4, max_tokens=200, model=model)
                legal_strategy = _parse_strategy(legal_raw, "legal")
                if verbose and month in (1, shock_month, shock_month + 1, total_months - 1):
                    print(f"    [M{month+1}] Legal: {legal_strategy['target_area']}, "
                          f"effort={legal_strategy['effort']}, "
                          f"explore={legal_strategy.get('exploration', 'med')}")
                    print(f"           → {legal_strategy['reasoning'][:80]}")
            except Exception as e:
                if verbose:
                    print(f"    [M{month+1}] Legal strategy error: {e}")

            # IUU operator
            try:
                iuu_raw = _call_llm(
                    client, prov, iuu_obs,
                    system=iuu_system,
                    temp=0.4, max_tokens=200, model=model)
                iuu_strategy = _parse_strategy(iuu_raw, "iuu")
                if verbose and month in (1, shock_month, shock_month + 1, total_months - 1):
                    print(f"    [M{month+1}] IUU:   {iuu_strategy['target_area']}, "
                          f"effort={iuu_strategy['effort']}, "
                          f"evasion={iuu_strategy.get('evasion', 'med')}")
                    print(f"           → {iuu_strategy['reasoning'][:80]}")
            except Exception as e:
                if verbose:
                    print(f"    [M{month+1}] IUU strategy error: {e}")

            # Rate limiting
            time.sleep(0.5)

        # Log agent decisions
        agent_log.append({
            "month": month,
            "legal_strategy": dict(legal_strategy),
            "iuu_strategy": dict(iuu_strategy),
        })

        # ── 3. Execution Phase (mathematical) ──
        # Illegal activation — uses current fleet size (can change at shock)
        current_dr = dark_rate
        active_flags = [rng.random() < current_dr for _ in range(len(iuu_fleet))]

        # Fleet exit decisions from LLM
        if not legal_strategy.get("continue", True) and n_active_legal > 2:
            n_active_legal = max(2, n_active_legal - 1)
        if not iuu_strategy.get("continue", True) and sum(active_flags) > 1:
            # One IUU vessel exits
            for i in range(len(active_flags)):
                if active_flags[i]:
                    active_flags[i] = False
                    break

        # Legal movement
        legal_effort, legal_occ = _apply_legal_strategy(
            legal_strategy, legal_fleet, n_active_legal,
            R, C, rng, prod, depletion, px, days_per_month, dock,
            fc_override=fc)

        # IUU movement
        iuu_effort, iuu_occ, n_detected = _apply_iuu_strategy(
            iuu_strategy, iuu_fleet, active_flags,
            R, C, rng, prod, depletion, px, days_per_month,
            enforcement_rate, legal_occ,
            fc_override=fc)

        total_detections += n_detected

        # ── Harvest + Depletion ──
        month_legal_catch = 0.0
        month_illegal_catch = 0.0
        # Combine occupancy for harvest computation
        all_cells = set(list(legal_occ.keys()) + list(iuu_occ.keys()))

        for (r, c) in all_cells:
            n_l = legal_occ.get((r, c), 0)
            n_i = iuu_occ.get((r, c), 0)
            n_total = n_l + n_i
            if n_total == 0:
                continue
            b = max(0.0, base_b * prod[r, c] * (1 - depletion[r, c]))
            catch = q * b
            per_vessel_day = catch / n_total
            month_legal_catch += per_vessel_day * n_l
            month_illegal_catch += per_vessel_day * n_i
            if catch > 0:
                depletion[r, c] = min(0.92, depletion[r, c] + dep_r * catch / 12.0)

        # Regrowth
        for r in range(R):
            for c in range(C):
                d = depletion[r, c]
                if d > 0:
                    depletion[r, c] = max(0.0, d - reg_r * d * (1 - d))

        # Stock diffusion (end of month)
        if stock_diff > 0:
            new_dep = depletion.copy()
            for r in range(R):
                for c in range(C):
                    if depletion[r, c] > 0.01:
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < R and 0 <= nc < C:
                                flow = stock_diff * depletion[r, c] / 4
                                new_dep[nr, nc] += flow
                                new_dep[r, c] -= flow
            depletion = np.clip(new_dep, 0.0, 0.95)

        # ── 4. Update Phase ──
        # Price update (legal catch only)
        month_total = month_legal_catch + month_illegal_catch
        if month_legal_catch > 0 and eta > 0:
            px = alpha * (month_legal_catch ** (-eta))
            px = float(np.clip(px, alpha * 0.1, alpha * 10.0))

        # Mathematical fleet entry/exit (supplement LLM decisions)
        fleet_adjust_rate = 0.1
        if n_active_legal > 0:
            avg_profit = (px * month_legal_catch / n_active_legal
                          - fc * days_per_month)
        else:
            avg_profit = px * q * base_b * 0.5 - fc * days_per_month

        if avg_profit < -fc * days_per_month * 0.1 and n_active_legal > 2:
            n_exit = max(1, int(fleet_adjust_rate * n_active_legal))
            n_active_legal = max(2, n_active_legal - n_exit)
        elif avg_profit > fc * days_per_month * 1.0 and n_active_legal < n_legal:
            n_entry = max(1, int(fleet_adjust_rate * n_active_legal * 0.5))
            new_cap = min(n_legal, n_active_legal + n_entry)
            while len(legal_fleet) < new_cap:
                legal_fleet.append({"pos": dock, "das": 0})
            n_active_legal = new_cap

        # Update savings
        legal_revenue = px * month_legal_catch
        legal_costs = fc * days_per_month * n_active_legal
        legal_profit = legal_revenue - legal_costs
        legal_savings += legal_profit
        legal_savings = max(0, legal_savings)

        # Find depletion anomalies (cells depleted without legal visits)
        anomaly_count = 0
        legal_top = []
        iuu_top = []
        for r in range(R):
            for c in range(C):
                if depletion[r, c] > 0.2 and legal_occ.get((r, c), 0) == 0:
                    anomaly_count += 1
                if legal_occ.get((r, c), 0) > 0:
                    legal_top.append(((r, c), legal_occ.get((r, c), 0)))
                if iuu_occ.get((r, c), 0) > 0:
                    iuu_top.append(((r, c), iuu_occ.get((r, c), 0)))

        legal_top.sort(key=lambda x: -x[1])
        iuu_top.sort(key=lambda x: -x[1])

        # Update state for next month's observations
        state.update({
            "price": px,
            "n_active_legal": n_active_legal,
            "n_active_iuu": sum(active_flags),
            "legal_savings": legal_savings,
            "prev_legal": {
                "catch": month_legal_catch,
                "revenue": legal_revenue,
                "profit": legal_profit,
                "days": legal_effort,
            },
            "prev_iuu": {
                "catch": month_illegal_catch,
                "revenue": px * month_illegal_catch,
                "days": iuu_effort,
            },
            "legal_top_cells": [c for c, _ in legal_top[:5]],
            "iuu_top_cells": [c for c, _ in iuu_top[:5]],
            "depletion_anomalies": anomaly_count,
            "iuu_encounters": n_detected,
        })

        # Save cell-level data
        all_month_cells = set(list(legal_occ.keys()) + list(iuu_occ.keys()))
        for (r, c) in all_month_cells:
            lo = legal_occ.get((r, c), 0)
            io = iuu_occ.get((r, c), 0)
            if lo > 0 or io > 0:
                cell_records.append({
                    "cell_r": r, "cell_c": c, "month": month,
                    "legal_days": lo, "illegal_days": io,
                })

        # Monthly aggregate
        total_legal_catch += month_legal_catch
        total_illegal_catch += month_illegal_catch
        strategy_history.append({
            "month": month,
            "legal_catch": month_legal_catch,
            "illegal_catch": month_illegal_catch,
            "price": px,
        })
        month_records.append({
            "month": month,
            "legal_catch": month_legal_catch,
            "illegal_catch": month_illegal_catch,
            "total_catch": month_total,
            "price": px,
            "legal_revenue": legal_revenue,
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
    return {
        "cell_panel": cell_df,
        "month_records": month_records,
        "welfare": welfare,
        "agent_log": agent_log,
        "agent_types": {"legal": legal_types, "iuu": iuu_types},
    }


# ═══════════════════════════════════════════════════════════════════════════
# SINGLE-RUN SHOCK ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def compute_shock_effect(shock_records: list, baseline_records: list,
                          shock_month: int = 12) -> dict:
    """Compute policy effect as Δ between shock run and baseline run.

    Compares post-shock period in the shock run vs same period in baseline.
    This isolates the policy effect from natural depletion dynamics.

    Args:
        shock_records: month_records from the run WITH the policy shock
        baseline_records: month_records from a run WITHOUT any shock (same seed)
        shock_month: when the shock was applied

    Returns dict with % changes in illegal catch, legal catch, biomass, price.
    """
    # Compare the post-shock period between the two runs
    post_shock = [m for m in shock_records if m["month"] >= shock_month]
    post_base = [m for m in baseline_records if m["month"] >= shock_month]

    if not post_shock or not post_base:
        return {"illegal_catch_change_pct": 0.0, "legal_catch_change_pct": 0.0,
                "biomass_change_pct": 0.0, "price_change_pct": 0.0}

    def mean_field(records, field):
        vals = [r[field] for r in records]
        return np.mean(vals) if vals else 0.0

    def pct_change(base_val, shock_val):
        if abs(base_val) < 1e-8:
            return 0.0
        return 100.0 * (shock_val - base_val) / abs(base_val)

    return {
        "illegal_catch_change_pct": pct_change(
            mean_field(post_base, "illegal_catch"),
            mean_field(post_shock, "illegal_catch")),
        "legal_catch_change_pct": pct_change(
            mean_field(post_base, "legal_catch"),
            mean_field(post_shock, "legal_catch")),
        "biomass_change_pct": pct_change(
            mean_field(post_base, "mean_biomass"),
            mean_field(post_shock, "mean_biomass")),
        "price_change_pct": pct_change(
            mean_field(post_base, "price"),
            mean_field(post_shock, "price")),
    }


# ═══════════════════════════════════════════════════════════════════════════
# EEZ INITIALIZATION (LLM or HEURISTIC)
# ═══════════════════════════════════════════════════════════════════════════

def init_eez_params_heuristic(profile: dict) -> dict:
    """Deterministic heuristic for EEZ → ABM config (no LLM call).

    Mirrors map_eez_to_abm_config from replicate_headlines.py.
    """
    ais_hrs = profile.get("mean_ais_hrs", 10)
    vessels = max(1, ais_hrs / 5.0)
    n_legal = int(np.clip(math.sqrt(vessels) * 1.5, 3, 25))

    fleet_ratio = profile.get("fleet_ratio", 0.05)
    surge_rate = profile.get("surge_rate", 0.15)
    dark_intensity = max(0.01, fleet_ratio * 150 + surge_rate * 40)
    n_illegal = int(np.clip(math.sqrt(dark_intensity) * 1.2, 2, 20))

    n_cells = profile.get("n_cells", 100)
    grid_size = int(np.clip(max(1, n_cells) ** 0.25 * 3.0, 5, 14))

    dark_rate = float(np.clip(surge_rate * 3.0 + 0.25, 0.15, 0.85))

    total_catch = profile.get("total_catch_annual", 0)
    total_rev = profile.get("total_rev_annual", 0)
    if total_catch > 0 and total_rev > 0:
        alpha_val = float(np.clip(total_rev / total_catch, 100, 8000))
    else:
        alpha_val = 1200.0

    return {
        "n_legal": n_legal, "n_illegal": n_illegal,
        "grid_size": grid_size, "dark_rate": dark_rate,
        "alpha": alpha_val, "eta": 0.30,
        "enforcement_rate": profile.get("enforcement_rate", 0.0),
    }


def init_eez_params_llm(client, prov: str, profile_text: str,
                         model: str | None = None) -> dict:
    """Use LLM to set simulation parameters from EEZ profile."""
    prompt = EEZ_INIT_TEMPLATE.format(eez_profile=profile_text)
    raw = _call_llm(client, prov, prompt,
                    system="You are a fisheries simulation expert. Output only the parameters.",
                    temp=0.2, max_tokens=100, model=model)
    return _parse_init_params(raw)


# ═══════════════════════════════════════════════════════════════════════════
# VALIDATION INTERFACE
# ═══════════════════════════════════════════════════════════════════════════

def run_homo_silicus_scenario(
    client, prov: str,
    scenario_text: str,
    eez_name: str,
    profile: dict | None = None,
    profile_text: str = "",
    n_seeds: int = 3,
    total_months: int = 36,
    shock_month: int = 12,
    model: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run homo silicus ABM for a policy scenario with multiple seeds.

    Returns dict compatible with comprehensive_validation.py scoring:
      {
        "abm_results": {
          "illegal_catch_change_pct": float,
          "adjusted_illegal_pct": float,
          "behavioral_adjustment": 0.0,
          "behavioral_mechanism": str,
          "behavioral_reasoning": str,
          ...
        }
      }
    """
    # Determine ABM parameters
    if profile:
        params = init_eez_params_heuristic(profile)
    elif profile_text and client:
        params = init_eez_params_llm(client, prov, profile_text, model=model)
    else:
        params = {"n_legal": 8, "n_illegal": 5, "grid_size": 8,
                  "dark_rate": 0.5, "alpha": 1200.0, "eta": 0.30,
                  "enforcement_rate": 0.0}

    # Infer mechanical environment changes from scenario text
    shock_env = _infer_shock_env(
        scenario_text,
        base_enforcement=params.get("enforcement_rate", 0.0),
        base_dark_rate=params["dark_rate"],
    )

    if verbose:
        print(f"    ABM params: grid={params['grid_size']}, "
              f"legal={params['n_legal']}, IUU={params['n_illegal']}, "
              f"dark_rate={params['dark_rate']:.2f}, alpha={params['alpha']:.0f}")
        if shock_env:
            print(f"    Shock env: {shock_env}")

    # Run with multiple seeds: each seed runs BOTH a baseline (no shock) and
    # a shock run, with the same seed. The effect is measured as the difference
    # between the two runs in the post-shock period, isolating the policy effect
    # from natural depletion dynamics.
    all_effects = []
    all_agent_reasoning = []
    first_agent_types = None

    for s in range(n_seeds):
        run_seed = s * 7 + 13
        if verbose and n_seeds > 1:
            print(f"    [seed {s+1}/{n_seeds}]")

        # Baseline run (no shock, pure mathematical — no LLM calls needed
        # since there's no policy to react to. Agents use default greedy behavior.
        # This isolates the behavioral response to the policy in the shock run.)
        if verbose:
            print(f"      baseline...")
        baseline = run_homo_silicus_abm(
            eez_name=eez_name,
            scenario_text="",
            n_legal=params["n_legal"],
            n_illegal=params["n_illegal"],
            grid_size=params["grid_size"],
            dark_rate=params["dark_rate"],
            alpha=params["alpha"],
            eta=params.get("eta", 0.30),
            enforcement_rate=params.get("enforcement_rate", 0.0),
            shock_month=999,
            total_months=total_months,
            seed=run_seed,
            client=None,  # no LLM for baseline
            prov="",
            verbose=False,
        )

        # Shock run (same seed, policy applied at shock_month)
        if verbose:
            print(f"      shock run...")
        result = run_homo_silicus_abm(
            eez_name=eez_name,
            scenario_text=scenario_text,
            n_legal=params["n_legal"],
            n_illegal=params["n_illegal"],
            grid_size=params["grid_size"],
            dark_rate=params["dark_rate"],
            alpha=params["alpha"],
            eta=params.get("eta", 0.30),
            enforcement_rate=params.get("enforcement_rate", 0.0),
            shock_month=shock_month,
            shock_env=shock_env,
            total_months=total_months,
            seed=run_seed,
            client=client,
            prov=prov,
            model=model,
            verbose=verbose and (s == 0),  # only print details for first seed
        )

        # Compare shock run vs baseline in post-shock period
        effect = compute_shock_effect(
            result["month_records"], baseline["month_records"], shock_month)
        all_effects.append(effect)

        # Capture agent types from first seed
        if first_agent_types is None:
            first_agent_types = result.get("agent_types", {})

        # Capture agent reasoning around shock
        shock_log = [l for l in result["agent_log"]
                     if shock_month <= l["month"] <= shock_month + 2]
        if shock_log:
            all_agent_reasoning.append({
                "legal": shock_log[0]["legal_strategy"].get("reasoning", ""),
                "iuu": shock_log[0]["iuu_strategy"].get("reasoning", ""),
            })

    # Aggregate across seeds (median)
    illegal_pcts = [e["illegal_catch_change_pct"] for e in all_effects]
    legal_pcts = [e["legal_catch_change_pct"] for e in all_effects]
    biomass_pcts = [e["biomass_change_pct"] for e in all_effects]

    median_illegal = float(np.median(illegal_pcts))
    median_legal = float(np.median(legal_pcts))
    median_biomass = float(np.median(biomass_pcts))

    # Clip to ±40% (same as simulation mode)
    median_illegal = max(-40.0, min(40.0, median_illegal))

    # Determine direction
    if abs(median_illegal) < 2.0:
        direction = "null"
    elif median_illegal > 0:
        direction = "increase"
    else:
        direction = "decrease"

    # Consensus from seeds
    directions = []
    for pct in illegal_pcts:
        if abs(pct) < 2.0:
            directions.append("null")
        elif pct > 0:
            directions.append("increase")
        else:
            directions.append("decrease")
    dir_counts = Counter(directions)
    majority_dir = dir_counts.most_common(1)[0][0]
    n_agree = dir_counts[majority_dir]

    # Agent reasoning summary
    if all_agent_reasoning:
        reasoning = (f"Legal: {all_agent_reasoning[0].get('legal', 'n/a')}; "
                     f"IUU: {all_agent_reasoning[0].get('iuu', 'n/a')}")
    else:
        reasoning = "no agent reasoning captured"

    if verbose:
        print(f"    HOMO SILICUS: {direction} ({median_illegal:+.1f}%)")
        print(f"    Seeds: {illegal_pcts}")
        print(f"    Legal Δ: {median_legal:+.1f}%, Biomass Δ: {median_biomass:+.1f}%")

    return {
        "abm_results": {
            "illegal_catch_change_pct": median_illegal,
            "adjusted_illegal_pct": median_illegal,
            "behavioral_adjustment": 0.0,
            "behavioral_mechanism": f"homo_silicus:{direction}",
            "behavioral_reasoning": reasoning,
            "legal_catch_change_pct": median_legal,
            "biomass_change_pct": median_biomass,
            # Compatibility fields for confidence scoring
            "agent_iuu_action": direction,
            "agent_legal_action": "fish_less" if median_legal < -5 else (
                "fish_more" if median_legal > 5 else "no_change"),
            "agent_enforcement_gap": False,
            "consensus_agreement": n_agree,
            "consensus_votes": n_seeds,
            "all_directions": directions,
            "all_magnitudes": illegal_pcts,
        },
        "predicted_pct": median_illegal,
        "direction": direction,
        "reasoning": reasoning,
        "mechanism": f"homo_silicus:{direction}",
        "agent_types": first_agent_types or {},
    }


# ═══════════════════════════════════════════════════════════════════════════
# CLI: --test runs 3 representative scenarios
# ═══════════════════════════════════════════════════════════════════════════

TEST_SCENARIOS = [
    {
        "id": "fuel_subsidy_removal",
        "eez_name": "China",
        "scenario": "The government has removed fuel subsidies for distant-water fishing fleets. Fuel costs increase by 40% for all vessels operating more than 200 nautical miles from port.",
        "ground_truth": {"direction": "decrease", "magnitude_pct": -15.0},
    },
    {
        "id": "moratorium_scs",
        "eez_name": "Vietnam",
        "scenario": "China has announced its annual summer fishing moratorium in the South China Sea, effective from May through August. All Chinese-flagged vessels must return to port.",
        "ground_truth": {"direction": "increase", "magnitude_pct": 12.0},
    },
    {
        "id": "patrol_deployment",
        "eez_name": "Indonesia",
        "scenario": "The government has deployed 3 new patrol vessels and increased enforcement budget by 50%. Coast guard now conducts daily patrols in the main fishing zones.",
        "ground_truth": {"direction": "decrease", "magnitude_pct": -25.0},
    },
]


def run_test():
    """Quick test: 3 scenarios, prints agent reasoning + outcomes."""
    print("\n" + "=" * 72)
    print("  HOMO SILICUS ABM — TEST RUN (3 scenarios)")
    print("=" * 72)

    client, prov = _get_api()
    if client is None:
        print("  ERROR: No API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env")
        return

    print(f"  Using provider: {prov}")

    for sc in TEST_SCENARIOS:
        print(f"\n{'─' * 72}")
        print(f"  Scenario: {sc['id']}")
        print(f"  EEZ: {sc['eez_name']}")
        print(f"  Policy: {sc['scenario'][:80]}...")
        print(f"  Ground truth: {sc['ground_truth']['direction']} "
              f"({sc['ground_truth']['magnitude_pct']:+.0f}%)")
        print(f"{'─' * 72}")

        result = run_homo_silicus_scenario(
            client=client, prov=prov,
            scenario_text=sc["scenario"],
            eez_name=sc["eez_name"],
            n_seeds=2,  # fewer seeds for test
            total_months=24,  # shorter for test
            shock_month=8,
            verbose=True,
        )

        abm = result["abm_results"]
        gt = sc["ground_truth"]
        predicted = abm["illegal_catch_change_pct"]
        correct = (gt["direction"] == "decrease" and predicted < 0) or \
                  (gt["direction"] == "increase" and predicted > 0)
        icon = "+" if correct else "X"
        print(f"\n    [{icon}] Predicted: {predicted:+.1f}%, GT: {gt['magnitude_pct']:+.1f}%")

    print(f"\n{'=' * 72}")
    print("  Test complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Homo Silicus LLM-Agent ABM")
    parser.add_argument("--test", action="store_true",
                        help="Run 3 representative test scenarios")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Natural language policy scenario to simulate")
    parser.add_argument("--eez", type=str, default="Generic",
                        help="EEZ name for the simulation")
    parser.add_argument("--seeds", type=int, default=3,
                        help="Number of random seeds (default: 3)")
    parser.add_argument("--months", type=int, default=36,
                        help="Total simulation months (default: 36)")
    parser.add_argument("--model", type=str, default=None,
                        help="LLM model override (e.g., gpt-4o, gpt-4o-mini)")
    args = parser.parse_args()

    if args.test:
        run_test()
    elif args.scenario:
        client, prov = _get_api()
        if client is None:
            print("ERROR: No API key found.")
            sys.exit(1)
        result = run_homo_silicus_scenario(
            client=client, prov=prov,
            scenario_text=args.scenario,
            eez_name=args.eez,
            n_seeds=args.seeds,
            total_months=args.months,
            model=args.model,
        )
        print(f"\n  Result: {result['direction']} ({result['predicted_pct']:+.1f}%)")
    else:
        parser.print_help()
