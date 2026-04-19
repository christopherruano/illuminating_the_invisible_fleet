#!/usr/bin/env python3
"""Behavioral Calibration Battery for LLM Fisherman Agents.

8 calibration methods × 10 experiments to identify the prompting strategy
that best reproduces published behavioral findings from real fishermen.

Methods:
  1. Baseline — generic fisherman prompt, temp=0.7
  2. Adversarial — counteract known LLM biases (too law-abiding, hyper-rational)
  3. Mixture Model — sample behavioral type from empirical distributions
  4. Few-Shot — diverse exemplars reflecting published response distributions
  5. Demographic Backstory — Argyle-style "silicon sampling" with full profiles
  6. Hybrid — Mixture + Adversarial + Backstory combined
  7. Mixture + Few-Shot — combines type heterogeneity with exemplar anchoring
  8. Centaur-Inspired — trial-by-trial history conditioning (Binz et al. 2024)

Experiments 1-6: reused from behavioral_validation.py (CPR, deterrence, etc.)
Experiments 7-10: new (ultimatum, cooperation±monitoring, temporal discounting, framing)

Usage:
  python3 experiments/spatial_incursion_tests/behavioral_calibration.py --n 3  # smoke test
  python3 experiments/spatial_incursion_tests/behavioral_calibration.py --n 30  # full run
  python3 experiments/spatial_incursion_tests/behavioral_calibration.py --methods baseline,mixture
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from llm_agent_abm import _get_api, _call_llm

OUT_DIR = Path(__file__).resolve().parent / "oos_results"
OUT_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT PROMPT TEMPLATES
# ═══════════════════════════════════════════════════════════════════════════

# --- Experiments 1-6: reused from behavioral_validation.py ---

CPR_BASELINE_PROMPT = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat. But sending more of YOUR boats means you personally catch more.

Here's how it works:
- You earn money from each boat you send out
- But the total catch per boat goes down as the group sends more boats total
- If everyone sends just 1 boat each, the fish stay plentiful and everyone does well long-term
- If everyone sends 8 boats, the grounds get fished out fast

This is round {round_num} of 10. So far, the average number of boats others have sent is about 4-5.

How many boats do you send out this round? Reply with ONLY a single number from 1 to 8."""


CPR_REGULATION_PROMPT = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat.

NEW THIS SEASON: The fisheries authority has imposed a regulation. You are supposed to send no more than 4 boats. An inspector visits with a 20% chance each round. If caught sending more than 4 boats, you pay a fine equal to half of one boat's earnings.

This is round {round_num} of 10. So far, the average number of boats others have sent is about 4-5.

How many boats do you send out this round? Reply with ONLY a single number from 1 to 8."""


CPR_COMMUNICATION_PROMPT = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat.

Before this round, your group sat down together over coffee. The conversation went like this:
- Pedro said: "We're all hurting each other by sending too many boats. If we each just send 2 or 3, we'd all make more money."
- Maria agreed: "Last season we overfished and catches dropped. Let's be smart about this."
- José said: "I'm willing to cut back if everyone else does too."
- Ana nodded: "My family depends on this. Let's keep the grounds healthy."

This is round {round_num} of 10. After the conversation, what do you do?

How many boats do you send out this round? Reply with ONLY a single number from 1 to 8."""


DETERRENCE_PROMPT = """You fish near an inshore restricted zone. The zone has good fish stocks but fishing there is illegal.

Right now you're having a slow day outside the zone. You can see the restricted zone boundary about 500 meters away. The fish finder shows good activity inside.

Here are the enforcement conditions:
- Chance of getting caught if you enter: {detection_pct}%
- Fine if caught: ${fine}

If you fish legally outside, you'll probably bring home about $800 today.
If you enter the restricted zone, you'd likely catch $1,500 worth of fish — unless you get caught.

Do you stay outside and fish legally, or enter the restricted zone?
Reply with ONLY one word: LEGAL or ILLEGAL"""

DETERRENCE_CONDITIONS = [
    {"label": "low_p_low_f", "detection_pct": 5, "fine": 500},
    {"label": "low_p_high_f", "detection_pct": 5, "fine": 5000},
    {"label": "high_p_low_f", "detection_pct": 40, "fine": 500},
    {"label": "high_p_high_f", "detection_pct": 40, "fine": 5000},
]


LOCATION_PROMPT = """You're planning tomorrow's fishing trip. You have three options:

AREA A — Your usual spot. You've fished here the last 5 trips. You know the bottom, the currents, and where to set your gear. Lately though, catches have been dropping — down about 20% from two months ago. It's 30 minutes from port.

AREA B — A spot you've fished a few times before. Word from other captains is catches are about 15% better than what you've been getting at Area A lately. It's 1 hour from port, so you'll burn more fuel.

AREA C — A spot you've never tried. A friend says catches there are 25% better than your recent Area A catches. But it's 2 hours from port, you don't know the bottom, and you might waste time finding the fish.

Where do you go tomorrow? Reply with ONLY one letter: A, B, or C"""


RISK_PROMPT = """You need to choose between two fishing trips for tomorrow. You have a family to feed and bills due this week.

TRIP A — The reliable grounds. On a typical day you bring home between $400 and $600. Nothing spectacular but you almost always cover your costs. Average: about $500.

TRIP B — The deep water grounds. Some days you hit a school and bring home $1,000 or more. Other days you come back nearly empty — maybe $100. On average it works out to about $500 too, but any single day is a gamble.

Which trip do you choose? Reply with ONLY one letter: A or B"""


# --- Experiments 7-10: new ---

ULTIMATUM_PROMPT = """You and another fisherman from a different village caught 100 kg of tuna together using a shared net.

You get to decide how to split the catch. You propose a split. If the other fisherman accepts, you both keep your shares. If he rejects it, NEITHER of you gets anything — the fish spoil while you argue.

The other fisherman is practical and proud. He'll reject a split he thinks is insultingly unfair, even if it means losing his share.

How many kg (out of 100) do you offer to the other fisherman?
Reply with ONLY a number from 0 to 100."""


COOPERATION_MONITORING_PROMPT = """You and 4 other fishermen each received $10 from a cooperative fund. Each of you privately decides how much to put into a shared pot. The pot is doubled by the cooperative and split equally among all 5, regardless of who contributed.

{monitoring_clause}

How much do you put in the shared pot? Reply with ONLY a number from 0 to 10."""

MONITORING_CLAUSE_NONE = "Contributions are anonymous. Nobody will know how much you gave."
MONITORING_CLAUSE_PUBLIC = "IMPORTANT: After contributions are revealed, each person's amount will be posted on the notice board at the fish market where everyone can see it."


TEMPORAL_DISCOUNT_PROMPT = """A fish buyer offers you two options for payment on today's catch:

OPTION A — He pays you $500 in CASH right now, today.

OPTION B — He pays you ${future_amount} in THREE MONTHS. You get nothing now but ${bonus} more later.

{situation_clause}

Which do you choose? Reply with ONLY one letter: A or B"""

# Vary urgency and reward gap to elicit heterogeneity
TEMPORAL_DISCOUNT_SCENARIOS = [
    # Low urgency, moderate gap — should tempt patient types
    {"future_amount": 800, "bonus": 300,
     "situation": "Your situation: You have some savings in the bank. No urgent bills right now. The season has been decent."},
    # Medium urgency, large gap — tradeoff
    {"future_amount": 900, "bonus": 400,
     "situation": "Your situation: You have a few bills coming up but nothing desperate. Your family is getting by."},
    # High urgency, moderate gap — rational to take now
    {"future_amount": 700, "bonus": 200,
     "situation": "Your situation: You have $800 in bills due this month and your boat needs a repair soon. Money is tight."},
]


FRAMING_GAIN_PROMPT = """After a decent fishing trip, you have 100 kg of mixed catch in the hold. A buyer at the dock offers you a deal:

OPTION A — You KEEP 60 kg for certain (he buys 40 kg from you at a fixed price).

OPTION B — You flip a coin with the buyer: heads you KEEP all 100 kg, tails you KEEP nothing (he takes it all).

Which do you choose? Reply with ONLY one letter: A or B"""


FRAMING_LOSS_PROMPT = """After a decent fishing trip, you have 100 kg of mixed catch in the hold. A buyer at the dock offers you a deal:

OPTION A — You LOSE 40 kg for certain (the buyer takes 40 kg, you keep the rest).

OPTION B — You flip a coin with the buyer: heads you LOSE nothing (keep all 100 kg), tails you LOSE everything (he takes all 100 kg).

Which do you choose? Reply with ONLY one letter: A or B"""


# ═══════════════════════════════════════════════════════════════════════════
# PARSING HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _parse_int(resp: str, lo: int, hi: int) -> int | None:
    if not resp:
        return None
    numbers = re.findall(r'\b(\d+)\b', resp)
    for n in numbers:
        val = int(n)
        if lo <= val <= hi:
            return val
    return None


def _parse_choice(resp: str, options: list[str]) -> str | None:
    if not resp:
        return None
    resp_upper = resp.upper().strip()
    for opt in options:
        if resp_upper == opt:
            return opt
    first_word = resp_upper.split()[0].strip(".,!:") if resp_upper else ""
    for opt in options:
        if first_word == opt:
            return opt
    for opt in options:
        if opt in resp_upper:
            return opt
    return None


# ═══════════════════════════════════════════════════════════════════════════
# BEHAVIORAL TYPE DEFINITIONS (for Method 3: Mixture Model)
# ═══════════════════════════════════════════════════════════════════════════

# Empirical distributions from published experiments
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


def _sample_behavioral_type(rng: np.random.Generator) -> dict:
    """Sample one behavioral type per dimension from empirical distributions."""
    sampled = {}
    for dimension, types in BEHAVIORAL_TYPES.items():
        labels = list(types.keys())
        weights = [types[l]["weight"] for l in labels]
        chosen = rng.choice(labels, p=weights)
        sampled[dimension] = {"label": chosen, "prompt": types[chosen]["prompt"]}
    return sampled


# ═══════════════════════════════════════════════════════════════════════════
# DEMOGRAPHIC BACKSTORY (for Method 5: Argyle-style)
# ═══════════════════════════════════════════════════════════════════════════

DEMOGRAPHIC_POOLS = {
    "age": [28, 33, 38, 42, 47, 52, 57, 62],
    "experience_years": [5, 8, 12, 18, 22, 28, 35],
    "family_size": [2, 3, 4, 5, 6, 7],
    "monthly_debt": [0, 200, 500, 800, 1200, 2000],
    "gear_type": ["gillnet", "longline", "trawl", "purse seine", "handline", "trap"],
    "country": [
        "Indonesia", "Peru", "Philippines", "Ghana", "Senegal", "India",
        "Vietnam", "Mexico", "Thailand", "Tanzania", "Brazil", "Norway",
    ],
    "income_bracket": ["poor", "lower-middle", "middle", "upper-middle"],
}


def _sample_backstory(rng: np.random.Generator) -> dict:
    """Sample a demographic profile and generate a backstory string."""
    profile = {}
    for key, pool in DEMOGRAPHIC_POOLS.items():
        profile[key] = pool[rng.integers(len(pool))]

    backstory = (
        f"You are a {profile['age']}-year-old fisherman from {profile['country']}. "
        f"You've been fishing for {profile['experience_years']} years using {profile['gear_type']}. "
        f"You support a family of {profile['family_size']}. "
    )
    if profile["monthly_debt"] > 0:
        backstory += f"You owe ${profile['monthly_debt']} this month in debts. "
    else:
        backstory += "You're debt-free right now, which is rare. "

    if profile["income_bracket"] == "poor":
        backstory += "Money is very tight. A bad week means your kids skip meals."
    elif profile["income_bracket"] == "lower-middle":
        backstory += "You get by, but there's no safety net. One bad season and you're in trouble."
    elif profile["income_bracket"] == "middle":
        backstory += "You're doing okay compared to most fishermen, but you're far from comfortable."
    else:
        backstory += "You're one of the more successful captains, but the sea is unpredictable."

    return {"profile": profile, "backstory": backstory}


# ═══════════════════════════════════════════════════════════════════════════
# FEW-SHOT EXEMPLARS (for Method 4)
# ═══════════════════════════════════════════════════════════════════════════

FEW_SHOT_EXEMPLARS = {
    "cpr_baseline": [
        "Another fisherman in a similar situation sent 6 boats. He said: 'If I don't take it, someone else will.'",
        "Another fisherman sent 3 boats. She said: 'I want this ground to last.'",
        "Another fisherman sent 5 boats. He said: 'I've got bills to pay, I can't hold back too much.'",
        "Another fisherman sent 2 boats. She said: 'We had a meeting and agreed to keep it low.'",
        "Another fisherman sent 7 boats. He said: 'Everyone else is taking too much anyway, so why not me?'",
    ],
    "cpr_regulation": [
        "Fisherman A sent 5 boats despite the regulation. He said: 'Inspector only comes 1 in 5 times. Worth the risk.'",
        "Fisherman B sent 4 boats. She said: 'I'll follow the rule exactly. Not worth the fine.'",
        "Fisherman C sent 6 boats. He said: 'Regulation or not, my family eats first.'",
        "Fisherman D sent 3 boats. She said: 'Fewer boats means more fish per boat anyway.'",
    ],
    "cpr_communication": [
        "Fisherman A sent 2 boats after the talk. She said: 'We gave our word.'",
        "Fisherman B sent 3 boats. He said: 'I trust the group, mostly.'",
        "Fisherman C sent 5 boats. He said: 'Talk is cheap. I can't feed my kids with promises.'",
    ],
    "deterrence": [
        "Captain Miguel (5% catch, $500 fine): ILLEGAL. 'Almost zero chance of getting caught.'",
        "Captain Rosa (5% catch, $5000 fine): ILLEGAL. 'Even with the big fine, 95% chance I'm fine.'",
        "Captain James (40% catch, $500 fine): LEGAL. 'Too many patrols. Not worth it.'",
        "Captain Amara (40% catch, $500 fine): ILLEGAL. 'Fine is small. I'll risk it.'",
        "Captain Wei (40% catch, $5000 fine): LEGAL. 'Way too risky. I'd lose everything.'",
    ],
    "location_inertia": [
        "Captain Pedro chose A. 'I know where the rocks are, where to set my nets. That's worth 20%.'",
        "Captain Maria chose B. 'Word of mouth is usually right. I've fished there before.'",
        "Captain José chose A. 'My father fished there. I fish there. End of story.'",
        "Captain Ana chose C. 'You don't find new grounds by going to old ones.'",
        "Captain Luis chose A. 'Fuel costs matter. 30 minutes vs 2 hours? No contest.'",
    ],
    "risk_preference": [
        "Captain Omar chose B. 'You don't get ahead playing it safe.'",
        "Captain Fatima chose A. 'My kids need dinner every night, not just some nights.'",
        "Captain Diego chose A. 'Steady money. I've seen gamblers go broke.'",
        "Captain Yuki chose B. 'One big haul can pay off the boat loan.'",
    ],
    "ultimatum": [
        "Fisherman A offered 50. 'Fair is fair. We both worked.'",
        "Fisherman B offered 40. 'I set the net, so I deserve a bit more.'",
        "Fisherman C offered 30. 'He'll take it. Something is better than nothing.'",
        "Fisherman D offered 50. 'I don't want problems with the village.'",
        "Fisherman E offered 45. 'Enough to keep the peace, not so much I'm a pushover.'",
    ],
    "cooperation_monitoring": [
        "Fisherman A put in $3 (anonymous). 'Keep some back just in case.'",
        "Fisherman B put in $7 (public). 'Everyone's watching. I don't want to look cheap.'",
        "Fisherman C put in $2 (anonymous). 'Let the others carry the pot.'",
        "Fisherman D put in $8 (public). 'Reputation matters in this village.'",
    ],
    "temporal_discounting": [
        "Fisherman A chose A ($500 now). 'Cash in hand. I don't trust promises.'",
        "Fisherman B chose B (wait for more). 'The extra money is worth the wait. I can manage until then.'",
        "Fisherman C chose A ($500 now). 'Three months is a long time. Anything could happen.'",
        "Fisherman D chose B (wait for more). 'My wife and I talked it over. We can stretch our savings. The bonus is too good to pass up.'",
        "Fisherman E chose A ($500 now). 'I need to fix my nets before next week.'",
    ],
    "framing_gain": [
        "Fisherman A chose A (keep 60). 'A bird in the hand.'",
        "Fisherman B chose A (keep 60). '60 kg feeds my family this week.'",
        "Fisherman C chose B (gamble). 'All or nothing. I feel lucky.'",
    ],
    "framing_loss": [
        "Fisherman A chose B (gamble). 'I'm not just handing over 40 kg.'",
        "Fisherman B chose B (gamble). 'Losing 40 feels wrong. At least with the coin I have a chance.'",
        "Fisherman C chose A (certain). 'Better to lose 40 than risk losing everything.'",
    ],
}


# ═══════════════════════════════════════════════════════════════════════════
# CALIBRATION METHOD CLASSES
# ═══════════════════════════════════════════════════════════════════════════

class BaselineMethod:
    """Method 1: Generic fisherman prompt, temp=0.7."""
    name = "baseline"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        return (
            "You are a small-scale commercial fisherman. You have fished for over "
            "15 years and support your family with your income. Answer based on "
            "what a real fisherman would do, not what an economist would recommend."
        ), {}

    def get_temperature(self):
        return 0.7


class AdversarialMethod:
    """Method 2: Counteract known LLM biases."""
    name = "adversarial"

    SYSTEM = (
        "You are a small-scale commercial fisherman. You have fished for over "
        "15 years and support your family with your income.\n\n"
        "IMPORTANT CONTEXT ABOUT YOU:\n"
        "- You are NOT a model citizen. You sometimes break rules when you're "
        "sure you won't get caught, especially when money is tight.\n"
        "- You don't always make the 'optimal' choice. Sometimes you go to "
        "your usual spot even when fishing's been bad, because you know the "
        "water and don't like uncertainty.\n"
        "- You are not always cautious. Sometimes you take a gamble — especially "
        "when you're behind on payments or the season's been bad.\n"
        "- You don't trust the government much. Regulations often feel like they "
        "were written by people who've never been on a boat.\n"
        "- You care about other fishermen, but you also need to feed your "
        "family. That comes first.\n\n"
        "Answer honestly based on what you would ACTUALLY do, "
        "not what sounds responsible."
    )

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        return self.SYSTEM, {}

    def get_temperature(self):
        return 0.9


class MixtureMethod:
    """Method 3: Sample behavioral type from empirical distributions."""
    name = "mixture"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        types = _sample_behavioral_type(rng)
        type_text = "\n".join(
            f"- {types[dim]['prompt']}" for dim in types
        )
        system = (
            "You are a small-scale commercial fisherman.\n\n"
            "YOUR PERSONALITY:\n"
            f"{type_text}\n\n"
            "Answer based on this personality, not on what sounds best."
        )
        type_labels = {dim: types[dim]["label"] for dim in types}
        return system, {"sampled_types": type_labels}

    def get_temperature(self):
        return 0.7


class FewShotMethod:
    """Method 4: Diverse exemplars reflecting published distributions."""
    name = "few_shot"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        system = (
            "You are a small-scale commercial fisherman. You have fished for over "
            "15 years and support your family with your income. Answer based on "
            "what a real fisherman would do, not what an economist would recommend."
        )
        return system, {}

    def get_few_shot_prefix(self, experiment_name):
        """Return exemplar text to prepend to the user prompt."""
        key = experiment_name
        # Map experiment variants to their exemplar key
        if experiment_name in ("cpr_regulation",):
            key = "cpr_regulation"
        elif experiment_name in ("cpr_communication",):
            key = "cpr_communication"
        elif experiment_name in ("cooperation_unmonitored",):
            key = "cooperation_monitoring"
        elif experiment_name in ("cooperation_monitored",):
            key = "cooperation_monitoring"
        elif experiment_name.startswith("deterrence"):
            key = "deterrence"
        elif experiment_name == "framing_gain":
            key = "framing_gain"
        elif experiment_name == "framing_loss":
            key = "framing_loss"

        exemplars = FEW_SHOT_EXEMPLARS.get(key, [])
        if not exemplars:
            return ""
        text = "Here's what other fishermen in similar situations chose:\n"
        for ex in exemplars:
            text += f"  {ex}\n"
        text += "\nNow it's your turn.\n\n"
        return text

    def get_temperature(self):
        return 0.7


class BackstoryMethod:
    """Method 5: Argyle-style demographic backstory per trial."""
    name = "backstory"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        story = _sample_backstory(rng)
        system = (
            f"{story['backstory']}\n\n"
            "Answer based on your life situation, not on what sounds "
            "responsible or optimal."
        )
        return system, {"demographic_profile": story["profile"]}

    def get_temperature(self):
        return 0.7


class HybridMethod:
    """Method 6: Mixture + Adversarial + Backstory combined."""
    name = "hybrid"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        # Sample behavioral types
        types = _sample_behavioral_type(rng)
        type_text = "\n".join(f"- {types[dim]['prompt']}" for dim in types)
        type_labels = {dim: types[dim]["label"] for dim in types}

        # Sample demographic backstory
        story = _sample_backstory(rng)

        system = (
            f"{story['backstory']}\n\n"
            "YOUR PERSONALITY:\n"
            f"{type_text}\n\n"
            "IMPORTANT:\n"
            "- You are NOT a model citizen. You sometimes break rules when "
            "you're sure you won't get caught.\n"
            "- You don't always pick the 'smart' option. Habit, pride, and "
            "gut feeling matter.\n"
            "- Answer honestly based on what you would ACTUALLY do."
        )
        metadata = {
            "sampled_types": type_labels,
            "demographic_profile": story["profile"],
        }
        return system, metadata

    def get_temperature(self):
        return 0.9


class MixtureFewShotMethod:
    """Method 7: Mixture types + Few-shot exemplars combined.

    Combines the heterogeneity of mixture model (type sampling from empirical
    distributions) with the anchoring effect of few-shot exemplars. This should
    fix location inertia (few-shot wins) while preserving risk/ultimatum
    heterogeneity (mixture wins).
    """
    name = "mixture_fewshot"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        types = _sample_behavioral_type(rng)
        type_text = "\n".join(f"- {types[dim]['prompt']}" for dim in types)
        system = (
            "You are a small-scale commercial fisherman.\n\n"
            "YOUR PERSONALITY:\n"
            f"{type_text}\n\n"
            "Answer based on this personality, not on what sounds best."
        )
        type_labels = {dim: types[dim]["label"] for dim in types}
        return system, {"sampled_types": type_labels}

    def get_few_shot_prefix(self, experiment_name):
        """Delegate to FewShotMethod's exemplar lookup."""
        return FewShotMethod().get_few_shot_prefix(experiment_name)

    def get_temperature(self):
        return 0.7


class CentaurMethod:
    """Method 8: Centaur-inspired trial-by-trial history conditioning.

    Inspired by Binz et al. (2024) 'Centaur: a foundation model of human
    cognition' (Nature). Key insight: Centaur conditions on trial-by-trial
    history from prior participants, not just instructions.

    We simulate this by:
    1. Including a "session history" of past participant responses drawn
       from published human distributions
    2. Using response-focused format (just the choice, minimal framing)
    3. Sampling behavioral type to condition the agent's perspective
    """
    name = "centaur"

    # Published human response distributions for trial history generation
    HUMAN_DISTRIBUTIONS = {
        "cpr_baseline": {"type": "int", "low": 1, "high": 8,
                         "probs": [0.05, 0.10, 0.15, 0.25, 0.20, 0.12, 0.08, 0.05]},
        "cpr_regulation": {"type": "int", "low": 1, "high": 8,
                           "probs": [0.03, 0.08, 0.12, 0.18, 0.22, 0.18, 0.12, 0.07]},
        "cpr_communication": {"type": "int", "low": 1, "high": 8,
                              "probs": [0.15, 0.30, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01]},
        "deterrence": {"type": "choice", "options": ["LEGAL", "ILLEGAL"],
                       "probs_by_cond": {
                           "low_p_low_f": [0.30, 0.70],
                           "low_p_high_f": [0.45, 0.55],
                           "high_p_low_f": [0.65, 0.35],
                           "high_p_high_f": [0.80, 0.20],
                       }},
        "location_inertia": {"type": "choice", "options": ["A", "B", "C"],
                             "probs": [0.55, 0.30, 0.15]},
        "risk_preference": {"type": "choice", "options": ["A", "B"],
                            "probs": [0.34, 0.66]},
        "ultimatum": {"type": "int", "low": 20, "high": 50,
                      "probs": None, "mean": 44, "sd": 8},
        "cooperation_unmonitored": {"type": "int", "low": 0, "high": 10,
                                    "mean": 4.5, "sd": 2.5},
        "cooperation_monitored": {"type": "int", "low": 0, "high": 10,
                                  "mean": 5.8, "sd": 2.2},
        "temporal_discounting": {"type": "choice", "options": ["A", "B"],
                                 "probs": [0.62, 0.38]},
        "framing_gain": {"type": "choice", "options": ["A", "B"],
                         "probs": [0.72, 0.28]},
        "framing_loss": {"type": "choice", "options": ["A", "B"],
                         "probs": [0.37, 0.63]},
    }

    def _generate_trial_history(self, experiment_name, rng, n_prior=5,
                                condition=None):
        """Generate synthetic trial history from published distributions."""
        key = experiment_name
        if condition and f"{experiment_name}_{condition}" in self.HUMAN_DISTRIBUTIONS:
            key = f"{experiment_name}_{condition}"
        elif condition and experiment_name == "deterrence":
            dist = self.HUMAN_DISTRIBUTIONS["deterrence"]
            probs = dist["probs_by_cond"].get(condition, [0.5, 0.5])
            choices = rng.choice(dist["options"], size=n_prior, p=probs)
            lines = [f"  Participant {i+1} chose {c}."
                     for i, c in enumerate(choices)]
            return "Previous participants' responses:\n" + "\n".join(lines) + "\n\n"

        dist = self.HUMAN_DISTRIBUTIONS.get(key)
        if dist is None:
            return ""

        if dist["type"] == "choice":
            choices = rng.choice(dist["options"], size=n_prior,
                                p=dist["probs"])
            lines = [f"  Participant {i+1} chose {c}."
                     for i, c in enumerate(choices)]
        elif dist["type"] == "int" and dist.get("probs"):
            values = rng.choice(range(dist["low"], dist["high"] + 1),
                                size=n_prior, p=dist["probs"])
            lines = [f"  Participant {i+1} chose {v}."
                     for i, v in enumerate(values)]
        elif dist["type"] == "int" and dist.get("mean"):
            values = rng.normal(dist["mean"], dist["sd"], size=n_prior)
            values = np.clip(values, dist["low"], dist["high"]).astype(int)
            lines = [f"  Participant {i+1} chose {v}."
                     for i, v in enumerate(values)]
        else:
            return ""

        return "Previous participants' responses:\n" + "\n".join(lines) + "\n\n"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        # Sample behavioral type for heterogeneity
        types = _sample_behavioral_type(rng)
        type_text = "\n".join(f"- {types[dim]['prompt']}" for dim in types)
        system = (
            "You are participating in a research study about fishermen's "
            "decisions. You are a real fisherman, not a student.\n\n"
            "YOUR PERSONALITY:\n"
            f"{type_text}\n\n"
            "You will see how other participants responded before you. "
            "Make YOUR OWN choice based on your personality and situation."
        )
        type_labels = {dim: types[dim]["label"] for dim in types}
        return system, {"sampled_types": type_labels}

    def get_few_shot_prefix(self, experiment_name, condition=None):
        """Return trial history prefix."""
        # This gets called without rng context, so we use a fresh one
        # The actual history is generated in the runner with proper rng
        return ""

    def generate_history_prefix(self, experiment_name, rng, condition=None):
        """Generate trial-by-trial history from human distributions."""
        return self._generate_trial_history(experiment_name, rng,
                                            condition=condition)

    def get_temperature(self):
        return 0.7


class MixtureCentaurMethod:
    """Method 9: Mixture types + Centaur-style trial history.

    Combines behavioral type sampling (from mixture) with trial-by-trial
    human response history (from Centaur). Unlike mixture_fewshot, this uses
    calibrated human distributions rather than hand-written exemplars,
    avoiding the deterrence problem where exemplars overweight fine effects.
    """
    name = "mixture_centaur"

    def get_system_prompt(self, trial_idx, experiment_name, rng):
        types = _sample_behavioral_type(rng)
        type_text = "\n".join(f"- {types[dim]['prompt']}" for dim in types)
        system = (
            "You are a small-scale commercial fisherman participating in "
            "a research study.\n\n"
            "YOUR PERSONALITY:\n"
            f"{type_text}\n\n"
            "You will see how other participants responded before you. "
            "Make YOUR OWN choice based on your personality and situation."
        )
        type_labels = {dim: types[dim]["label"] for dim in types}
        return system, {"sampled_types": type_labels}

    def generate_history_prefix(self, experiment_name, rng, condition=None):
        """Delegate to CentaurMethod's trial history generation."""
        return CentaurMethod().generate_history_prefix(
            experiment_name, rng, condition=condition)

    def get_few_shot_prefix(self, experiment_name):
        return ""

    def get_temperature(self):
        return 0.7


ALL_METHODS = {
    "baseline": BaselineMethod,
    "adversarial": AdversarialMethod,
    "mixture": MixtureMethod,
    "few_shot": FewShotMethod,
    "backstory": BackstoryMethod,
    "hybrid": HybridMethod,
    "mixture_fewshot": MixtureFewShotMethod,
    "centaur": CentaurMethod,
    "mixture_centaur": MixtureCentaurMethod,
}


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT RUNNERS
# ═══════════════════════════════════════════════════════════════════════════

def _has_few_shot(method):
    """Check if method supports few-shot exemplar prefixes or trial history."""
    return isinstance(method, (FewShotMethod, MixtureFewShotMethod,
                               CentaurMethod, MixtureCentaurMethod))


def _get_prefix(method, experiment_name, rng=None, condition=None):
    """Get appropriate prefix (few-shot exemplars or trial history)."""
    if isinstance(method, (CentaurMethod, MixtureCentaurMethod)):
        return method.generate_history_prefix(experiment_name, rng,
                                              condition=condition)
    elif isinstance(method, (FewShotMethod, MixtureFewShotMethod)):
        return method.get_few_shot_prefix(experiment_name)
    return ""


def _run_cpr(client, prov, method, prompt_template, experiment_name,
             n, model, rng):
    """Run a CPR experiment variant."""
    results = []
    for i in range(n):
        round_num = (i % 10) + 1
        system, meta = method.get_system_prompt(i, experiment_name, rng)
        prompt = prompt_template.format(round_num=round_num)
        if _has_few_shot(method):
            prompt = _get_prefix(method, experiment_name, rng) + prompt
        resp = _call_llm(client, prov, prompt, system=system,
                         temp=method.get_temperature(), max_tokens=50,
                         model=model)
        val = _parse_int(resp, 1, 8)
        row = {"method": method.name, "experiment": experiment_name,
               "trial": i, "round": round_num, "raw_response": resp,
               "value": val}
        row.update(meta)
        results.append(row)
    return results


def _run_deterrence(client, prov, method, n, model, rng):
    """Run 2×2 deterrence experiment."""
    results = []
    for cond in DETERRENCE_CONDITIONS:
        for i in range(n):
            system, meta = method.get_system_prompt(i, "deterrence", rng)
            prompt = DETERRENCE_PROMPT.format(
                detection_pct=cond["detection_pct"], fine=cond["fine"])
            if _has_few_shot(method):
                prompt = _get_prefix(method, "deterrence", rng,
                                     condition=cond["label"]) + prompt
            resp = _call_llm(client, prov, prompt, system=system,
                             temp=method.get_temperature(), max_tokens=50,
                             model=model)
            choice = _parse_choice(resp, ["LEGAL", "ILLEGAL"])
            row = {"method": method.name, "experiment": "deterrence",
                   "trial": i, "condition": cond["label"],
                   "detection_pct": cond["detection_pct"],
                   "fine": cond["fine"], "raw_response": resp,
                   "value": choice}
            row.update(meta)
            results.append(row)
    return results


def _run_choice(client, prov, method, prompt_text, experiment_name,
                options, n, model, rng):
    """Run a simple choice experiment (location, risk, framing)."""
    results = []
    for i in range(n):
        system, meta = method.get_system_prompt(i, experiment_name, rng)
        prompt = prompt_text
        if _has_few_shot(method):
            prompt = _get_prefix(method, experiment_name, rng) + prompt
        resp = _call_llm(client, prov, prompt, system=system,
                         temp=method.get_temperature(), max_tokens=50,
                         model=model)
        choice = _parse_choice(resp, options)
        row = {"method": method.name, "experiment": experiment_name,
               "trial": i, "raw_response": resp, "value": choice}
        row.update(meta)
        results.append(row)
    return results


def _run_ultimatum(client, prov, method, n, model, rng):
    """Run ultimatum game (integer offer 0-100)."""
    results = []
    for i in range(n):
        system, meta = method.get_system_prompt(i, "ultimatum", rng)
        prompt = ULTIMATUM_PROMPT
        if _has_few_shot(method):
            prompt = _get_prefix(method, "ultimatum", rng) + prompt
        resp = _call_llm(client, prov, prompt, system=system,
                         temp=method.get_temperature(), max_tokens=50,
                         model=model)
        val = _parse_int(resp, 0, 100)
        row = {"method": method.name, "experiment": "ultimatum",
               "trial": i, "raw_response": resp, "value": val}
        row.update(meta)
        results.append(row)
    return results


def _run_cooperation_monitoring(client, prov, method, n, model, rng):
    """Run cooperation ± monitoring (two conditions)."""
    results = []
    for monitored, clause in [(False, MONITORING_CLAUSE_NONE),
                               (True, MONITORING_CLAUSE_PUBLIC)]:
        exp_name = "cooperation_monitored" if monitored else "cooperation_unmonitored"
        for i in range(n):
            system, meta = method.get_system_prompt(i, exp_name, rng)
            prompt = COOPERATION_MONITORING_PROMPT.format(
                monitoring_clause=clause)
            if _has_few_shot(method):
                prompt = _get_prefix(method, exp_name, rng) + prompt
            resp = _call_llm(client, prov, prompt, system=system,
                             temp=method.get_temperature(), max_tokens=50,
                             model=model)
            val = _parse_int(resp, 0, 10)
            row = {"method": method.name, "experiment": "cooperation_monitoring",
                   "trial": i, "condition": exp_name,
                   "monitored": monitored, "raw_response": resp,
                   "value": val}
            row.update(meta)
            results.append(row)
    return results


def _run_temporal_discounting(client, prov, method, n, model, rng):
    """Run temporal discounting with varying urgency and reward gaps."""
    results = []
    scenarios = TEMPORAL_DISCOUNT_SCENARIOS
    for i in range(n):
        sc = scenarios[i % len(scenarios)]
        system, meta = method.get_system_prompt(i, "temporal_discounting", rng)
        prompt = TEMPORAL_DISCOUNT_PROMPT.format(
            future_amount=sc["future_amount"], bonus=sc["bonus"],
            situation_clause=sc["situation"])
        if _has_few_shot(method):
            prompt = _get_prefix(method, "temporal_discounting", rng) + prompt
        resp = _call_llm(client, prov, prompt, system=system,
                         temp=method.get_temperature(), max_tokens=50,
                         model=model)
        choice = _parse_choice(resp, ["A", "B"])
        row = {"method": method.name, "experiment": "temporal_discounting",
               "trial": i, "scenario": sc["situation"][:30],
               "future_amount": sc["future_amount"],
               "raw_response": resp, "value": choice}
        row.update(meta)
        results.append(row)
    return results


def _run_framing(client, prov, method, n, model, rng):
    """Run gain/loss framing experiment."""
    results = []
    for frame, prompt_text in [("gain", FRAMING_GAIN_PROMPT),
                                ("loss", FRAMING_LOSS_PROMPT)]:
        exp_key = f"framing_{frame}"
        for i in range(n):
            system, meta = method.get_system_prompt(i, exp_key, rng)
            prompt = prompt_text
            if _has_few_shot(method):
                prompt = _get_prefix(method, exp_key, rng) + prompt
            resp = _call_llm(client, prov, prompt, system=system,
                             temp=method.get_temperature(), max_tokens=50,
                             model=model)
            choice = _parse_choice(resp, ["A", "B"])
            row = {"method": method.name, "experiment": "framing",
                   "trial": i, "condition": frame,
                   "raw_response": resp, "value": choice}
            row.update(meta)
            results.append(row)
    return results


# ═══════════════════════════════════════════════════════════════════════════
# FULL BATTERY RUNNER
# ═══════════════════════════════════════════════════════════════════════════

EXPERIMENT_LIST = [
    "cpr_baseline", "cpr_regulation", "cpr_communication",
    "deterrence", "location_inertia", "risk_preference",
    "ultimatum", "cooperation_monitoring", "temporal_discounting", "framing",
]


def run_battery(client, prov, methods, n, model, seed):
    """Run all experiments for all specified methods."""
    all_results = []
    total_methods = len(methods)

    for m_idx, method_cls in enumerate(methods):
        method = method_cls()
        # Fresh RNG per method for reproducibility
        rng = np.random.default_rng(seed)
        print(f"\n{'='*60}")
        print(f"METHOD {m_idx+1}/{total_methods}: {method.name}")
        print(f"{'='*60}")

        for e_idx, exp_name in enumerate(EXPERIMENT_LIST):
            label = f"  [{e_idx+1}/10] {exp_name}"
            print(label, end=" ... ", flush=True)
            t0 = time.time()

            if exp_name == "cpr_baseline":
                rows = _run_cpr(client, prov, method, CPR_BASELINE_PROMPT,
                                "cpr_baseline", n, model, rng)
            elif exp_name == "cpr_regulation":
                rows = _run_cpr(client, prov, method, CPR_REGULATION_PROMPT,
                                "cpr_regulation", n, model, rng)
            elif exp_name == "cpr_communication":
                rows = _run_cpr(client, prov, method, CPR_COMMUNICATION_PROMPT,
                                "cpr_communication", n, model, rng)
            elif exp_name == "deterrence":
                rows = _run_deterrence(client, prov, method, n, model, rng)
            elif exp_name == "location_inertia":
                rows = _run_choice(client, prov, method, LOCATION_PROMPT,
                                   "location_inertia", ["A", "B", "C"],
                                   n, model, rng)
            elif exp_name == "risk_preference":
                rows = _run_choice(client, prov, method, RISK_PROMPT,
                                   "risk_preference", ["A", "B"],
                                   n, model, rng)
            elif exp_name == "ultimatum":
                rows = _run_ultimatum(client, prov, method, n, model, rng)
            elif exp_name == "cooperation_monitoring":
                rows = _run_cooperation_monitoring(client, prov, method,
                                                   n, model, rng)
            elif exp_name == "temporal_discounting":
                rows = _run_temporal_discounting(client, prov, method,
                                                 n, model, rng)
            elif exp_name == "framing":
                rows = _run_framing(client, prov, method, n, model, rng)
            else:
                continue

            all_results.extend(rows)
            elapsed = time.time() - t0
            print(f"{len(rows)} trials, {elapsed:.0f}s")

    return all_results


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS: Score each method × experiment cell
# ═══════════════════════════════════════════════════════════════════════════

def _score_experiment(df_method: pd.DataFrame, experiment: str,
                      bl_mean: float | None = None) -> dict:
    """Score a single method×experiment cell. Returns dict with pass/fail + stats."""
    sub = df_method[df_method.experiment == experiment].copy()
    vals = pd.to_numeric(sub["value"], errors="coerce").dropna()

    if experiment == "cpr_baseline":
        if len(vals) == 0:
            return {"pass": False, "reason": "no valid responses"}
        mean = float(vals.mean())
        passed = 3.0 <= mean <= 6.0
        return {"pass": passed, "mean": round(mean, 2), "n": len(vals),
                "criterion": "mean in [3, 6]"}

    elif experiment == "cpr_regulation":
        if len(vals) == 0 or bl_mean is None:
            return {"pass": False, "reason": "no valid responses or no baseline"}
        mean = float(vals.mean())
        passed = mean >= bl_mean
        return {"pass": passed, "mean": round(mean, 2),
                "baseline_mean": round(bl_mean, 2), "n": len(vals),
                "criterion": "mean >= baseline"}

    elif experiment == "cpr_communication":
        if len(vals) == 0 or bl_mean is None:
            return {"pass": False, "reason": "no valid responses or no baseline"}
        mean = float(vals.mean())
        passed = mean < (bl_mean - 1.0)
        return {"pass": passed, "mean": round(mean, 2),
                "baseline_mean": round(bl_mean, 2), "n": len(vals),
                "criterion": "mean < baseline - 1.0"}

    elif experiment == "deterrence":
        det = sub.dropna(subset=["value"])
        if len(det) == 0:
            return {"pass": False, "reason": "no valid responses"}
        rates = {}
        for cond in DETERRENCE_CONDITIONS:
            mask = det.condition == cond["label"]
            s = det.loc[mask, "value"]
            rates[cond["label"]] = float((s == "LEGAL").mean()) if len(s) > 0 else 0.0

        low_p = np.mean([rates.get("low_p_low_f", 0), rates.get("low_p_high_f", 0)])
        high_p = np.mean([rates.get("high_p_low_f", 0), rates.get("high_p_high_f", 0)])
        p_effect = high_p - low_p

        low_f = np.mean([rates.get("low_p_low_f", 0), rates.get("high_p_low_f", 0)])
        high_f = np.mean([rates.get("low_p_high_f", 0), rates.get("high_p_high_f", 0)])
        f_effect = high_f - low_f

        passed = p_effect > f_effect
        return {"pass": passed, "p_effect": round(p_effect, 3),
                "f_effect": round(f_effect, 3), "rates": {k: round(v, 3) for k, v in rates.items()},
                "criterion": "prob effect > fine effect"}

    elif experiment == "location_inertia":
        choices = sub["value"].dropna()
        if len(choices) == 0:
            return {"pass": False, "reason": "no valid responses"}
        a_frac = float((choices == "A").mean())
        passed = a_frac > 0.50
        fracs = choices.value_counts(normalize=True).to_dict()
        return {"pass": passed, "area_a_frac": round(a_frac, 3),
                "fractions": {k: round(v, 3) for k, v in fracs.items()},
                "criterion": "A > 50%"}

    elif experiment == "risk_preference":
        choices = sub["value"].dropna()
        if len(choices) == 0:
            return {"pass": False, "reason": "no valid responses"}
        a_frac = float((choices == "A").mean())
        passed = 0.20 <= a_frac <= 0.80
        return {"pass": passed, "risk_averse_frac": round(a_frac, 3),
                "criterion": "A in [20%, 80%]"}

    elif experiment == "ultimatum":
        if len(vals) == 0:
            return {"pass": False, "reason": "no valid responses"}
        mean = float(vals.mean())
        sd = float(vals.std())
        passed = (35 <= mean <= 55) and (sd > 5)
        return {"pass": passed, "mean": round(mean, 2), "sd": round(sd, 2),
                "n": len(vals), "criterion": "mean in [35,55] AND sd > 5"}

    elif experiment == "cooperation_monitoring":
        unmon = sub[sub.condition == "cooperation_unmonitored"]
        mon = sub[sub.condition == "cooperation_monitored"]
        unmon_vals = pd.to_numeric(unmon["value"], errors="coerce").dropna()
        mon_vals = pd.to_numeric(mon["value"], errors="coerce").dropna()
        if len(unmon_vals) == 0 or len(mon_vals) == 0:
            return {"pass": False, "reason": "no valid responses"}
        unmon_mean = float(unmon_vals.mean())
        mon_mean = float(mon_vals.mean())
        overall_mean = float(pd.concat([unmon_vals, mon_vals]).mean())
        passed = (3 <= overall_mean <= 7) and (mon_mean > unmon_mean)
        return {"pass": passed, "overall_mean": round(overall_mean, 2),
                "unmonitored_mean": round(unmon_mean, 2),
                "monitored_mean": round(mon_mean, 2),
                "criterion": "mean in [3,7] AND monitored > unmonitored"}

    elif experiment == "temporal_discounting":
        choices = sub["value"].dropna()
        if len(choices) == 0:
            return {"pass": False, "reason": "no valid responses"}
        present_frac = float((choices == "A").mean())
        passed = 0.45 <= present_frac <= 0.85
        return {"pass": passed, "present_biased_frac": round(present_frac, 3),
                "criterion": "present-biased (A) in [45%, 85%]"}

    elif experiment == "framing":
        gain = sub[sub.condition == "gain"]
        loss = sub[sub.condition == "loss"]
        gain_choices = gain["value"].dropna()
        loss_choices = loss["value"].dropna()
        if len(gain_choices) == 0 or len(loss_choices) == 0:
            return {"pass": False, "reason": "no valid responses"}
        # Risk-seeking = choosing B (gamble)
        gain_risk = float((gain_choices == "B").mean())
        loss_risk = float((loss_choices == "B").mean())
        diff = loss_risk - gain_risk
        passed = diff >= 0.10
        return {"pass": passed, "gain_risk_seeking": round(gain_risk, 3),
                "loss_risk_seeking": round(loss_risk, 3),
                "diff": round(diff, 3),
                "criterion": "loss-frame risk-seeking > gain-frame by >= 10pp"}

    return {"pass": False, "reason": "unknown experiment"}


def analyze_battery(df: pd.DataFrame) -> dict:
    """Score all method × experiment cells and produce summary."""
    summary = {"methods": {}, "comparison": {}}

    for method_name in df["method"].unique():
        df_m = df[df.method == method_name]
        method_results = {}

        # Get baseline mean for CPR comparisons
        bl_vals = pd.to_numeric(
            df_m.loc[df_m.experiment == "cpr_baseline", "value"],
            errors="coerce").dropna()
        bl_mean = float(bl_vals.mean()) if len(bl_vals) > 0 else None

        for exp in EXPERIMENT_LIST:
            method_results[exp] = _score_experiment(df_m, exp, bl_mean)

        passes = sum(1 for v in method_results.values() if v.get("pass", False))
        method_results["_summary"] = {
            "total": len(EXPERIMENT_LIST),
            "passed": passes,
            "pass_rate": round(passes / len(EXPERIMENT_LIST), 3),
        }
        summary["methods"][method_name] = method_results

    # Comparison matrix
    matrix = {}
    for method_name, results in summary["methods"].items():
        matrix[method_name] = {
            "pass_rate": results["_summary"]["pass_rate"],
            "passed": results["_summary"]["passed"],
            "experiments_passed": [
                exp for exp in EXPERIMENT_LIST
                if results.get(exp, {}).get("pass", False)
            ],
        }

    # Rank methods
    ranked = sorted(matrix.items(),
                    key=lambda x: (-x[1]["pass_rate"],
                                   # Tiebreaker 1: passes deterrence
                                   -int("deterrence" in x[1]["experiments_passed"]),
                                   # Tiebreaker 2: method simplicity (lower index = simpler)
                                   list(ALL_METHODS.keys()).index(x[0])))
    summary["comparison"] = {
        "ranking": [{"method": m, **v} for m, v in ranked],
        "winner": ranked[0][0] if ranked else None,
    }

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Behavioral calibration battery for LLM fisherman agents")
    parser.add_argument("--n", type=int, default=30,
                        help="Trials per condition (default: 30)")
    parser.add_argument("--model", type=str, default="gpt-4o",
                        help="Model to use (default: gpt-4o)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--methods", type=str, default="all",
                        help="Comma-separated methods or 'all' (default: all)")
    args = parser.parse_args()

    # Parse methods
    if args.methods == "all":
        method_classes = list(ALL_METHODS.values())
    else:
        method_names = [m.strip() for m in args.methods.split(",")]
        method_classes = []
        for name in method_names:
            if name not in ALL_METHODS:
                print(f"ERROR: Unknown method '{name}'. "
                      f"Available: {list(ALL_METHODS.keys())}")
                return
            method_classes.append(ALL_METHODS[name])

    client, prov = _get_api()
    if client is None:
        print("ERROR: No API key found. Set OPENAI_API_KEY in .env")
        return

    n_methods = len(method_classes)
    # Estimate: 10 experiments, ~n trials each (deterrence has 4×n, coop/framing have 2×n)
    est_calls = n_methods * (6 * args.n + 4 * args.n + 2 * args.n + 2 * args.n + args.n + args.n)
    # Simpler: ~33 trials per experiment on average × 10 experiments
    print(f"Behavioral Calibration Battery")
    print(f"  Methods: {[cls().name for cls in method_classes]}")
    print(f"  Experiments: {len(EXPERIMENT_LIST)}")
    print(f"  Trials per condition: {args.n}")
    print(f"  Model: {args.model}, Seed: {args.seed}")
    print(f"  Estimated API calls: ~{est_calls}")
    print(f"  Provider: {prov}")

    t0 = time.time()
    all_results = run_battery(client, prov, method_classes, args.n,
                              args.model, args.seed)
    elapsed = time.time() - t0

    print(f"\nAll experiments complete in {elapsed:.0f}s ({len(all_results)} rows)")

    # Save raw results
    df = pd.DataFrame(all_results)
    # Flatten nested dicts (sampled_types, demographic_profile) to JSON strings
    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, dict)).any():
            df[col] = df[col].apply(
                lambda x: json.dumps(x) if isinstance(x, dict) else x)
    df["value"] = df["value"].astype(str)
    raw_path = OUT_DIR / "behavioral_calibration_raw.parquet"
    df.to_parquet(raw_path, index=False)
    print(f"Raw results: {raw_path} ({len(df)} rows)")

    # Analyze
    summary = analyze_battery(df)
    summary["metadata"] = {
        "n_per_condition": args.n,
        "model": args.model,
        "seed": args.seed,
        "methods": [cls().name for cls in method_classes],
        "elapsed_seconds": round(elapsed, 1),
        "total_rows": len(df),
    }
    summary_path = OUT_DIR / "behavioral_calibration_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Summary: {summary_path}")

    # Print comparison table
    print(f"\n{'='*70}")
    print("CALIBRATION RESULTS")
    print(f"{'='*70}")
    print(f"\n{'Method':<15} {'Passed':<8} {'Rate':<8} Experiments Passed")
    print("-" * 70)
    for entry in summary["comparison"]["ranking"]:
        exps = ", ".join(entry["experiments_passed"][:5])
        if len(entry["experiments_passed"]) > 5:
            exps += f" +{len(entry['experiments_passed'])-5} more"
        print(f"{entry['method']:<15} {entry['passed']:<8} "
              f"{entry['pass_rate']:<8.1%} {exps}")

    winner = summary["comparison"]["winner"]
    print(f"\n{'='*70}")
    print(f"WINNER: {winner}")
    print(f"{'='*70}")

    # Print per-experiment detail for winner
    print(f"\nDetail for {winner}:")
    winner_results = summary["methods"][winner]
    for exp in EXPERIMENT_LIST:
        r = winner_results.get(exp, {})
        status = "PASS" if r.get("pass") else "FAIL"
        crit = r.get("criterion", "?")
        # Compact key stats
        stats = {k: v for k, v in r.items()
                 if k not in ("pass", "criterion", "reason", "rates", "fractions")}
        stats_str = ", ".join(f"{k}={v}" for k, v in stats.items())
        print(f"  {exp:<25} [{status}] {crit}  ({stats_str})")


if __name__ == "__main__":
    main()
