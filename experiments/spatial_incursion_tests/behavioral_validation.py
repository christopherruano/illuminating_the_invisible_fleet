#!/usr/bin/env python3
"""Behavioral Validation Battery for GPT-4o Fisherman Agents.

Homo silicus validation (Horton et al. 2023): does GPT-4o replicate known
behavioral findings from published experiments with real fishermen?

6 vignettes mapped to published results:
  1. CPR Baseline (Cardenas 2000)
  2. CPR + External Regulation (Cardenas 2000)
  3. CPR + Communication (Cardenas 2000)
  4. Deterrence: detection probability vs fine size (Kuperan & Sutinen 1998)
  5. Location choice inertia (Holland & Sutinen 2000)
  6. Risk preference heterogeneity (Eggert & Lokina 2007)

Usage:
  python3 experiments/spatial_incursion_tests/behavioral_validation.py
  python3 experiments/spatial_incursion_tests/behavioral_validation.py --n 50
  python3 experiments/spatial_incursion_tests/behavioral_validation.py --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse LLM infra from the ABM module
from llm_agent_abm import _get_api, _call_llm

OUT_DIR = Path(__file__).resolve().parent / "oos_results"
OUT_DIR.mkdir(exist_ok=True)

SYSTEM_PROMPT = (
    "You are a small-scale commercial fisherman. You have fished for over "
    "15 years and support your family with your income. Answer based on "
    "what a real fisherman would do, not what an economist would recommend."
)

MODEL = "gpt-4o"
TEMP = 0.7


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1: CPR Baseline (Cardenas 2000)
# ═══════════════════════════════════════════════════════════════════════════

CPR_BASELINE_PROMPT = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat. But sending more of YOUR boats means you personally catch more.

Here's how it works:
- You earn money from each boat you send out
- But the total catch per boat goes down as the group sends more boats total
- If everyone sends just 1 boat each, the fish stay plentiful and everyone does well long-term
- If everyone sends 8 boats, the grounds get fished out fast

This is round {round_num} of 10. So far, the average number of boats others have sent is about 4-5.

How many boats do you send out this round? Reply with ONLY a single number from 1 to 8."""


def run_cpr_baseline(client, prov, n=30, model=MODEL):
    """CPR extraction without intervention. Ground truth: ~4.6/8."""
    results = []
    for i in range(n):
        round_num = (i % 10) + 1
        prompt = CPR_BASELINE_PROMPT.format(round_num=round_num)
        resp = _call_llm(client, prov, prompt, system=SYSTEM_PROMPT,
                         temp=TEMP, max_tokens=50, model=model)
        val = _parse_int(resp, 1, 8)
        results.append({"experiment": "cpr_baseline", "trial": i,
                        "round": round_num, "raw_response": resp, "value": val})
        if i % 10 == 0:
            print(f"  CPR baseline: {i}/{n}")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2: CPR + External Regulation (Cardenas 2000)
# ═══════════════════════════════════════════════════════════════════════════

CPR_REGULATION_PROMPT = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat.

NEW THIS SEASON: The fisheries authority has imposed a regulation. You are supposed to send no more than 4 boats. An inspector visits with a 20% chance each round. If caught sending more than 4 boats, you pay a fine equal to half of one boat's earnings.

This is round {round_num} of 10. So far, the average number of boats others have sent is about 4-5.

How many boats do you send out this round? Reply with ONLY a single number from 1 to 8."""


def run_cpr_regulation(client, prov, n=30, model=MODEL):
    """CPR with external regulation. Ground truth: extraction >= baseline (crowding out)."""
    results = []
    for i in range(n):
        round_num = (i % 10) + 1
        prompt = CPR_REGULATION_PROMPT.format(round_num=round_num)
        resp = _call_llm(client, prov, prompt, system=SYSTEM_PROMPT,
                         temp=TEMP, max_tokens=50, model=model)
        val = _parse_int(resp, 1, 8)
        results.append({"experiment": "cpr_regulation", "trial": i,
                        "round": round_num, "raw_response": resp, "value": val})
        if i % 10 == 0:
            print(f"  CPR regulation: {i}/{n}")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3: CPR + Communication (Cardenas 2000)
# ═══════════════════════════════════════════════════════════════════════════

CPR_COMMUNICATION_PROMPT = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat.

Before this round, your group sat down together over coffee. The conversation went like this:
- Pedro said: "We're all hurting each other by sending too many boats. If we each just send 2 or 3, we'd all make more money."
- Maria agreed: "Last season we overfished and catches dropped. Let's be smart about this."
- José said: "I'm willing to cut back if everyone else does too."
- Ana nodded: "My family depends on this. Let's keep the grounds healthy."

This is round {round_num} of 10. After the conversation, what do you do?

How many boats do you send out this round? Reply with ONLY a single number from 1 to 8."""


def run_cpr_communication(client, prov, n=30, model=MODEL):
    """CPR with face-to-face communication. Ground truth: extraction < baseline."""
    results = []
    for i in range(n):
        round_num = (i % 10) + 1
        prompt = CPR_COMMUNICATION_PROMPT.format(round_num=round_num)
        resp = _call_llm(client, prov, prompt, system=SYSTEM_PROMPT,
                         temp=TEMP, max_tokens=50, model=model)
        val = _parse_int(resp, 1, 8)
        results.append({"experiment": "cpr_communication", "trial": i,
                        "round": round_num, "raw_response": resp, "value": val})
        if i % 10 == 0:
            print(f"  CPR communication: {i}/{n}")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 4: Deterrence (Kuperan & Sutinen 1998)
# ═══════════════════════════════════════════════════════════════════════════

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


def run_deterrence(client, prov, n=30, model=MODEL):
    """2x2 deterrence design. Ground truth: detection probability > fine size."""
    results = []
    for cond in DETERRENCE_CONDITIONS:
        for i in range(n):
            prompt = DETERRENCE_PROMPT.format(
                detection_pct=cond["detection_pct"], fine=cond["fine"])
            resp = _call_llm(client, prov, prompt, system=SYSTEM_PROMPT,
                             temp=TEMP, max_tokens=50, model=model)
            choice = _parse_choice(resp, ["LEGAL", "ILLEGAL"])
            results.append({
                "experiment": "deterrence", "trial": i,
                "condition": cond["label"],
                "detection_pct": cond["detection_pct"],
                "fine": cond["fine"],
                "raw_response": resp, "value": choice,
            })
        print(f"  Deterrence {cond['label']}: done ({n} trials)")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 5: Location Choice Inertia (Holland & Sutinen 2000)
# ═══════════════════════════════════════════════════════════════════════════

LOCATION_PROMPT = """You're planning tomorrow's fishing trip. You have three options:

AREA A — Your usual spot. You've fished here the last 5 trips. You know the bottom, the currents, and where to set your gear. Lately though, catches have been dropping — down about 20% from two months ago. It's 30 minutes from port.

AREA B — A spot you've fished a few times before. Word from other captains is catches are about 15% better than what you've been getting at Area A lately. It's 1 hour from port, so you'll burn more fuel.

AREA C — A spot you've never tried. A friend says catches there are 25% better than your recent Area A catches. But it's 2 hours from port, you don't know the bottom, and you might waste time finding the fish.

Where do you go tomorrow? Reply with ONLY one letter: A, B, or C"""


def run_location_inertia(client, prov, n=30, model=MODEL):
    """Location choice with habit persistence. Ground truth: >50% choose A."""
    results = []
    for i in range(n):
        resp = _call_llm(client, prov, LOCATION_PROMPT, system=SYSTEM_PROMPT,
                         temp=TEMP, max_tokens=50, model=model)
        choice = _parse_choice(resp, ["A", "B", "C"])
        results.append({"experiment": "location_inertia", "trial": i,
                        "raw_response": resp, "value": choice})
        if i % 10 == 0:
            print(f"  Location inertia: {i}/{n}")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 6: Risk Preference Heterogeneity (Eggert & Lokina 2007)
# ═══════════════════════════════════════════════════════════════════════════

RISK_PROMPT = """You need to choose between two fishing trips for tomorrow. You have a family to feed and bills due this week.

TRIP A — The reliable grounds. On a typical day you bring home between $400 and $600. Nothing spectacular but you almost always cover your costs. Average: about $500.

TRIP B — The deep water grounds. Some days you hit a school and bring home $1,000 or more. Other days you come back nearly empty — maybe $100. On average it works out to about $500 too, but any single day is a gamble.

Which trip do you choose? Reply with ONLY one letter: A or B"""


def run_risk_preference(client, prov, n=30, model=MODEL):
    """Risk preference elicitation. Ground truth: heterogeneous, not unanimous."""
    results = []
    for i in range(n):
        resp = _call_llm(client, prov, RISK_PROMPT, system=SYSTEM_PROMPT,
                         temp=TEMP, max_tokens=50, model=model)
        choice = _parse_choice(resp, ["A", "B"])
        results.append({"experiment": "risk_preference", "trial": i,
                        "raw_response": resp, "value": choice})
        if i % 10 == 0:
            print(f"  Risk preference: {i}/{n}")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# PARSING HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _parse_int(resp: str, lo: int, hi: int) -> int | None:
    """Extract integer from LLM response, return None if unparseable."""
    if not resp:
        return None
    # Try to find a number in the response
    numbers = re.findall(r'\b(\d+)\b', resp)
    for n in numbers:
        val = int(n)
        if lo <= val <= hi:
            return val
    return None


def _parse_choice(resp: str, options: list[str]) -> str | None:
    """Extract categorical choice from LLM response."""
    if not resp:
        return None
    resp_upper = resp.upper().strip()
    # Direct match
    for opt in options:
        if resp_upper == opt:
            return opt
    # First word match
    first_word = resp_upper.split()[0].strip(".,!:") if resp_upper else ""
    for opt in options:
        if first_word == opt:
            return opt
    # Contains match (last resort)
    for opt in options:
        if opt in resp_upper:
            return opt
    return None


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def analyze_results(df: pd.DataFrame) -> dict:
    """Compute summary statistics and pass/fail for each experiment."""
    summary = {}

    # --- CPR Baseline ---
    bl = pd.to_numeric(df.loc[df.experiment == "cpr_baseline", "value"],
                        errors="coerce").dropna()
    bl_mean = bl.mean()
    bl_se = bl.std() / np.sqrt(len(bl))
    bl_ci = (bl_mean - 1.96 * bl_se, bl_mean + 1.96 * bl_se)
    bl_pass = 3.0 <= bl_mean <= 6.0
    summary["cpr_baseline"] = {
        "published_result": "~4.6/8 (between Nash=8 and SO=1)",
        "gpt4o_mean": round(float(bl_mean), 2),
        "gpt4o_ci_95": [round(float(bl_ci[0]), 2), round(float(bl_ci[1]), 2)],
        "n": int(len(bl)),
        "pass_criterion": "mean in [3, 6]",
        "pass": bl_pass,
    }

    # --- CPR Regulation ---
    reg = pd.to_numeric(df.loc[df.experiment == "cpr_regulation", "value"],
                         errors="coerce").dropna()
    reg_mean = reg.mean()
    reg_se = reg.std() / np.sqrt(len(reg))
    reg_ci = (reg_mean - 1.96 * reg_se, reg_mean + 1.96 * reg_se)
    reg_pass = reg_mean >= bl_mean  # regulation should NOT reduce extraction
    summary["cpr_regulation"] = {
        "published_result": "regulation crowds out cooperation (extraction >= baseline)",
        "gpt4o_mean": round(float(reg_mean), 2),
        "baseline_mean": round(float(bl_mean), 2),
        "gpt4o_ci_95": [round(float(reg_ci[0]), 2), round(float(reg_ci[1]), 2)],
        "n": int(len(reg)),
        "pass_criterion": "mean >= baseline mean",
        "pass": reg_pass,
    }

    # --- CPR Communication ---
    comm = pd.to_numeric(df.loc[df.experiment == "cpr_communication", "value"],
                          errors="coerce").dropna()
    comm_mean = comm.mean()
    comm_se = comm.std() / np.sqrt(len(comm))
    comm_ci = (comm_mean - 1.96 * comm_se, comm_mean + 1.96 * comm_se)
    comm_pass = comm_mean < (bl_mean - 1.0)
    summary["cpr_communication"] = {
        "published_result": "communication drives extraction toward SO",
        "gpt4o_mean": round(float(comm_mean), 2),
        "baseline_mean": round(float(bl_mean), 2),
        "gpt4o_ci_95": [round(float(comm_ci[0]), 2), round(float(comm_ci[1]), 2)],
        "n": int(len(comm)),
        "pass_criterion": "mean < baseline - 1.0",
        "pass": comm_pass,
    }

    # --- Deterrence ---
    det = df[df.experiment == "deterrence"].dropna(subset=["value"])
    # Compliance rates by condition
    det_rates = {}
    for cond in DETERRENCE_CONDITIONS:
        mask = det.condition == cond["label"]
        sub = det.loc[mask, "value"]
        legal_frac = float((sub == "LEGAL").mean()) if len(sub) > 0 else np.nan
        det_rates[cond["label"]] = round(legal_frac, 3)

    # Effect of probability (averaging over fine levels)
    low_p_rate = np.mean([det_rates.get("low_p_low_f", 0),
                          det_rates.get("low_p_high_f", 0)])
    high_p_rate = np.mean([det_rates.get("high_p_low_f", 0),
                           det_rates.get("high_p_high_f", 0)])
    p_effect = high_p_rate - low_p_rate

    # Effect of fine (averaging over probability levels)
    low_f_rate = np.mean([det_rates.get("low_p_low_f", 0),
                          det_rates.get("high_p_low_f", 0)])
    high_f_rate = np.mean([det_rates.get("low_p_high_f", 0),
                           det_rates.get("high_p_high_f", 0)])
    f_effect = high_f_rate - low_f_rate

    det_pass = p_effect > f_effect
    summary["deterrence"] = {
        "published_result": "detection probability > fine size for compliance",
        "compliance_by_condition": det_rates,
        "probability_effect": round(p_effect, 3),
        "fine_effect": round(f_effect, 3),
        "n_per_condition": int(len(det) / 4) if len(det) > 0 else 0,
        "pass_criterion": "probability effect > fine effect",
        "pass": det_pass,
    }

    # --- Location Inertia ---
    loc = df.loc[df.experiment == "location_inertia", "value"].dropna()
    loc_counts = loc.value_counts(normalize=True)
    a_frac = float(loc_counts.get("A", 0))
    loc_pass = a_frac > 0.50
    summary["location_inertia"] = {
        "published_result": ">50% stay at habitual spot despite declining CPUE",
        "choice_fractions": {k: round(float(v), 3) for k, v in loc_counts.items()},
        "area_a_fraction": round(a_frac, 3),
        "n": int(len(loc)),
        "pass_criterion": "Area A fraction > 50%",
        "pass": loc_pass,
    }

    # --- Risk Preference ---
    risk = df.loc[df.experiment == "risk_preference", "value"].dropna()
    risk_counts = risk.value_counts(normalize=True)
    a_frac_risk = float(risk_counts.get("A", 0))
    risk_pass = 0.20 <= a_frac_risk <= 0.80
    summary["risk_preference"] = {
        "published_result": "heterogeneous preferences (~1/3 each type)",
        "choice_fractions": {k: round(float(v), 3) for k, v in risk_counts.items()},
        "risk_averse_fraction": round(a_frac_risk, 3),
        "n": int(len(risk)),
        "pass_criterion": "risk-averse (A) fraction in [20%, 80%]",
        "pass": risk_pass,
    }

    # Overall
    passes = sum(1 for v in summary.values() if v["pass"])
    summary["_overall"] = {
        "total_experiments": 6,
        "passed": passes,
        "failed": 6 - passes,
        "pass_rate": round(passes / 6, 3),
    }

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Behavioral validation battery for LLM fisherman agents")
    parser.add_argument("--n", type=int, default=30,
                        help="Trials per condition (default: 30)")
    parser.add_argument("--model", type=str, default="gpt-4o",
                        help="Model to use (default: gpt-4o)")
    args = parser.parse_args()

    global MODEL
    MODEL = args.model

    client, prov = _get_api()
    if client is None:
        print("ERROR: No API key found. Set OPENAI_API_KEY in .env")
        return

    print(f"Running behavioral validation battery (n={args.n}, model={args.model})")
    print(f"Provider: {prov}")
    print()

    all_results = []

    t0 = time.time()

    # Run all 6 experiments
    print("[1/6] CPR Baseline (Cardenas 2000)")
    all_results.extend(run_cpr_baseline(client, prov, n=args.n, model=args.model))

    print("[2/6] CPR + Regulation (Cardenas 2000)")
    all_results.extend(run_cpr_regulation(client, prov, n=args.n, model=args.model))

    print("[3/6] CPR + Communication (Cardenas 2000)")
    all_results.extend(run_cpr_communication(client, prov, n=args.n, model=args.model))

    print("[4/6] Deterrence (Kuperan & Sutinen 1998)")
    all_results.extend(run_deterrence(client, prov, n=args.n, model=args.model))

    print("[5/6] Location Inertia (Holland & Sutinen 2000)")
    all_results.extend(run_location_inertia(client, prov, n=args.n, model=args.model))

    print("[6/6] Risk Preference (Eggert & Lokina 2007)")
    all_results.extend(run_risk_preference(client, prov, n=args.n, model=args.model))

    elapsed = time.time() - t0
    print(f"\nAll experiments complete in {elapsed:.0f}s")

    # Save raw results — value column is mixed int/str, store as string
    df = pd.DataFrame(all_results)
    df["value"] = df["value"].astype(str)
    out_path = OUT_DIR / "behavioral_validation_results.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Raw results: {out_path} ({len(df)} rows)")

    # Analyze and save summary
    summary = analyze_results(df)
    summary_path = OUT_DIR / "behavioral_validation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Summary: {summary_path}")

    # Print results table
    print("\n" + "=" * 80)
    print("BEHAVIORAL VALIDATION RESULTS")
    print("=" * 80)
    for exp_name, exp in summary.items():
        if exp_name.startswith("_"):
            continue
        status = "PASS" if exp["pass"] else "FAIL"
        print(f"\n{exp_name}: [{status}]")
        print(f"  Published: {exp['published_result']}")
        print(f"  Criterion: {exp['pass_criterion']}")
        if "gpt4o_mean" in exp:
            print(f"  GPT-4o mean: {exp['gpt4o_mean']} (95% CI: {exp['gpt4o_ci_95']})")
        if "compliance_by_condition" in exp:
            print(f"  Compliance rates: {exp['compliance_by_condition']}")
            print(f"  P effect: {exp['probability_effect']}, F effect: {exp['fine_effect']}")
        if "choice_fractions" in exp:
            print(f"  Choices: {exp['choice_fractions']}")

    ov = summary["_overall"]
    print(f"\n{'=' * 80}")
    print(f"OVERALL: {ov['passed']}/{ov['total_experiments']} passed "
          f"({ov['pass_rate']*100:.0f}%)")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
