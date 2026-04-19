#!/usr/bin/env python3
"""Track 1: Direct LLM prediction with enriched country data cards.

Tests whether providing GPT-4o with increasingly rich structured data
improves its ability to predict cross-country displacement variation.

5 treatment levels (ablation):
  T0: Country name only
  T1: Name + WVS (4 vars with percentile ranks)
  T2: T1 + World Bank governance (rule_of_law, corruption, effectiveness, regulatory)
  T3: T2 + enforcement profile (IUU response score, SAR dark rate)
  T4: T3 + economic context (fuel subsidies, capacity-enhancing subsidies, effort ratio)

Execution: 46 countries × 5 treatments × 10 seeds (temp=0.7) = 2,300 calls.
Estimated cost: ~$0.30, ~30 minutes.

Usage:
    python3 experiments/spatial_incursion_tests/run_direct_enriched.py
    python3 experiments/spatial_incursion_tests/run_direct_enriched.py --treatments T0 T1 T2
    python3 experiments/spatial_incursion_tests/run_direct_enriched.py --seeds 5
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CARDS_PATH = Path(__file__).resolve().parent / "country_data_cards.json"
OUT_PATH = ROOT / "analysis" / "direct_prediction_enriched.parquet"

# Load API key from .env
_env_path = ROOT / ".env"
if _env_path.exists() and not os.environ.get("OPENAI_API_KEY"):
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line.startswith("OPENAI_API_KEY=") and not _line.startswith("#"):
            os.environ["OPENAI_API_KEY"] = _line.split("=", 1)[1].strip().strip("\"'")
            break

SYSTEM_PROMPT = (
    "You are an expert in fisheries economics and marine resource management. "
    "You are asked to predict how legal fishing effort changes when illegal vessels "
    "enter a country's waters.\n\n"
    "The displacement coefficient measures how much legal fishing effort declines "
    "after illegal vessel incursion. A coefficient of -0.5 means legal effort drops 50%. "
    "A coefficient near 0 means minimal displacement. A positive coefficient means "
    "legal effort actually increases (competition response).\n\n"
    "Typical range: -1.0 (severe displacement) to +0.4 (aggressive competition).\n"
    "Most countries fall between -0.5 and +0.1."
)


def build_prompt_t0(card: dict) -> str:
    """T0: Country name only."""
    return (
        f"For {card['country_name']}, predict the displacement coefficient "
        f"(how much legal fishing effort changes when illegal vessels enter).\n\n"
        f"Reply with ONLY a JSON object: {{\"prediction\": <number>}}"
    )


def build_prompt_t1(card: dict) -> str:
    """T1: Name + WVS data with percentile ranks."""
    parts = [
        f"Country: {card['country_name']}",
        "",
        "World Values Survey (Wave 7, 2017-2022):",
        f"  - Social trust: {card['trust_pct']:.1f}% (higher than {card['trust_pct_pct']}% of 46 fishing nations)",
    ]
    if card.get("conf_gov") is not None:
        # Flip: lower mean = more confidence, so higher percentile = more confidence
        conf_pct = round(100 - card["conf_gov_pct"])
        parts.append(
            f"  - Government confidence: {card['conf_gov']:.2f}/4 (1=high, 4=none). "
            f"More confidence than {conf_pct}% of nations."
        )
    if card.get("conf_police") is not None:
        pol_pct = round(100 - card["conf_police_pct"])
        parts.append(
            f"  - Police confidence: {card['conf_police']:.2f}/4 (1=high, 4=none). "
            f"More confidence than {pol_pct}% of nations."
        )
    if card.get("tax_cheat") is not None:
        comply_pct = round(100 - card["tax_cheat_pct"])
        parts.append(
            f"  - Tax compliance: {card['tax_cheat']:.2f}/10 (1=never cheat, 10=always). "
            f"More compliant than {comply_pct}% of nations."
        )
    parts += [
        "",
        "Predict the displacement coefficient for this country.",
        "Reply with ONLY a JSON object: {\"prediction\": <number>}",
    ]
    return "\n".join(parts)


def build_prompt_t2(card: dict) -> str:
    """T2: T1 + World Bank governance."""
    # Start with T1 content
    base = build_prompt_t1(card).replace(
        "\nPredict the displacement coefficient",
        ""
    ).replace(
        "\nReply with ONLY a JSON object: {\"prediction\": <number>}",
        ""
    ).strip()

    gov_parts = ["\nWorld Bank Governance Indicators (latest year):"]
    if card.get("rule_of_law") is not None:
        gov_parts.append(
            f"  - Rule of law: {card['rule_of_law']:.2f} "
            f"({card['rule_of_law_pct']}th percentile among 46 nations)"
        )
    if card.get("control_of_corruption") is not None:
        gov_parts.append(
            f"  - Control of corruption: {card['control_of_corruption']:.2f} "
            f"({card['control_of_corruption_pct']}th percentile)"
        )
    if card.get("govt_effectiveness") is not None:
        gov_parts.append(
            f"  - Government effectiveness: {card['govt_effectiveness']:.2f} "
            f"({card['govt_effectiveness_pct']}th percentile)"
        )
    if card.get("regulatory_quality") is not None:
        gov_parts.append(
            f"  - Regulatory quality: {card['regulatory_quality']:.2f} "
            f"({card['regulatory_quality_pct']}th percentile)"
        )

    return (
        base + "\n".join(gov_parts) + "\n\n"
        "Predict the displacement coefficient for this country.\n"
        "Reply with ONLY a JSON object: {\"prediction\": <number>}"
    )


def build_prompt_t3(card: dict) -> str:
    """T3: T2 + enforcement profile."""
    base = build_prompt_t2(card).replace(
        "\nPredict the displacement coefficient",
        ""
    ).replace(
        "\nReply with ONLY a JSON object: {\"prediction\": <number>}",
        ""
    ).strip()

    enf_parts = ["\nFisheries enforcement profile:"]
    if card.get("iuu_response") is not None and card.get("iuu_response_pct") is not None:
        # IUU response: lower = better enforcement, so flip percentile
        iuu_cap_pct = round(100 - card["iuu_response_pct"])
        enf_parts.append(
            f"  - IUU response score: {card['iuu_response']:.1f}/5 "
            f"(1=strong response, 5=weak). "
            f"Stronger response than {iuu_cap_pct}% of nations."
        )
    if card.get("sar_dark_rate") is not None:
        enf_parts.append(
            f"  - SAR dark vessel detection rate: {card['sar_dark_rate']:.3f} "
            f"({card['sar_dark_rate_pct']}th percentile — higher means more unidentified vessels)"
        )

    return (
        base + "\n".join(enf_parts) + "\n\n"
        "Predict the displacement coefficient for this country.\n"
        "Reply with ONLY a JSON object: {\"prediction\": <number>}"
    )


def build_prompt_t4(card: dict) -> str:
    """T4: T3 + economic context."""
    base = build_prompt_t3(card).replace(
        "\nPredict the displacement coefficient",
        ""
    ).replace(
        "\nReply with ONLY a JSON object: {\"prediction\": <number>}",
        ""
    ).strip()

    econ_parts = ["\nEconomic context:"]
    if card.get("fuel_subsidies_m") is not None:
        econ_parts.append(
            f"  - Government fuel subsidies to fishing: ${card['fuel_subsidies_m']:.1f}M "
            f"({card['fuel_subsidies_m_pct']}th percentile)"
        )
    if card.get("capacity_enhancing_m") is not None:
        econ_parts.append(
            f"  - Capacity-enhancing subsidies: ${card['capacity_enhancing_m']:.1f}M "
            f"({card['capacity_enhancing_m_pct']}th percentile)"
        )
    if card.get("effort_ratio") is not None:
        econ_parts.append(
            f"  - Dark-to-legal effort ratio: {card['effort_ratio']:.1f} "
            f"({card['effort_ratio_pct']}th percentile — higher means more illegal relative to legal)"
        )

    return (
        base + "\n".join(econ_parts) + "\n\n"
        "Predict the displacement coefficient for this country.\n"
        "Reply with ONLY a JSON object: {\"prediction\": <number>}"
    )


PROMPT_BUILDERS = {
    "T0": build_prompt_t0,
    "T1": build_prompt_t1,
    "T2": build_prompt_t2,
    "T3": build_prompt_t3,
    "T4": build_prompt_t4,
}


def parse_prediction(text: str) -> float | None:
    """Extract numerical prediction from LLM response."""
    import re
    # Try JSON parse first
    try:
        obj = json.loads(text)
        return float(obj["prediction"])
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    # Fallback: find a float in the text
    match = re.search(r'"prediction"\s*:\s*([-+]?\d*\.?\d+)', text)
    if match:
        return float(match.group(1))
    # Last resort: any float
    match = re.search(r'([-+]?\d+\.\d+)', text)
    if match:
        return float(match.group(1))
    return None


def run_predictions(
    cards: dict,
    treatments: list[str],
    n_seeds: int = 10,
    model: str = "gpt-4o",
    temperature: float = 0.7,
) -> pd.DataFrame:
    """Run all predictions across countries, treatments, and seeds."""
    import openai
    client = openai.OpenAI()

    rows = []
    total = len(cards) * len(treatments) * n_seeds
    done = 0
    failed = 0
    t0 = time.time()

    for treatment in treatments:
        builder = PROMPT_BUILDERS[treatment]
        for iso3, card in sorted(cards.items()):
            prompt = builder(card)
            for seed in range(n_seeds):
                done += 1
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=temperature,
                        max_tokens=50,
                        seed=seed + 1000,  # offset to avoid overlap with ABM seeds
                    )
                    text = resp.choices[0].message.content.strip()
                    pred = parse_prediction(text)
                    if pred is None:
                        failed += 1
                        continue
                    rows.append({
                        "iso3": iso3,
                        "country": card["country_name"],
                        "treatment": treatment,
                        "seed": seed,
                        "prediction": pred,
                        "real_beta": card["real_beta"],
                        "raw_response": text,
                    })
                except Exception as e:
                    failed += 1
                    if done % 100 == 0:
                        print(f"  Error at {iso3}/{treatment}/seed{seed}: {e}")

                if done % 230 == 0:  # every ~10% of 2,300
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (total - done) / rate if rate > 0 else 0
                    print(f"  [{done}/{total}] {done/total*100:.0f}% "
                          f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining, {failed} failed)")

    elapsed = time.time() - t0
    print(f"\nDone: {done} calls in {elapsed:.0f}s ({failed} failed)")
    return pd.DataFrame(rows)


def analyze(df: pd.DataFrame) -> None:
    """Quick Spearman analysis by treatment level."""
    from scipy.stats import spearmanr

    print(f"\n{'=' * 70}")
    print("TRACK 1 RESULTS: Direct Prediction with Enriched Data")
    print(f"{'=' * 70}")

    for treatment in sorted(df["treatment"].unique()):
        sub = df[df["treatment"] == treatment]
        # Median prediction per country
        medians = sub.groupby("iso3").agg(
            pred_median=("prediction", "median"),
            real_beta=("real_beta", "first"),
            n_seeds=("prediction", "count"),
        ).reset_index()

        rho, p = spearmanr(medians["pred_median"], medians["real_beta"])
        n_unique = medians["pred_median"].nunique()
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "NS"
        print(f"\n  {treatment}: rho={rho:+.3f}, p={p:.4f} {sig}"
              f"  (n={len(medians)} countries, {n_unique} unique predictions)")


def main():
    parser = argparse.ArgumentParser(description="Track 1: Direct prediction with enriched data")
    parser.add_argument("--treatments", nargs="+", default=["T0", "T1", "T2", "T3", "T4"],
                        choices=["T0", "T1", "T2", "T3", "T4"])
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds per prediction")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model to use")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--skip-analysis", action="store_true")
    args = parser.parse_args()

    if not CARDS_PATH.exists():
        print(f"[!] Data cards not found: {CARDS_PATH}")
        print("    Run: python3 experiments/spatial_incursion_tests/country_data_cards.py")
        return

    cards = json.load(open(CARDS_PATH))
    print(f"Loaded {len(cards)} country data cards")
    print(f"Treatments: {args.treatments}")
    print(f"Seeds: {args.seeds}")
    print(f"Total calls: {len(cards) * len(args.treatments) * args.seeds}")
    print()

    df = run_predictions(cards, args.treatments, n_seeds=args.seeds,
                         model=args.model, temperature=args.temperature)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"Saved: {OUT_PATH}")

    if not args.skip_analysis:
        analyze(df)


if __name__ == "__main__":
    main()
