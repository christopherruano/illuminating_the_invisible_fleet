#!/usr/bin/env python3
"""Direct LLM prediction of displacement from WVS data.

Instead of simulating, ask the LLM directly: given these cultural values,
how much displacement would you expect? This tests whether the LLM has
implicit knowledge of the WVS→displacement mapping.

Usage:
    python3 experiments/spatial_incursion_tests/llm_predict_displacement.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Load API key from .env
env_path = ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
            break

# Import country data from batch runner
from run_batch import COUNTRIES, PERCENTILES


def predict_all(model: str = "gpt-4o-mini", temperature: float = 0.3) -> list[dict]:
    """Ask LLM to predict displacement for each country."""
    import openai
    client = openai.OpenAI()

    import time as _time

    results = []
    for idx, (iso3, (name, _, demonym, trust, gov, police, tax, real_beta)) in enumerate(COUNTRIES.items()):
        if idx > 0:
            _time.sleep(2)  # Rate limit: 2s between calls
        pct = PERCENTILES.get(iso3, {})
        tp, _ = pct.get("trust", (50, 46))

        # Build WVS context
        wvs_info = f"- Trust: {trust:.1f}% say most people can be trusted (higher than {tp}% of 46 nations)"
        if gov is not None:
            wvs_info += f"\n- Government confidence: {gov:.2f}/4 (1=great deal, 4=none at all)"
        if police is not None:
            wvs_info += f"\n- Police confidence: {police:.2f}/4 (1=great deal, 4=none at all)"
        if tax is not None:
            wvs_info += f"\n- Tax cheating tolerance: {tax:.2f}/10 (1=never justified, 10=always)"

        prompt = (
            f"You are an expert in fisheries economics and cultural behavior.\n\n"
            f"World Values Survey (Wave 7, 2017-2022) data for {name}:\n{wvs_info}\n\n"
            f"Scenario: A fleet of illegal, unreported fishing vessels (IUU) enters "
            f"the fishing grounds of {name}. Legal fishing effort is measured by AIS "
            f"(Automatic Identification System) tracking hours.\n\n"
            f"Based on {name}'s cultural profile, predict the percentage change in "
            f"legal AIS fishing effort after the IUU incursion. Consider:\n"
            f"- Do fishermen in {name} tend to retreat or compete?\n"
            f"- How much do they trust authorities to handle the situation?\n"
            f"- Are they likely to shift to different grounds or fish harder?\n\n"
            f"Respond with ONLY a number between -50 and +50 (negative = effort "
            f"decreases/displacement, positive = effort increases/competition). "
            f"Just the number, nothing else."
        )

        for attempt in range(5):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=20,
                )
                raw = resp.choices[0].message.content.strip()
                match = re.search(r'[+-]?\d+\.?\d*', raw)
                predicted = float(match.group()) if match else 0.0
                break
            except Exception as e:
                if attempt < 4:
                    import time
                    time.sleep(10 * (attempt + 1))
                else:
                    print(f"  {name}: FAILED ({e})")
                    predicted = 0.0

        results.append({
            "country": name,
            "iso3": iso3,
            "predicted_pct": predicted,
            "real_beta": real_beta,
            "trust_pct": trust,
        })
        print(f"  {name:<20} predicted={predicted:>+6.1f}%  real_beta={real_beta:>+6.3f}")

    return results


def analyze(results: list[dict]) -> None:
    """Compute correlation between LLM predictions and real displacement."""
    from scipy.stats import spearmanr, pearsonr
    import pandas as pd

    df = pd.DataFrame(results)
    rho, p = spearmanr(df["predicted_pct"], df["real_beta"])
    r, p_pearson = pearsonr(df["predicted_pct"], df["real_beta"])

    print(f"\n{'=' * 60}")
    print(f"LLM DIRECT PREDICTION (n={len(df)} countries)")
    print(f"{'=' * 60}")
    print(f"Spearman rho = {rho:+.3f}, p = {p:.4f}")
    print(f"Pearson r    = {r:+.3f}, p = {p_pearson:.4f}")
    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "NS"
    print(f"Significance: {sig}")

    # Also test: does trust alone predict better than the LLM?
    rho_trust, p_trust = spearmanr(df["trust_pct"], df["real_beta"])
    print(f"\nFor comparison — raw trust vs real beta:")
    print(f"Spearman rho = {rho_trust:+.3f}, p = {p_trust:.4f}")

    # Save
    out_path = ROOT / "analysis" / "llm_direct_prediction_results.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path}")

    return df


def _api_call_with_retry(client, prompt: str, model: str = "gpt-4o-mini",
                          temperature: float = 0.3, max_retries: int = 5) -> float:
    """Make an API call with exponential backoff retry."""
    import time
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=20,
            )
            raw = resp.choices[0].message.content.strip()
            match = re.search(r'[+-]?\d+\.?\d*', raw)
            return float(match.group()) if match else 0.0
        except Exception as e:
            if attempt < max_retries - 1:
                import time
                time.sleep(10 * (attempt + 1))
            else:
                return 0.0


def predict_variants() -> None:
    """Test multiple prompting strategies for direct prediction."""
    import openai
    import time
    from scipy.stats import spearmanr
    import pandas as pd

    client = openai.OpenAI()

    # Variant 1: Name-only prediction (does LLM already know displacement patterns?)
    print("\n--- Variant 1: Name-only prediction ---")
    nameonly_results = []
    for idx, (iso3, (name, _, _, _, _, _, _, real_beta)) in enumerate(COUNTRIES.items()):
        if idx > 0:
            time.sleep(2)
        prompt = (
            f"A fleet of illegal fishing vessels enters {name}'s exclusive economic zone. "
            f"Predict the percentage change in legal fishing effort. "
            f"Respond with ONLY a number between -50 and +50."
        )
        predicted = _api_call_with_retry(client, prompt)
        nameonly_results.append({"iso3": iso3, "country": name,
                                  "predicted": predicted, "real_beta": real_beta})
        print(f"  {name:<20} predicted={predicted:>+6.1f}%  real={real_beta:>+.3f}")

    df_no = pd.DataFrame(nameonly_results)
    rho_no, p_no = spearmanr(df_no["predicted"], df_no["real_beta"])
    print(f"  -> Name-only: rho={rho_no:+.3f}, p={p_no:.4f}")

    # Variant 2: Trust-only prediction
    print("\n--- Variant 2: Trust-only prediction ---")
    trust_results = []
    for idx, (iso3, (name, _, _, trust, _, _, _, real_beta)) in enumerate(COUNTRIES.items()):
        if idx > 0:
            time.sleep(2)
        pct = PERCENTILES.get(iso3, {})
        tp, _ = pct.get("trust", (50, 46))
        prompt = (
            f"In {name}, {trust:.1f}% of people say most people can be trusted "
            f"(higher than {tp}% of 46 fishing nations). "
            f"A fleet of illegal fishing vessels enters their waters. "
            f"Predict the percentage change in legal fishing effort. "
            f"Respond with ONLY a number between -50 and +50."
        )
        predicted = _api_call_with_retry(client, prompt)
        trust_results.append({"iso3": iso3, "country": name,
                               "predicted": predicted, "real_beta": real_beta})
        print(f"  {name:<20} predicted={predicted:>+6.1f}%  real={real_beta:>+.3f}")

    df_trust = pd.DataFrame(trust_results)
    rho_trust, p_trust = spearmanr(df_trust["predicted"], df_trust["real_beta"])
    print(f"  -> Trust-only: rho={rho_trust:+.3f}, p={p_trust:.4f}")

    # Save all variants
    all_results = pd.DataFrame({
        "iso3": df_no["iso3"],
        "country": df_no["country"],
        "real_beta": df_no["real_beta"],
        "pred_nameonly": df_no["predicted"],
        "pred_trust": df_trust["predicted"],
    })
    out = ROOT / "analysis" / "llm_prediction_variants.parquet"
    all_results.to_parquet(out, index=False)
    print(f"\nSaved all variants: {out}")


if __name__ == "__main__":
    print("=== LLM Direct Prediction of Displacement ===\n")
    print("--- Full WVS context ---")
    results = predict_all()
    analyze(results)

    print("\n\n=== Prediction Variants ===")
    predict_variants()
