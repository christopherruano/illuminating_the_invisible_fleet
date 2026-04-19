#!/usr/bin/env python3
"""Analyze batch persona simulation results — compute Spearman for all treatments.

Usage:
  python3 analysis/analyze_batch.py

Reads from experiments/spatial_incursion_tests/runs/batch_*/ directories.
Also includes original 5-country results from persona_* directories.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
RUNS_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "runs"
FIG_DIR = ROOT / "figures" / "abm_validation"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# All 46 countries with displacement betas
COUNTRIES = {
    "EGY": ("Egypt", -0.970), "MMR": ("Myanmar", -0.716), "SAU": ("Saudi Arabia", -0.563),
    "JPN": ("Japan", -0.481), "GBR": ("United Kingdom", -0.465),
    "COL": ("Colombia", -0.417), "CAN": ("Canada", -0.409),
    "BRA": ("Brazil", 0.350), "MEX": ("Mexico", 0.281), "AUS": ("Australia", 0.253),
    "CHN": ("China", -0.240), "NOR": ("Norway", -0.192),
    "BGD": ("Bangladesh", 0.184), "GRC": ("Greece", 0.160),
    "KEN": ("Kenya", -0.159), "GHA": ("Ghana", -0.149),
    "IRN": ("Iran", 0.142), "THA": ("Thailand", -0.111),
    "TZA": ("Tanzania", 0.109), "USA": ("United States", -0.104),
    "TWN": ("Taiwan", -0.093), "MYS": ("Malaysia", -0.092),
    "RUS": ("Russia", -0.091), "NGA": ("Nigeria", -0.087),
    "SGP": ("Singapore", 0.084), "FRA": ("France", -0.073),
    "NZL": ("New Zealand", -0.069), "ITA": ("Italy", -0.065),
    "ISL": ("Iceland", -0.060), "VNM": ("Vietnam", -0.060),
    "ESP": ("Spain", -0.055), "ZAF": ("South Africa", -0.051),
    "PHL": ("Philippines", -0.049), "KOR": ("South Korea", -0.037),
    "ECU": ("Ecuador", -0.032), "URY": ("Uruguay", -0.031),
    "CHL": ("Chile", -0.031), "DEU": ("Germany", 0.021),
    "IND": ("India", -0.017), "IDN": ("Indonesia", -0.009),
    "MAR": ("Morocco", -0.004), "TUN": ("Tunisia", -0.050),
    "PER": ("Peru", 0.054), "ARG": ("Argentina", 0.060),
    "TUR": ("Turkey", 0.043), "PAK": ("Pakistan", 0.047),
}

# Treatment patterns for batch runs (new scaled-up)
BATCH_TREATMENTS = ["nameonly", "trust", "wvs_raw", "bridge", "prompt", "wvs_narrative"]

# Original 5-country runs (old config)
ORIG_5 = {"japan": "JPN", "norway": "NOR", "peru": "PER", "philippines": "PHL", "nigeria": "NGA"}
ORIG_TREATMENTS = {
    "WVS+narrative (orig)": "persona_{c}",
    "WVS raw (orig)": "persona_{c}_wvs_raw",
    "GPS raw (orig)": "persona_{c}_gps_raw",
    "WVS+GPS raw (orig)": "persona_{c}_both_raw",
    "GPS+narrative (orig)": "persona_{c}_gps",
    "WVS+GPS+narr (orig)": "persona_{c}_both",
    "BehavExp (orig)": "persona_{c}_behav",
    "nameonly (orig)": "persona_{c}_nameonly",
    "trust (orig)": "persona_{c}_trust",
    "bridge (orig)": "persona_{c}_bridge",
}


def load_early_pct(metrics_path, incursion_day):
    """Load metrics and compute early profit change percentage."""
    df = pd.read_csv(metrics_path)
    pre = df[df["day"] < incursion_day]["legal_profit"].mean()
    if pre == 0:
        return None
    early = df[(df["day"] >= incursion_day) & (df["day"] < incursion_day + 50)]
    if len(early) == 0:
        return None
    return (early["legal_profit"].mean() - pre) / abs(pre) * 100


def collect_batch_results():
    """Collect results from batch runs (15×15 scaled-up config)."""
    rows = []
    for treat in BATCH_TREATMENTS:
        for iso3, (name, beta) in COUNTRIES.items():
            slug = iso3.lower()
            metrics_path = RUNS_DIR / f"batch_{slug}_{treat}" / "metrics.csv"
            if not metrics_path.exists():
                continue
            early_pct = load_early_pct(metrics_path, incursion_day=60)
            if early_pct is not None:
                rows.append({
                    "treatment": treat,
                    "country": name,
                    "iso3": iso3,
                    "early_pct": early_pct,
                    "real_beta": beta,
                    "source": "batch",
                })
    return pd.DataFrame(rows)


def collect_orig_results():
    """Collect results from original 5-country runs (10×10 config)."""
    rows = []
    for treat_label, pattern in ORIG_TREATMENTS.items():
        for c_lower, iso3 in ORIG_5.items():
            run_name = pattern.format(c=c_lower)
            metrics_path = RUNS_DIR / run_name / "metrics.csv"
            if not metrics_path.exists():
                continue
            early_pct = load_early_pct(metrics_path, incursion_day=50)
            if early_pct is not None:
                rows.append({
                    "treatment": treat_label,
                    "country": COUNTRIES[iso3][0],
                    "iso3": iso3,
                    "early_pct": early_pct,
                    "real_beta": COUNTRIES[iso3][1],
                    "source": "orig",
                })
    return pd.DataFrame(rows)


def compute_spearman_by_treatment(df):
    """Compute Spearman rho per treatment."""
    results = []
    for treat, grp in df.groupby("treatment"):
        if len(grp) < 5:
            continue
        rho, p = spearmanr(grp["early_pct"], grp["real_beta"])
        results.append({
            "treatment": treat,
            "rho": rho,
            "p": p,
            "n": len(grp),
            "source": grp["source"].iloc[0],
        })
    return pd.DataFrame(results).sort_values("rho", ascending=False)


def main():
    print("Collecting results...")
    batch_df = collect_batch_results()
    orig_df = collect_orig_results()
    all_df = pd.concat([batch_df, orig_df], ignore_index=True)

    if len(all_df) == 0:
        print("No results found. Run simulations first.")
        return

    print(f"\nTotal observations: {len(all_df)}")
    print(f"  Batch (scaled-up): {len(batch_df)} ({batch_df['treatment'].nunique()} treatments)")
    print(f"  Original (5-country): {len(orig_df)} ({orig_df['treatment'].nunique()} treatments)")

    # Spearman by treatment
    sp_df = compute_spearman_by_treatment(all_df)

    print(f"\n{'=' * 80}")
    print(f"{'Treatment':<28} {'Source':>8} {'n':>4} {'rho':>8} {'p':>10} {'Sig':>5}")
    print("-" * 65)
    for _, r in sp_df.iterrows():
        sig = "***" if r["p"] < 0.01 else "**" if r["p"] < 0.05 else "*" if r["p"] < 0.1 else "NS"
        print(f"{r['treatment']:<28} {r['source']:>8} {r['n']:>4} {r['rho']:>+8.3f} {r['p']:>10.4f} {sig:>5}")

    # FIGURE: Bar chart of Spearman rho by treatment
    if len(sp_df) > 0:
        fig, ax = plt.subplots(figsize=(14, 6))
        colors = []
        for _, r in sp_df.iterrows():
            if r["p"] < 0.05:
                colors.append("forestgreen")
            elif r["p"] < 0.1:
                colors.append("goldenrod")
            else:
                colors.append("lightcoral")

        bars = ax.bar(range(len(sp_df)), sp_df["rho"], color=colors,
                      alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(sp_df)))
        labels = [f"{r['treatment']}\n(n={r['n']})" for _, r in sp_df.iterrows()]
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=17)
        ax.set_ylabel("Spearman rho", fontsize=17)
        ax.set_title("Spearman Rank Correlation: Simulated vs Real Displacement\nAll Treatments",
                      fontsize=18, fontweight="bold")
        ax.axhline(0, color="gray", linewidth=0.8)

        for j, (_, r) in enumerate(sp_df.iterrows()):
            sig = "***" if r["p"] < 0.01 else "**" if r["p"] < 0.05 else "*" if r["p"] < 0.1 else ""
            label = f"p={r['p']:.3f}{sig}" if r["p"] < 0.1 else f"p={r['p']:.2f}"
            va = "bottom" if r["rho"] >= 0 else "top"
            offset = 0.03 if r["rho"] >= 0 else -0.03
            ax.text(j, r["rho"] + offset, label, ha="center", va=va, fontsize=17, fontweight="bold")

        plt.tight_layout()
        fig_path = FIG_DIR / "batch_all_treatments.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\nSaved: {fig_path}")

    # Save
    all_df.to_parquet(ROOT / "analysis" / "batch_all_results.parquet", index=False)
    sp_df.to_parquet(ROOT / "analysis" / "batch_spearman_results.parquet", index=False)
    print(f"Saved: analysis/batch_all_results.parquet")
    print(f"Saved: analysis/batch_spearman_results.parquet")


if __name__ == "__main__":
    main()
