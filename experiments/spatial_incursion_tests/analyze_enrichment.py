#!/usr/bin/env python3
"""Combined analysis for enriched LLM-ABM experiments (Tracks 1 + 2).

Produces:
  1. Track 1 dose-response: Spearman rho by treatment level (T0-T4)
  2. Track 2 ABM dose-response: rho for ranked (T0) vs enriched_data (T1) vs enriched_behavioral (T2)
  3. Scatter plots for each treatment
  4. Ablation table (LaTeX-ready)
  5. Steiger test for dependent correlations

Usage:
    python3 experiments/spatial_incursion_tests/analyze_enrichment.py
    python3 experiments/spatial_incursion_tests/analyze_enrichment.py --track1-only
    python3 experiments/spatial_incursion_tests/analyze_enrichment.py --track2-only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path(__file__).resolve().parent / "runs"
CARDS_PATH = Path(__file__).resolve().parent / "country_data_cards.json"
TRACK1_PATH = ROOT / "analysis" / "direct_prediction_enriched.parquet"
FIG_DIR = ROOT / "figures" / "abm_validation"

# WVS country data (for real_beta lookup)
WVS_DATA = {
    "EGY": -0.970, "MMR": -0.716, "SAU": -0.563, "JPN": -0.481, "GBR": -0.465,
    "COL": -0.417, "CAN": -0.409, "BRA":  0.350, "MEX":  0.281, "AUS":  0.253,
    "CHN": -0.240, "NOR": -0.192, "BGD":  0.184, "GRC":  0.160, "KEN": -0.159,
    "GHA": -0.149, "IRN":  0.142, "THA": -0.111, "TZA":  0.109, "USA": -0.104,
    "TWN": -0.093, "MYS": -0.092, "RUS": -0.091, "NGA": -0.087, "SGP":  0.084,
    "FRA": -0.073, "NZL": -0.069, "ITA": -0.065, "ISL": -0.060, "VNM": -0.060,
    "ESP": -0.055, "ZAF": -0.051, "PHL": -0.049, "KOR": -0.037, "ECU": -0.032,
    "URY": -0.031, "CHL": -0.031, "DEU":  0.021, "IND": -0.017, "IDN": -0.009,
    "MAR": -0.004, "TUN": -0.050, "PER":  0.054, "ARG":  0.060, "TUR":  0.043,
    "PAK":  0.047,
}

BASE_CONFIG_DAYS = 200
INCURSION_DAY = 60


def steiger_test(r_xz: float, r_yz: float, r_xy: float, n: int) -> tuple[float, float]:
    """Steiger (1980) test for difference between two dependent correlations.

    Tests H0: rho(X,Z) = rho(Y,Z), where X and Y share a common variable Z.
    Returns (z_statistic, p_value_two_tailed).
    """
    from scipy.stats import norm

    # Fisher z-transform
    z_xz = np.arctanh(r_xz)
    z_yz = np.arctanh(r_yz)

    # Steiger's formula for dependent correlations
    r_det = 1 - r_xz**2 - r_yz**2 - r_xy**2 + 2 * r_xz * r_yz * r_xy
    r_bar = (r_xz + r_yz) / 2

    denom = np.sqrt(
        (2 * (1 - r_xy)) / ((n - 3) * (1 + r_bar**2 * (1 - r_xy) / (2 * r_det + 0.0001)))
    )

    z_stat = (z_xz - z_yz) / max(denom, 1e-10)
    p_val = 2 * (1 - norm.cdf(abs(z_stat)))
    return z_stat, p_val


# ============================================================
# Track 1: Direct prediction analysis
# ============================================================

def analyze_track1(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze Track 1 results: dose-response by treatment level."""
    treatments = sorted(df["treatment"].unique())
    rows = []
    for treatment in treatments:
        sub = df[df["treatment"] == treatment]
        medians = sub.groupby("iso3").agg(
            pred_median=("prediction", "median"),
            pred_mean=("prediction", "mean"),
            pred_std=("prediction", "std"),
            real_beta=("real_beta", "first"),
            n_seeds=("prediction", "count"),
        ).reset_index()

        rho, p = spearmanr(medians["pred_median"], medians["real_beta"])
        n_unique = medians["pred_median"].nunique()
        rows.append({
            "treatment": treatment,
            "rho": rho,
            "p_value": p,
            "n_countries": len(medians),
            "n_unique_predictions": n_unique,
            "mean_pred_std": medians["pred_std"].mean(),
        })
    return pd.DataFrame(rows)


def plot_track1_dose_response(summary: pd.DataFrame, save: bool = True):
    """Plot dose-response: Spearman rho by treatment level."""
    fig, ax = plt.subplots(figsize=(8, 5))

    treatments = summary["treatment"].tolist()
    rhos = summary["rho"].tolist()
    ps = summary["p_value"].tolist()

    colors = ["#a0a0a0" if p > 0.1 else "#2196F3" if p > 0.05 else "#1565C0" if p > 0.01 else "#0D47A1"
              for p in ps]

    bars = ax.bar(range(len(treatments)), rhos, color=colors, edgecolor="black", linewidth=0.5)

    # Add significance stars
    for i, (rho, p) in enumerate(zip(rhos, ps)):
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
        ax.text(i, rho + 0.02 * np.sign(rho), f"{rho:+.3f}{sig}", ha="center", va="bottom" if rho >= 0 else "top",
                fontsize=10, fontweight="bold")

    ax.set_xticks(range(len(treatments)))
    ax.set_xticklabels([f"{t}\n({_track1_label(t)})" for t in treatments], fontsize=10)
    ax.set_ylabel("Spearman ρ (predicted vs real displacement)")
    ax.set_title("Track 1: Direct Prediction — Information Dose-Response")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylim(-0.5, 0.7)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / "track1_dose_response.png", dpi=150, bbox_inches="tight")
        print(f"  Saved: {FIG_DIR / 'track1_dose_response.png'}")
    plt.close(fig)


def _track1_label(treatment: str) -> str:
    labels = {
        "T0": "name only",
        "T1": "+ WVS",
        "T2": "+ governance",
        "T3": "+ enforcement",
        "T4": "+ economics",
    }
    return labels.get(treatment, treatment)


def plot_track1_scatters(df: pd.DataFrame, save: bool = True):
    """One scatter plot per treatment: predicted vs real beta."""
    treatments = sorted(df["treatment"].unique())
    n = len(treatments)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, treatment in zip(axes, treatments):
        sub = df[df["treatment"] == treatment]
        medians = sub.groupby("iso3").agg(
            pred=("prediction", "median"),
            real=("real_beta", "first"),
        ).reset_index()

        rho, p = spearmanr(medians["pred"], medians["real"])
        ax.scatter(medians["pred"], medians["real"], alpha=0.6, s=30, edgecolors="black", linewidth=0.3)

        # Label a few outliers
        for _, row in medians.iterrows():
            if abs(row["real"]) > 0.3 or abs(row["pred"]) > 0.4:
                ax.annotate(row["iso3"], (row["pred"], row["real"]),
                            fontsize=10, alpha=0.7, xytext=(3, 3), textcoords="offset points")

        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
        ax.set_title(f"{treatment}: ρ={rho:+.3f}{sig}\n({_track1_label(treatment)})", fontsize=10)
        ax.set_xlabel("Predicted displacement")
        if ax == axes[0]:
            ax.set_ylabel("Real displacement β")
        ax.axhline(0, color="gray", linewidth=0.3)
        ax.axvline(0, color="gray", linewidth=0.3)

    fig.suptitle("Track 1: Prediction vs Reality by Information Level", fontsize=12, y=1.02)
    fig.tight_layout()
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / "track1_scatters.png", dpi=150, bbox_inches="tight")
        print(f"  Saved: {FIG_DIR / 'track1_scatters.png'}")
    plt.close(fig)


# ============================================================
# Track 2: ABM simulation analysis
# ============================================================

def load_abm_results(treatment: str, seeds: list[int] | None = None) -> pd.DataFrame:
    """Load ABM metrics for one treatment, optionally across multiple seeds.

    Returns per-country aggregates: early_pct (median across seeds).
    """
    if seeds is None:
        seeds = [None]

    all_rows = []
    for seed in seeds:
        seed_suffix = f"_s{seed}" if seed is not None else ""
        for iso3, real_beta in WVS_DATA.items():
            slug = iso3.lower()
            metrics_path = RUNS_DIR / f"batch_{slug}_{treatment}{seed_suffix}" / "metrics.csv"
            if not metrics_path.exists():
                continue
            try:
                df = pd.read_csv(metrics_path)
            except Exception:
                continue
            if len(df) < BASE_CONFIG_DAYS:
                continue

            pre = df[df["day"] < INCURSION_DAY]["legal_profit"].mean()
            if pre == 0:
                continue
            early = df[(df["day"] >= INCURSION_DAY) & (df["day"] < INCURSION_DAY + 50)]["legal_profit"].mean()
            early_pct = (early - pre) / abs(pre) * 100
            all_rows.append({
                "iso3": iso3,
                "treatment": treatment,
                "seed": seed,
                "early_pct": early_pct,
                "real_beta": real_beta,
            })

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    # Aggregate across seeds: median
    agg = df.groupby("iso3").agg(
        early_pct=("early_pct", "median"),
        early_pct_std=("early_pct", "std"),
        real_beta=("real_beta", "first"),
        n_seeds=("early_pct", "count"),
    ).reset_index()
    agg["treatment"] = treatment
    return agg


def analyze_track2(treatments: list[str], seeds: list[int] | None = None) -> pd.DataFrame:
    """Analyze Track 2 ABM results across treatments."""
    rows = []
    for treatment in treatments:
        agg = load_abm_results(treatment, seeds)
        if agg.empty or len(agg) < 5:
            print(f"  [!] {treatment}: only {len(agg)} countries — skipping")
            continue
        rho, p = spearmanr(agg["early_pct"], agg["real_beta"])
        rows.append({
            "treatment": treatment,
            "rho": rho,
            "p_value": p,
            "n_countries": len(agg),
            "mean_seed_std": agg["early_pct_std"].mean() if "early_pct_std" in agg else None,
        })
    return pd.DataFrame(rows)


def plot_track2_dose_response(summary: pd.DataFrame, save: bool = True):
    """Plot Track 2 dose-response: ABM treatment comparison."""
    fig, ax = plt.subplots(figsize=(6, 5))

    treatments = summary["treatment"].tolist()
    rhos = summary["rho"].tolist()
    ps = summary["p_value"].tolist()

    colors = ["#a0a0a0" if p > 0.1 else "#4CAF50" if p > 0.05 else "#2E7D32" if p > 0.01 else "#1B5E20"
              for p in ps]

    bars = ax.bar(range(len(treatments)), rhos, color=colors, edgecolor="black", linewidth=0.5)

    for i, (rho, p) in enumerate(zip(rhos, ps)):
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
        ax.text(i, rho + 0.02 * np.sign(rho), f"{rho:+.3f}{sig}", ha="center",
                va="bottom" if rho >= 0 else "top", fontsize=10, fontweight="bold")

    labels = {
        "ranked": "T0: Ranked\n(WVS percentile)",
        "enriched_data": "T1: Enriched Data\n(multi-source)",
        "enriched_behavioral": "T2: Enriched + Behavioral\n(calibrated)",
    }
    ax.set_xticks(range(len(treatments)))
    ax.set_xticklabels([labels.get(t, t) for t in treatments], fontsize=10)
    ax.set_ylabel("Spearman ρ (sim displacement vs real)")
    ax.set_title("Track 2: ABM Simulation — Enrichment Dose-Response")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylim(-0.3, 0.6)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / "track2_dose_response.png", dpi=150, bbox_inches="tight")
        print(f"  Saved: {FIG_DIR / 'track2_dose_response.png'}")
    plt.close(fig)


def plot_track2_scatters(treatments: list[str], seeds: list[int] | None = None, save: bool = True):
    """One scatter per ABM treatment."""
    results = {}
    for treatment in treatments:
        agg = load_abm_results(treatment, seeds)
        if not agg.empty:
            results[treatment] = agg

    if not results:
        print("  [!] No ABM results to plot")
        return

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (treatment, agg) in zip(axes, results.items()):
        rho, p = spearmanr(agg["early_pct"], agg["real_beta"])
        ax.scatter(agg["early_pct"], agg["real_beta"], alpha=0.6, s=35, edgecolors="black", linewidth=0.3)

        for _, row in agg.iterrows():
            if abs(row["real_beta"]) > 0.3 or abs(row["early_pct"]) > 30:
                ax.annotate(row["iso3"], (row["early_pct"], row["real_beta"]),
                            fontsize=10, alpha=0.7, xytext=(3, 3), textcoords="offset points")

        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
        ax.set_title(f"{treatment}\nρ={rho:+.3f}{sig} (n={len(agg)})", fontsize=10)
        ax.set_xlabel("Simulated early % change")
        if ax == axes[0]:
            ax.set_ylabel("Real displacement β")
        ax.axhline(0, color="gray", linewidth=0.3)
        ax.axvline(0, color="gray", linewidth=0.3)

    fig.suptitle("Track 2: ABM Displacement vs Reality", fontsize=12, y=1.02)
    fig.tight_layout()
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / "track2_scatters.png", dpi=150, bbox_inches="tight")
        print(f"  Saved: {FIG_DIR / 'track2_scatters.png'}")
    plt.close(fig)


# ============================================================
# Combined output
# ============================================================

def print_ablation_table(track1_summary: pd.DataFrame | None, track2_summary: pd.DataFrame | None):
    """Print LaTeX-ready ablation table."""
    print(f"\n{'=' * 70}")
    print("ABLATION TABLE")
    print(f"{'=' * 70}")
    print(f"{'Track':<8} {'Treatment':<25} {'ρ':>8} {'p':>10} {'Sig':>5} {'n':>5}")
    print("-" * 65)

    if track1_summary is not None:
        for _, r in track1_summary.iterrows():
            sig = "***" if r["p_value"] < 0.01 else "**" if r["p_value"] < 0.05 else "*" if r["p_value"] < 0.1 else ""
            print(f"{'T1':<8} {r['treatment']:<25} {r['rho']:>+7.3f} {r['p_value']:>10.4f} {sig:>5} {r['n_countries']:>5.0f}")

    if track2_summary is not None:
        for _, r in track2_summary.iterrows():
            sig = "***" if r["p_value"] < 0.01 else "**" if r["p_value"] < 0.05 else "*" if r["p_value"] < 0.1 else ""
            print(f"{'T2':<8} {r['treatment']:<25} {r['rho']:>+7.3f} {r['p_value']:>10.4f} {sig:>5} {r['n_countries']:>5.0f}")


def run_steiger_tests(track1_summary: pd.DataFrame | None, track2_summary: pd.DataFrame | None):
    """Run Steiger tests for adjacent treatment pairs."""
    print(f"\n{'=' * 70}")
    print("STEIGER TESTS (dependent correlation differences)")
    print(f"{'=' * 70}")

    if track1_summary is not None and len(track1_summary) >= 2:
        print("\nTrack 1 (adjacent pairs):")
        for i in range(len(track1_summary) - 1):
            r1 = track1_summary.iloc[i]
            r2 = track1_summary.iloc[i + 1]
            # Approximate r_xy (correlation between two prediction sets) as ~0.5
            # (predictions from successive treatments are correlated but not identical)
            z, p = steiger_test(r1["rho"], r2["rho"], 0.5, int(r1["n_countries"]))
            print(f"  {r1['treatment']} vs {r2['treatment']}: "
                  f"Δρ={r2['rho'] - r1['rho']:+.3f}, z={z:+.2f}, p={p:.4f}")

    if track2_summary is not None and len(track2_summary) >= 2:
        print("\nTrack 2 (adjacent pairs):")
        for i in range(len(track2_summary) - 1):
            r1 = track2_summary.iloc[i]
            r2 = track2_summary.iloc[i + 1]
            z, p = steiger_test(r1["rho"], r2["rho"], 0.5, int(r1["n_countries"]))
            print(f"  {r1['treatment']} vs {r2['treatment']}: "
                  f"Δρ={r2['rho'] - r1['rho']:+.3f}, z={z:+.2f}, p={p:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Analyze enrichment experiment results")
    parser.add_argument("--track1-only", action="store_true")
    parser.add_argument("--track2-only", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Seeds used for Track 2 multi-seed runs (e.g., 42 43 44)")
    parser.add_argument("--track2-treatments", nargs="+",
                        default=["ranked", "enriched_data", "enriched_behavioral"],
                        help="Track 2 treatments to compare")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    track1_summary = None
    track2_summary = None

    # --- Track 1 ---
    if not args.track2_only:
        if TRACK1_PATH.exists():
            print("=== TRACK 1: Direct Prediction ===")
            df = pd.read_parquet(TRACK1_PATH)
            print(f"Loaded {len(df)} predictions from {TRACK1_PATH.name}")
            track1_summary = analyze_track1(df)
            print(track1_summary.to_string(index=False))
            if not args.no_plots:
                plot_track1_dose_response(track1_summary)
                plot_track1_scatters(df)
        else:
            print(f"[!] Track 1 results not found: {TRACK1_PATH}")
            print("    Run: python3 experiments/spatial_incursion_tests/run_direct_enriched.py")

    # --- Track 2 ---
    if not args.track1_only:
        print("\n=== TRACK 2: ABM Simulation ===")
        track2_summary = analyze_track2(args.track2_treatments, args.seeds)
        if not track2_summary.empty:
            print(track2_summary.to_string(index=False))
            if not args.no_plots:
                plot_track2_dose_response(track2_summary)
                plot_track2_scatters(args.track2_treatments, args.seeds)
        else:
            print("[!] No Track 2 results found. Run ABM simulations first.")

    # --- Combined ---
    print_ablation_table(track1_summary, track2_summary)
    run_steiger_tests(track1_summary, track2_summary)

    # Save combined summary
    combined = []
    if track1_summary is not None:
        track1_summary["track"] = "direct_prediction"
        combined.append(track1_summary)
    if track2_summary is not None and not track2_summary.empty:
        track2_summary["track"] = "abm_simulation"
        combined.append(track2_summary)
    if combined:
        out = pd.concat(combined, ignore_index=True)
        out_path = ROOT / "analysis" / "enrichment_experiment_summary.parquet"
        out.to_parquet(out_path, index=False)
        print(f"\nSaved combined summary: {out_path}")


if __name__ == "__main__":
    main()
